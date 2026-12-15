"""One-step discrete soft actor-critic for personal action entropy in SMAClite."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from arena import simulator
from bellman_table import estimate
from personal_actors import initialize, policy, observe
from team_entropy import BlastLog, ROOT, test_layouts, write_csv

OUTPUT = ROOT / 'personal-soft-ac'
GAMMA = .995
WINDOW = 40
SCALE = float(np.log(6.) / (1. - GAMMA))
N = 3
ACTS = 7
# Physical state, observed policy inputs, and legal actions, in focal-first order.
WIDTH = 10 + ACTS + 3
INPUTS = WIDTH * N + N


def state(env):
    obs, mask = observe(env, 0, None)
    enemy = env.enemies.get(0)
    extra = np.zeros((N, 3), dtype=np.float32)
    for i, unit in env.agents.items():
        extra[i] = (unit.cooldown, unit.hp / unit.max_hp,
                    enemy is not None and enemy.target is unit)
    return np.concatenate((obs, mask, extra), axis=1).astype(np.float32)


def collect(job):
    weights, split, index, seed, length = job
    actors = initialize(0)
    actors.load_state_dict({k: torch.from_numpy(v) for k,v in weights.items()})
    predict = policy(actors)
    env = simulator(test_layouts(split)[index])
    env.reset(seed=seed)
    blast = BlastLog()
    blast.watch(env.enemies[0])
    draws = np.random.default_rng(seed ^ 0xA752).random((length, N))
    states = [state(env)]
    actions, entropies = [], []
    end = None
    cause = 'still_alive'
    for t in range(length):
        x = states[-1]
        p = predict(x[:, :10], x[:, 10:17].astype(bool))
        cdf = np.cumsum(p, axis=1, dtype=np.float64)
        chosen = (cdf / cdf[:, -1:] <= draws[t, :, None]).sum(axis=1)
        env.step(chosen.tolist())
        states.append(state(env))
        actions.append(chosen)
        entropies.append(-(p * np.log(p.clip(min=1e-30))).sum(axis=1))
        if end is None and not env.enemies:
            end = t+1
            cause = 'detonated' if blast.detonated else 'shot_down'
    alive = ~np.array(states[WINDOW])[:, 10].astype(bool)
    log = dict(layout=index, seed=seed, cause=cause, end=end, all_alive=int(alive.all()),
               alive=int(alive.sum()), focal=int(alive[0]))
    return np.stack(states), np.stack(actions), np.stack(entropies), log


def sample(pool, actors, split, cases, length=WINDOW):
    w = {k:v.detach().numpy() for k,v in actors.state_dict().items()}
    data = pool.map(collect, [(w, split, int(i), int(s), length) for i,s in cases])
    states, actions, entropies, logs = zip(*data)
    return (torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(actions)),
            torch.from_numpy(np.stack(entropies)), list(logs))


def encode(x):
    # Centralized conditioning, one Q distribution for each individual.
    inputs = torch.stack([x.roll(-i, 1).flatten(1) for i in range(N)], dim=1)
    ids = torch.eye(N).expand(len(x), -1, -1)
    return torch.cat((inputs, ids), dim=2)


class SoftQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.combat = self.head(INPUTS, 96)
        self.free = self.head(WIDTH, 48)

    @staticmethod
    def head(width, hidden):
        layers = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                               nn.SiLU(), nn.Linear(hidden, ACTS))
        nn.init.normal_(layers[-1].weight, std=.002)
        nn.init.zeros_(layers[-1].bias)
        return layers

    def forward(self, inputs):
        # Prior around the entropy of five legal commands, in normalized units.
        # Separate heads prevent combat TD errors from shifting the safe-state scale.
        active = inputs[..., 9:10].bool()
        delta = torch.where(active, self.combat(inputs), .025*self.free(inputs[..., :WIDTH]))
        q = .87 + delta
        return q.masked_fill(inputs[..., 10:11].bool(), 0.)


def probabilities(actors, x):
    logits = []
    for i, actor in enumerate(actors):
        distribution = actor(x[:,i,:10], x[:,i,10:17].bool())
        logits.append(distribution.logits)
    logp = torch.stack(logits, 1)
    return logp.exp(), logp.masked_fill(~x[...,10:17].bool(), 0.)


def soft_value(critics, actors, x):
    inputs = encode(x)
    q = torch.minimum(critics[0](inputs), critics[1](inputs))
    p, logp = probabilities(actors, x)
    value = (p * (q - logp/SCALE)).sum(-1)
    return value.clamp(0., 1.).masked_fill(x[...,10].bool(), 0.)


class Learner:
    def __init__(self, seed, legacy_start=False):
        self.actors = initialize(seed)
        self.legacy_start = legacy_start
        if not legacy_start:
            # Keep legal actions close to equiprobable until we have data.
            with torch.no_grad():
                for actor in self.actors:
                    actor.out.weight.mul_(.01)
        self.q = nn.ModuleList([SoftQ(), SoftQ()])
        self.targets = copy.deepcopy(self.q).requires_grad_(False)
        self.fit = torch.optim.Adam(self.q.parameters(), lr=.001)
        self.improve = torch.optim.Adam(self.actors.parameters(), lr=.00015 if legacy_start else .003)
        self.updates = 0

    def update(self, x, commands, successor, learn_policy, table_next=None):
        with torch.no_grad():
            # The window boundary is a truncation. Only personal death absorbs.
            value = soft_value(self.targets, self.actors, successor)
            if table_next is not None:
                # Use an empirical solution alongside the slowly updated neural target.
                value = .5 * (value + table_next / SCALE)
            target = GAMMA * value
        inputs = encode(x)
        live = ~x[...,10].bool()
        losses = []
        for critic in self.q:
            pred = critic(inputs).gather(-1, commands[...,None]).squeeze(-1)
            losses.append((pred[live] - target[live]).square().mean())
        self.fit.zero_grad()
        sum(losses).backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.)
        self.fit.step()
        with torch.no_grad():
            for target_param, param in zip(self.targets.parameters(), self.q.parameters()):
                target_param.lerp_(param, .03)
        self.updates += 1
        if learn_policy and self.updates % 8 == 0:
            with torch.no_grad():
                q = torch.minimum(self.q[0](inputs), self.q[1](inputs)) * SCALE
            p, logp = probabilities(self.actors, x)
            actor_loss = (p * (logp-q)).sum(-1)
            self.improve.zero_grad()
            actor_loss[live].mean().backward()
            nn.utils.clip_grad_norm_(self.actors.parameters(), 1.)
            self.improve.step()


def train(pool, learner, out, rounds, grouped=True):
    rng = np.random.default_rng(2477)
    memory, history = [], []
    for step in range(1, rounds+1):
        cases = zip(rng.integers(len(test_layouts('train')), size=16), rng.integers(2**30, size=16))
        states, actions, entropy, logs = sample(pool, learner.actors, 'train', cases)
        memory.append((states, actions))
        # Limit replay from outdated teammate policies.
        memory = memory[-24:] if learner.legacy_start else memory[-6:]
        windows, commands = (torch.cat(col) for col in zip(*memory))
        x, a, nxt = (col.flatten(0,1) for col in (windows[:,:-1], commands, windows[:,1:]))
        if grouped:
            values, table = estimate(learner.actors, windows, GAMMA, probabilities)
            next_values = values[:,1:].flatten(0,1)
        active = x[:,:,9].any(1)
        combat, free = (torch.where(flag)[0] for flag in (active, ~active))
        for _ in range(48):
            idx = torch.cat([group[torch.randint(len(group),(count,))]
                             for group,count in [(combat,96),(free,32)] if len(group)])
            learner.update(x[idx], a[idx], nxt[idx], step > 8, next_values[idx] if grouped else None)
        if step == 1 or step % 8 == 0 or step == rounds:
            validation = [(i,41000+100*i) for i in range(0,72,4)]
            s, _, h, rows = sample(pool, learner.actors, 'validation', validation)
            with torch.no_grad():
                value = soft_value(learner.q, learner.actors, s[:,0]) * SCALE
            history.append(dict(round=step, updates=learner.updates,
                                all_alive=sum(r['all_alive'] for r in rows),
                                shot_down=sum(r['cause']=='shot_down' for r in rows),
                                predicted=value.mean().item(),
                                entropy40=float((h * (GAMMA**torch.arange(WINDOW))[None,:,None]).sum(1).mean())))
            print(history[-1], flush=True)
            write_csv(out / 'history.csv', history)
            torch.save(dict(actors=learner.actors.state_dict(), q=learner.q.state_dict(),
                            targets=learner.targets.state_dict(), gamma=GAMMA, scale=SCALE,
                            updates=learner.updates), out / f'round-{step}.pt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--neural-only', action='store_true', help='Disable the grouped Bellman estimate')
    parser.add_argument('--legacy-start', action='store_true', help='Reproduce the initial SAC pilot')
    args = parser.parse_args()
    torch.set_num_threads(1)
    grouped = not (args.legacy_start or args.neural_only)
    root = OUTPUT if args.legacy_start else OUTPUT / ('grouped' if grouped else 'uniform')
    out = root / f'seed-{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    learner = Learner(args.seed, args.legacy_start)
    with ProcessPoolExecutor(args.workers) as pool:
        train(pool, learner, out, args.rounds, grouped)
        ids = np.linspace(0,143,15,dtype=int).tolist()
        _, _, _, rows = sample(pool, learner.actors, 'test', [(i,930000+101*i) for i in ids])
        write_csv(out / 'matched-final.csv', rows)
        print('Matched all alive, shot down', sum(r['all_alive'] for r in rows),
              sum(r['cause']=='shot_down' for r in rows))


if __name__ == '__main__':
    main()
