"""On-policy personal MOP with counterfactual action values in discrete PPO."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn

from arena import simulator
from personal_mop import (DISCOUNTS, GAMMA, HORIZON, TRAIN, ROOT, initialize, policy, observe,
                          evaluate, write_csv)

OUTPUT = ROOT / 'horizon120-personal-branches'


def simulate(job):
    weights, layout_id, seed, step, marine, action, continuing = job
    actors = initialize(0)
    actors.load_state_dict({key: torch.from_numpy(v) for key, v in weights.items()})
    predict = policy(actors)
    env = simulator(TRAIN[layout_id])
    env.reset(seed=seed)
    stop = step + HORIZON if continuing else HORIZON
    draws = np.random.default_rng(seed ^ 0xA752).random((stop, 3))
    score = 0.
    for t in range(stop):
        x, mask = observe(env, t, HORIZON)
        prob = predict(x, mask)
        if t == step and action is None:
            return x, mask, prob
        cdf = np.cumsum(prob, axis=1, dtype=np.float64)
        commands = ((cdf / cdf[:, -1:]) <= draws[t, :, None]).sum(axis=1)
        if t == step:
            commands[marine] = action
        elif t > step:
            p = prob[marine]
            score -= GAMMA**t * np.dot(p, np.log(p.clip(min=1e-30)))
        env.step(commands.tolist())
        if action is not None and marine not in env.agents:
            break
    if continuing:
        # The critic starts at the state AFTER the last simulated action.
        if marine not in env.agents:
            return score, None
        return score, observe(env, stop, HORIZON)
    return score


def branch_batch(pool, actors, rng, batch, critic=None, audit=None):
    weights = {k: v.detach().numpy() for k,v in actors.state_dict().items()}
    cases = [(weights, int(rng.integers(len(TRAIN))), int(rng.integers(2**30)), t % 6)
             for t in range(batch)]
    continuing = critic is not None
    probes = list(pool.map(simulate, [(*case, None, None, continuing) for case in cases]))
    x, masks, old = (np.stack(col) for col in zip(*probes))
    indices = np.argwhere(masks & (x[:, :, 9:10] > 0))
    tasks = [(*cases[k], i, a, continuing) for k, i, a in indices]
    q = np.zeros_like(old)
    results = list(pool.map(simulate, tasks))
    if continuing:
        for (k, i, a), (score, state) in zip(indices, results):
            step = cases[k][3]
            tail = 0. if state is None else critic(*state)[i]
            q[k,i,a] = score + GAMMA**(step+HORIZON) * tail
            if audit is not None:
                audit.append(dict(case=k, step=step, marine=i, action=a, live=int(state is not None),
                                  simulated=score, tail=tail, bootstrapped=q[k,i,a]))
    else:
        q[tuple(indices.T)] = results
    return [torch.from_numpy(v) for v in (x, masks, old, q,
                                         DISCOUNTS[np.arange(batch) % 6].astype(np.float32))]


def improve(actors, optimizers, batch):
    x, masks, old, q, discount = batch
    for i, (actor, optimizer) in enumerate(zip(actors, optimizers)):
        valid = x[:, i, 9].bool()
        if not valid.any():
            continue
        old_prob = old[valid, i]
        value = q[valid, i]
        advantage = value - (old_prob * value).sum(1, keepdim=True)
        for _ in range(4):
            dist = actor(x[valid, i], masks[valid, i])
            # Expected clipped PPO surrogate over the entire legal action set.
            # p_old * clip(p_new/p_old) = clamp(p_new, .85*p_old, 1.15*p_old).
            clipped = dist.probs.clamp(.85 * old_prob, 1.15 * old_prob)
            gain = torch.minimum(dist.probs * advantage, clipped * advantage).sum(1)
            loss = -(gain + discount[valid] * dist.entropy()).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.)
            optimizer.step()


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        for seed in (0, 897):
            actors = initialize(seed)
            optimizers = [torch.optim.Adam(a.parameters(), lr=.002) for a in actors]
            rng = np.random.default_rng(160018)
            for step in range(1, 17):
                batch = branch_batch(pool, actors, rng, 12)
                improve(actors, optimizers, batch)
                if step % 4 == 0:
                    torch.save(actors.state_dict(), OUTPUT / f'actors-{seed}-{step}.pt')
                    rows = evaluate(actors, 'validation', range(0, 72, 4))
                    write_csv(OUTPUT / f'validation-{seed}-{step}.csv', rows)
                    print(seed, step, np.mean([r['total'] for r in rows]),
                          sum(r['all_alive'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
