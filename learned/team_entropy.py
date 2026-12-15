"""Train three entropy agents in SMAClite with simultaneous policy updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from arena import HORIZON, N_ACTIONS, layouts, simulator
from objectives import GAMMA

ROOT = Path(__file__).resolve().parent / "team-sweep"
WEIGHTS = (0, 25, 50, 75, 100)
N_AGENTS = 3
GLOBAL_DIM = 28
INPUT_DIM = GLOBAL_DIM + N_AGENTS * N_ACTIONS
RELATIVE_DIM = 3 * N_AGENTS
RELATIVE_INPUT_DIM = INPUT_DIM + RELATIVE_DIM


def test_layouts(split):
    return tuple(layout for layout in layouts(split) if not layout.shared)


def perceive(env, time, time_scale=HORIZON):
    # All policies see the same simulator state and action masks. Each Marine
    # has its own actor, so identity is implicit in the policy parameters.
    result = np.zeros(GLOBAL_DIM, dtype=np.float32)
    result[0] = time / time_scale
    units = [env.agents.get(i) for i in range(N_AGENTS)] + [env.enemies.get(0)]
    for index, unit in enumerate(units):
        if unit is not None:
            offset = 1 + 6 * index
            result[offset:offset+6] = (
                1., (unit.pos[0] - 12.) / 8., (unit.pos[1] - 16.) / 8.,
                unit.hp / unit.max_hp, unit.cooldown, np.linalg.norm(unit.velocity) / 4.,
            )
    if units[-1] is not None:
        for i in range(N_AGENTS):
            result[25+i] = units[i] is not None and units[-1].target is units[i]
    legal = np.asarray(env.get_avail_actions(), dtype=bool)
    return np.concatenate((result, legal.ravel())).astype(np.float32), legal


def perceive_relative(env, time, time_scale=HORIZON):
    """Append each Marine's relative vector and distance to the Baneling."""
    state, legal = perceive(env, time, time_scale)
    relative = np.zeros(RELATIVE_DIM, dtype=np.float32)
    threat = env.enemies.get(0)
    if threat is not None:
        for i in range(N_AGENTS):
            marine = env.agents.get(i)
            if marine is not None:
                delta = np.asarray(threat.pos) - np.asarray(marine.pos)
                relative[3*i:3*i+3] = (delta[0] / 8., delta[1] / 8.,
                                       np.linalg.norm(delta) / 8.)
    state = np.concatenate((state[:GLOBAL_DIM], relative, state[GLOBAL_DIM:]))
    return state, legal


def mlp(outputs, input_dim=INPUT_DIM):
    return nn.Sequential(nn.Linear(input_dim, 48), nn.Tanh(), nn.Linear(48, 48),
                         nn.Tanh(), nn.Linear(48, outputs))


def position_indices(marine, include_teammates):
    own = 1 + 6 * marine
    threat = 1 + 6 * N_AGENTS
    indices = (own + 1, own + 2, threat + 1, threat + 2, threat)
    if include_teammates:
        for teammate in range(N_AGENTS):
            if teammate != marine:
                start = 1 + 6 * teammate
                indices += (start + 1, start + 2, start)
    return indices


class Team(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, actor_observation="full"):
        super().__init__()
        self.actors = nn.ModuleList(mlp(N_ACTIONS, input_dim) for _ in range(N_AGENTS))
        self.critic = mlp(N_AGENTS, input_dim)
        self.actor_indices = (None,) * N_AGENTS
        if actor_observation != "full":
            self.actor_indices = tuple(position_indices(i, actor_observation == "team-positions")
                                       for i in range(N_AGENTS))
            # Match the full model's initialization on the retained inputs.
            for actor, indices in zip(self.actors, self.actor_indices):
                original = actor[0]
                layer = nn.Linear(len(indices), original.out_features)
                with torch.no_grad():
                    layer.weight.copy_(original.weight[:, indices])
                    layer.bias.copy_(original.bias)
                actor[0] = layer

    def distribution(self, states, legal):
        logits = torch.stack([actor(states if indices is None else states[..., indices])
                              for actor, indices in zip(self.actors, self.actor_indices)], dim=1)
        return torch.distributions.Categorical(logits=logits.masked_fill(~legal, -1e8))


def numpy_policy(team):
    if team is None:
        return lambda state, legal: legal / legal.sum(axis=-1, keepdims=True)
    parameters = []
    for actor in team.actors:
        parameters.append([(layer.weight.detach().numpy(), layer.bias.detach().numpy())
                           for layer in actor if isinstance(layer, nn.Linear)])

    def probabilities(state, legal):
        logits = []
        for layers, indices in zip(parameters, team.actor_indices):
            value = state if indices is None else state[..., indices]
            for weights, bias in layers[:-1]:
                value = np.tanh(weights @ value + bias)
            weights, bias = layers[-1]
            logits.append(weights @ value + bias)
        scores = np.where(legal, np.asarray(logits), -np.inf)
        mass = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return mass / mass.sum(axis=-1, keepdims=True)

    return probabilities


def snapshot(env):
    marines = tuple(None if unit is None else tuple(unit.pos)
                    for unit in (env.agents.get(i) for i in range(N_AGENTS)))
    threat = env.enemies.get(0)
    return env.render().copy(), marines, None if threat is None else tuple(threat.pos)


class BlastLog:
    def __init__(self):
        self.detonated = False

    def watch(self, unit):
        original = unit.targeter

        def target(origin, target_unit, **kwargs):
            self.detonated = True
            return original.target(origin, target_unit, **kwargs)

        # The targeter lives on the spawned enemy only for this episode.
        from types import SimpleNamespace
        unit.targeter = SimpleNamespace(target=target)


def rollout(layout, seed, policy, film=False, enemy_hp=None, horizon=HORIZON,
            time_scale=HORIZON, blast_log=None, encoder=perceive):
    env = simulator(layout)
    env.reset(seed=seed)
    if enemy_hp is not None:
        env.enemies[0].hp = enemy_hp
    if blast_log is not None:
        blast_log.watch(env.enemies[0])
    draws = np.random.default_rng(seed ^ 0xA752).random((horizon, N_AGENTS))
    states, masks, commands, entropies, log_probs = [], [], [], [], []
    frames = []
    if film:
        frames.append(snapshot(env))
    threat_end = None
    for time in range(horizon):
        state, legal = encoder(env, time, time_scale)
        probabilities = policy(state, legal)
        cumulative = np.cumsum(probabilities, axis=-1, dtype=np.float64)
        cumulative /= cumulative[:, -1:]
        action = (cumulative <= draws[time, :, None]).sum(axis=-1)
        log_probabilities = np.log(np.maximum(probabilities, 1e-30))
        states.append(state)
        masks.append(legal)
        commands.append(action)
        entropies.append(-(probabilities * log_probabilities).sum(axis=-1))
        log_probs.append(log_probabilities[np.arange(N_AGENTS), action])
        env.step([int(a) for a in action])
        if threat_end is None and not env.enemies:
            threat_end = time + 1
        if film:
            frames.append(snapshot(env))
    alive = tuple(i in env.agents for i in range(N_AGENTS))
    batch = tuple(np.asarray(column) for column in (states, masks, commands, entropies, log_probs))
    return batch, alive, threat_end, frames


def optimize(team, optimizer, rows, weight, torch_rng, gamma=GAMMA, gae_lambda=.95):
    states, legal, actions, individual, old_log = map(np.asarray, zip(*rows))
    states = torch.from_numpy(states)
    legal = torch.from_numpy(legal)
    actions = torch.from_numpy(actions)
    old_log = torch.from_numpy(old_log.astype(np.float32))
    individual = torch.from_numpy(individual.astype(np.float32))
    horizon = states.shape[1]
    time_weight = (gamma ** torch.arange(horizon)).repeat(len(states)).unsqueeze(-1)
    immediate = (1. - weight) * individual + weight * individual.sum(dim=-1, keepdim=True)
    with torch.no_grad():
        values = team.critic(states)
        if weight == 0:
            # A dead Marine has only no-op and zero future personal entropy.
            # When weight > 0, the other Marines can still earn entropy.
            values = values.masked_fill(legal[..., 0], 0.)
        advantages = torch.zeros_like(values)
        next_value = torch.zeros_like(values[:, 0])
        next_advantage = torch.zeros_like(next_value)
        for t in reversed(range(horizon)):
            delta = immediate[:, t] + gamma * next_value - values[:, t]
            next_advantage = delta + gamma * gae_lambda * next_advantage
            advantages[:, t] = next_advantage
            next_value = values[:, t]
        targets = (advantages + values).flatten(0, 1)
        # The immediate entropy is a state function. Its derivative is handled
        # explicitly by distribution.entropy() below.
        advantages = (advantages - immediate).flatten(0, 1)
    states, legal, actions, old_log = [
        tensor.flatten(0, 1) for tensor in (states, legal, actions, old_log)
    ]
    live = ~legal[:, :, 0]
    for _ in range(3):
        for indices in torch.randperm(len(states), generator=torch_rng).split(192):
            distribution = team.distribution(states[indices], legal[indices])
            ratio = (distribution.log_prob(actions[indices]) - old_log[indices]).exp()
            advantage = advantages[indices]
            clipped = torch.minimum(ratio * advantage, ratio.clamp(.85, 1.15) * advantage)
            # Each score term differentiates only that Marine's own policy.
            active = live[indices] * time_weight[indices]
            actor_loss = -((clipped + distribution.entropy()) * active).sum() / active.sum().clamp_min(1)
            value_loss = nn.functional.smooth_l1_loss(team.critic(states[indices]), targets[indices])
            optimizer.zero_grad()
            (actor_loss + .75 * value_loss).backward()
            nn.utils.clip_grad_norm_(team.parameters(), .75)
            optimizer.step()


def assess(team, split, draws, percentage, training_seed, enemy_hp=None,
           horizon=HORIZON, gamma=GAMMA, encoder=perceive):
    policy = numpy_policy(team)
    fields = []
    discounts = gamma ** np.arange(horizon)
    for layout_id, layout in enumerate(test_layouts(split)):
        for repeat in range(draws):
            episode_seed = (81_000 if split == "test" else 41_000) + layout_id * 100 + repeat
            blast = BlastLog()
            batch, alive, threat_end, _ = rollout(
                layout, episode_seed, policy, enemy_hp=enemy_hp, horizon=horizon,
                time_scale=horizon, blast_log=blast, encoder=encoder)
            individual = discounts @ batch[3]
            fields.append(dict(
                split=split, percentage=percentage, training_seed=training_seed,
                layout=layout_id, episode_seed=episode_seed, repeat=repeat,
                all_alive=int(all(alive)), team_alive=sum(alive), front_alive=int(alive[0]),
                front_dies_both_live=int(alive == (False, True, True)),
                back_left_alive=int(alive[1]), back_right_alive=int(alive[2]),
                threat_cleared=int(threat_end is not None),
                shot_down=int(threat_end is not None and not blast.detonated),
                detonated=int(blast.detonated),
                threat_end=horizon+1 if threat_end is None else threat_end,
                personal_front_entropy=float(individual[0]), joint_entropy=float(individual.sum()),
            ))
    return fields


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_job(job):
    (percentage, seed, updates, batch_size, enemy_hp, horizon, gamma,
     output_root, resume_root, curriculum_hp_start, relative_state, actor_observation) = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    encoder = perceive_relative if relative_state else perceive
    team = Team(RELATIVE_INPUT_DIM if relative_state else INPUT_DIM, actor_observation)
    optimizer = torch.optim.Adam(team.parameters(), lr=.0012)
    rng = np.random.default_rng(seed + 116)
    torch_rng = torch.Generator().manual_seed(seed + 961)
    train_layouts = test_layouts("train")
    history = []
    label = f"weight-{percentage:03}-seed-{seed}"
    best_reward = -np.inf
    if resume_root is not None:
        team.load_state_dict(torch.load(
            resume_root / f"{label}.pt", map_location="cpu", weights_only=True))
        initial = assess(team, "validation", 1, percentage, seed, enemy_hp, horizon, gamma,
                         encoder=encoder)
        best_reward = float(np.mean([row["joint_entropy"] for row in initial]))
        torch.save(team.state_dict(), output_root / f"{label}.pt")
        history.append(dict(percentage=percentage, training_seed=seed, update=0,
                            validation_joint_entropy=best_reward,
                            train_all_alive=np.nan, train_team_alive=np.nan))
    for update in range(1, updates + 1):
        policy = numpy_policy(team)
        episode_hp = enemy_hp
        if curriculum_hp_start is not None:
            progress = min(1., max(0., (update - 1) / max(1., .75 * updates)))
            episode_hp = curriculum_hp_start + (30. - curriculum_hp_start) * progress
        episodes = [rollout(train_layouts[int(rng.integers(len(train_layouts)))],
                            int(rng.integers(2**31)), policy,
                            enemy_hp=episode_hp, horizon=horizon, time_scale=horizon,
                            encoder=encoder)
                    for _ in range(batch_size)]
        optimize(team, optimizer, [episode[0] for episode in episodes], percentage / 100,
                 torch_rng, gamma)
        if update == 1 or update % 10 == 0 or update == updates:
            history.append(dict(percentage=percentage, training_seed=seed, update=update,
                                train_all_alive=np.mean([all(ep[1]) for ep in episodes]),
                                train_team_alive=np.mean([sum(ep[1]) for ep in episodes])))
        if update % 20 == 0 or update == updates:
            print(f"{percentage:3}% seed {seed}: update {update}/{updates}", flush=True)
    torch.save(team.state_dict(), output_root / f"{label}.pt")
    rows = assess(team, "validation", 1, percentage, seed, enemy_hp, horizon, gamma,
                  encoder=encoder)
    write_csv(output_root / f"{label}-validation.csv", rows)
    write_csv(output_root / f"{label}-training.csv", history)
    return percentage, seed, float(np.mean([row["joint_entropy"] for row in rows]))


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(15, os.cpu_count() or 1))
    parser.add_argument("--test-draws", type=int, default=3)
    parser.add_argument("--heldout-per-weight", type=int, default=3,
                        help="Evaluate this many common held-out layouts per entropy weight.")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--resume-dir", type=Path,
                        help="Continue PPO from matching saved checkpoints in this directory.")
    parser.add_argument("--curriculum-hp-start", type=float,
                        help="Start training Banelings at this HP and ramp to 30 HP over 75%% of updates.")
    parser.add_argument("--relative-state", action="store_true",
                        help="Add each Marine's relative Baneling vector and distance to its observation.")
    parser.add_argument("--actor-observation", choices=("full", "local-positions", "team-positions"),
                        default="full", help="Select which inputs the Marine actors observe.")
    parser.add_argument("--enemy-hp", type=float)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--weights", type=int, nargs="+", choices=WEIGHTS, default=WEIGHTS)
    args = parser.parse_args()
    ROOT = args.output.resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    output_root = ROOT
    (ROOT / "settings.txt").write_text(
        f"horizon={args.horizon}\ngamma={args.gamma}\nweights={args.weights}\n"
        f"updates={args.updates}\nbatch_size={args.batch_size}\nseeds={args.seeds}\n"
        f"heldout_per_weight={args.heldout_per_weight}\nenemy_hp={args.enemy_hp}\n"
        f"curriculum_hp_start={args.curriculum_hp_start}\nrelative_state={args.relative_state}\n"
        f"actor_observation={args.actor_observation}\n"
        "zero_personal_value_after_death=True\n")
    resume_root = args.resume_dir.resolve() if args.resume_dir else None
    if resume_root is not None:
        (ROOT / "settings.txt").write_text(
            (ROOT / "settings.txt").read_text() + f"resumed_from={resume_root}\n")
    jobs = [(weight, seed, args.updates, args.batch_size, args.enemy_hp,
             args.horizon, args.gamma, output_root, resume_root, args.curriculum_hp_start,
             args.relative_state, args.actor_observation)
            for weight in args.weights for seed in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trained = list(pool.map(train_job, jobs))
    results = []
    layouts_test = test_layouts("test")
    chosen_layouts = np.linspace(0, len(layouts_test) - 1, args.heldout_per_weight, dtype=int)
    for weight in args.weights:
        candidates = [item for item in trained if item[0] == weight]
        _, best_seed, validation_entropy = max(candidates, key=lambda item: item[2])
        encoder = perceive_relative if args.relative_state else perceive
        team = Team(RELATIVE_INPUT_DIM if args.relative_state else INPUT_DIM, args.actor_observation)
        team.load_state_dict(torch.load(ROOT / f"weight-{weight:03}-seed-{best_seed}.pt",
                                       map_location="cpu", weights_only=True))
        policy = numpy_policy(team)
        for replicate, layout_id in enumerate(chosen_layouts):
            episode_seed = 930_000 + int(layout_id) * 101
            blast = BlastLog()
            batch, alive, threat_end, frames = rollout(
                layouts_test[layout_id], episode_seed, policy,
                film=(replicate == 0), horizon=args.horizon, time_scale=args.horizon,
                enemy_hp=args.enemy_hp, blast_log=blast, encoder=encoder)
            entropy = args.gamma ** np.arange(args.horizon) @ batch[3]
            cause = ("still_alive" if threat_end is None else
                     "detonated" if blast.detonated else "shot_down")
            results.append(dict(
                split="heldout", percentage=weight, training_seed=best_seed,
                layout=int(layout_id), episode_seed=episode_seed, repeat=replicate,
                cause=cause,
                all_alive=int(all(alive)), team_alive=sum(alive), front_alive=int(alive[0]),
                threat_cleared=int(threat_end is not None),
                shot_down=int(threat_end is not None and not blast.detonated),
                detonated=int(blast.detonated),
                threat_end=args.horizon+1 if threat_end is None else threat_end,
                joint_entropy=float(entropy.sum()), validation_joint_entropy=validation_entropy))
            if replicate == 0:
                from quick40 import video
                video(ROOT / f"weight-{weight:03}-heldout.mp4", frames, results[-1],
                      policy_label=f"PPO MOP, collective weight {weight}%", horizon=args.horizon)
    write_csv(ROOT / "heldout-results.csv", results)

if __name__ == "__main__":
    main()
