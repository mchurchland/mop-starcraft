"""Train ordinary joint PPO from scratch on a team reward for full-health combat."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from arena import simulator
from quick40 import video
from team_entropy import BlastLog, ROOT, Team, mlp, numpy_policy, perceive, snapshot, test_layouts, write_csv

HORIZON = 40
GAMMA = .99
GAE_LAMBDA = .95
OUTPUT = ROOT / "horizon40-extrinsic-ppo"
VALIDATION = tuple(range(0, 72, 3))
TEST = tuple(range(2, 129, 9))


class RewardTeam(Team):
    def __init__(self):
        super().__init__()
        self.critic = mlp(1)


class RifleDamage:
    """Record HP removed by Marine attacks, excluding the explosion."""

    def __init__(self):
        self.total = 0.

    def watch(self, marine):
        original = marine.targeter

        def target(origin, target_unit, **kwargs):
            hp = target_unit.hp
            result = original.target(origin, target_unit, **kwargs)
            self.total += max(0., hp - target_unit.hp)
            return result

        marine.targeter = SimpleNamespace(target=target)


@dataclass
class Episode:
    log: dict
    experience: list
    frames: list


def run(layout, seed, policy, film=False):
    env = simulator(layout)
    env.reset(seed=seed)
    blast, damage = BlastLog(), RifleDamage()
    blast.watch(env.enemies[0])
    for marine in env.agents.values():
        damage.watch(marine)
    rng = np.random.default_rng(seed ^ 0xB391)
    experience, frames = [], [snapshot(env)] if film else []
    cause = "still_alive"
    resolved_at = None
    for step in range(HORIZON):
        state, legal = perceive(env, step, time_scale=HORIZON)
        probabilities = policy(state, legal)
        cdf = np.cumsum(probabilities, axis=1, dtype=np.float64)
        cdf /= cdf[:, -1:]
        chosen = (cdf <= rng.random((3, 1))).sum(axis=1)
        logp = np.log(probabilities[np.arange(3), chosen])
        old_damage, old_survivors = damage.total, len(env.agents)
        env.step([int(action) for action in chosen])
        if film:
            frames.append(snapshot(env))
        if resolved_at is not None:
            continue
        survivors = len(env.agents)
        resolved = not env.enemies
        terminal = resolved or step == HORIZON - 1
        reward = (damage.total - old_damage) / 30. - (old_survivors - survivors)
        if resolved:
            resolved_at = step + 1
            cause = "detonated" if blast.detonated else "shot_down"
            if cause == "shot_down":
                reward += 3. + float(survivors == 3)
        experience.append((state, legal, chosen, logp, reward))
        if terminal and not film:
            break
    return Episode(
        dict(cause=cause, marines_alive=len(env.agents), end_step=resolved_at,
             rifle_damage=damage.total, reward=sum(item[-1] for item in experience)),
        experience, frames,
    )


def update(team, optimizer, episodes, rng):
    sizes = [len(episode.experience) for episode in episodes]
    columns = zip(*(entry for episode in episodes for entry in episode.experience))
    states, legal, actions, old_logp, rewards = [torch.from_numpy(np.asarray(col)) for col in columns]
    old_logp, rewards = old_logp.float(), rewards.float()
    with torch.no_grad():
        old_value = team.critic(states).squeeze(1)
        advantage = torch.zeros_like(old_value)
        end = 0
        for size in sizes:
            start, end = end, end + size
            gae, next_value = 0., 0.
            for t in reversed(range(start, end)):
                delta = rewards[t] + GAMMA * next_value - old_value[t]
                gae = delta + GAMMA * GAE_LAMBDA * gae
                advantage[t], next_value = gae, old_value[t]
        targets = advantage + old_value
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-5)
    for _ in range(4):
        for i in torch.randperm(len(states), generator=rng).split(256):
            policy = team.distribution(states[i], legal[i])
            logp = policy.log_prob(actions[i]).sum(dim=1)
            ratio = (logp - old_logp[i].sum(dim=1)).exp()
            clipped = torch.minimum(ratio * advantage[i], ratio.clamp(.8, 1.2) * advantage[i])
            critic_loss = nn.functional.mse_loss(team.critic(states[i]).squeeze(1), targets[i])
            optimizer.zero_grad()
            (-clipped.mean() + .5 * critic_loss).backward()
            nn.utils.clip_grad_norm_(team.parameters(), .5)
            optimizer.step()


def evaluate(team, split, indices):
    layouts = test_layouts(split)
    policy = numpy_policy(team)
    return [run(layouts[i], 72_003 + i * 101, policy).log for i in indices]


def train(job):
    seed, updates, batch = job
    torch.set_num_threads(1)
    torch.manual_seed(185 + seed)
    shuffle = torch.Generator().manual_seed(845 + seed)
    rng = np.random.default_rng(236 + seed)
    team = RewardTeam()
    optimizer = torch.optim.Adam(team.parameters(), lr=.0009)
    layouts = test_layouts("train")
    best_reward = -np.inf
    history = []
    for step in range(1, updates + 1):
        policy = numpy_policy(team)
        batch_episodes = [
            run(layouts[int(rng.integers(len(layouts)))], int(rng.integers(2**31)), policy)
            for _ in range(batch)
        ]
        update(team, optimizer, batch_episodes, shuffle)
        if step % 10 == 0 or step == updates:
            results = evaluate(team, "validation", VALIDATION)
            shots = sum(row["cause"] == "shot_down" for row in results)
            safe = sum(row["marines_alive"] == 3 and row["cause"] == "shot_down"
                       for row in results)
            score = float(np.mean([row["reward"] for row in results]))
            history.append(dict(seed=seed, update=step, reward=score, shot_down=shots,
                                all_alive_and_shot_down=safe, episodes=len(results)))
            if score > best_reward:
                best_reward = score
                torch.save(team.state_dict(), OUTPUT / f"seed-{seed}.pt")
            print(f"Seed {seed}, update {step}: {shots}/{len(results)} shots down, "
                  f"{safe}/{len(results)} also kept everyone alive", flush=True)
            if safe == len(results):
                break
    write_csv(OUTPUT / f"seed-{seed}-validation.csv", history)
    return seed, best_reward, step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, args.updates, args.batch) for seed in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.seeds) as pool:
        scores = list(pool.map(train, jobs))
    best_seed, best_score, actual_updates = max(scores, key=lambda pair: pair[1])
    write_csv(OUTPUT / "selection.csv",
              [dict(seed=seed, validation_reward=value, updates=updates,
                    selected=int(seed == best_seed)) for seed, value, updates in scores])
    team = RewardTeam()
    team.load_state_dict(torch.load(OUTPUT / f"seed-{best_seed}.pt", map_location="cpu",
                                    weights_only=True))
    policy = numpy_policy(team)
    holdouts = test_layouts("test")
    rows = []
    replay = None
    for i in TEST:
        seed = 630_005 + 100 * i
        film = replay is None or replay[1]["cause"] != "shot_down"
        episode = run(holdouts[i], seed, policy, film)
        row = dict(layout=i, seed=seed, **episode.log)
        rows.append(row)
        if film and (replay is None or row["cause"] == "shot_down"):
            replay = (episode.frames, row)
    write_csv(OUTPUT / "held-out.csv", rows)
    (OUTPUT / "run.txt").write_text(
        f"batch={args.batch}\nmax_updates={args.updates}\nseeds={args.seeds}\n"
        f"selected_seed={best_seed}\nselected_validation_reward={best_score}\n"
        f"selected_seed_training_episodes={actual_updates * args.batch}\n")
    video(OUTPUT / "held-out-replay.mp4", *replay, policy_label="PPO with team reward")
    print(f"Selected seed {best_seed}. Shot down: "
          f"{sum(r['cause'] == 'shot_down' for r in rows)}/{len(rows)}", flush=True)
    print(f"All three alive: {sum(r['marines_alive'] == 3 for r in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
