"""Distinguish Marine gunfire from Baneling detonation in full health runs."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np
import torch
from smaclite.env.units.targeters.targeter import KamikazeTargeter

from arena import EAST, NORTH, SHOOT, SOUTH, STOP, WEST, preferred, simulator
from team_entropy import HORIZON, ROOT, Team, WEIGHTS, numpy_policy, perceive, test_layouts


def focus(mode, env, masks, time):
    enemy = env.enemies.get(0)
    actions = [0, 0, 0]
    for i, unit in env.agents.items():
        legal = masks[i]
        if enemy is None:
            actions[i] = STOP
            continue
        distance = np.linalg.norm(unit.pos - enemy.pos)
        if mode == "stand":
            commands = (SHOOT, STOP)
        elif mode == "regroup":
            covered = any(masks[j, SHOOT] for j in (1, 2))
            commands = ((WEST, STOP) if i == 0 and not covered else
                        (SHOOT, STOP))
        else:
            # The rear Marines spread on the first step and seek firing range.
            # The lead Marine steps away between shots if the enemy is close.
            if i > 0:
                commands = ((SOUTH if i == 1 else NORTH, EAST) if time == 0 else
                            (SHOOT, EAST))
            elif distance < 4.5 and (unit.cooldown > .12 or distance < 2.2):
                commands = (WEST, SOUTH, NORTH, SHOOT)
            else:
                commands = (SHOOT, WEST)
        actions[i] = preferred(legal, *commands)
    return actions


def episode(layout, seed, policy, mode):
    env = simulator(layout)
    env.reset(seed=seed)
    draws = np.random.default_rng(seed ^ 0xA752).random((HORIZON, 3))
    detonated = False
    original = KamikazeTargeter.target

    def log_blast(targeter, origin, target, **kwargs):
        nonlocal detonated
        detonated = True
        return original(targeter, origin, target, **kwargs)

    KamikazeTargeter.target = log_blast
    try:
        for t in range(HORIZON):
            state, legal = perceive(env, t)
            if policy is None:
                action = focus(mode, env, legal, t)
            else:
                cumulative = np.cumsum(policy(state, legal), axis=-1, dtype=np.float64)
                cumulative /= cumulative[:, -1:]
                action = (cumulative <= draws[t, :, None]).sum(axis=-1)
            env.step([int(a) for a in action])
            if not env.enemies:
                return ("detonated" if detonated else "shot_down", len(env.agents))
        return ("still_alive", len(env.agents))
    finally:
        KamikazeTargeter.target = original


def job(item):
    label, training_seed = item
    torch.set_num_threads(1)
    policy = None
    if isinstance(label, int):
        model = Team()
        model.load_state_dict(torch.load(ROOT / f"weight-{label:03}-seed-{training_seed}.pt",
                                         map_location="cpu", weights_only=True))
        policy = numpy_policy(model)
    results = Counter()
    for index, layout in enumerate(test_layouts("test")):
        for repeat in range(3):
            results[episode(layout, 81000 + 100 * index + repeat, policy, label)] += 1
    return label, results


def main():
    jobs = [(name, 0) for name in ("stand", "regroup", "kite")]
    jobs += [(weight, seed) for weight in WEIGHTS for seed in range(3)]
    grouped = {}
    with ProcessPoolExecutor(max_workers=15) as pool:
        for label, results in pool.map(job, jobs):
            grouped.setdefault(label, Counter()).update(results)
    with (ROOT / "full-health-kill-modes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("policy", "episodes", "shot_down", "detonated", "still_alive",
                         "all_three_alive", "shot_down_and_all_three_alive"))
        for label, counts in grouped.items():
            total = sum(counts.values())
            def count(mode):
                return sum(n for (cause, _), n in counts.items() if cause == mode)
            rescued = sum(n for (_, alive), n in counts.items() if alive == 3)
            writer.writerow((label, total, count("shot_down"), count("detonated"),
                             count("still_alive"), rescued, counts["shot_down", 3]))


if __name__ == "__main__":
    main()
