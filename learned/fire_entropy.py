"""Evaluate actual entropy of coordinated fire versus the learned policy."""

from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np
import torch

from focus_fire import focus
from objectives import GAMMA
from team_entropy import HORIZON, ROOT, Team, numpy_policy, rollout, simulator, test_layouts


FIRE_PROBABILITIES = (0., .75, .9, 1.)


def combat_policy(base_policy, env, fire_probability, extension=None):
    def law(state, legal):
        if extension is not None and state[0] >= 1.:
            return extension(state, legal)
        if not env.enemies or fire_probability == 0.:
            return base_policy(state, legal)
        # Each Marine follows the tactical command with probability p,
        # with an independent uniform legal draw otherwise.
        commands = focus("regroup", env, legal, time=0)
        probabilities = (1. - fire_probability) * legal / legal.sum(axis=1, keepdims=True)
        probabilities[np.arange(3), commands] += fire_probability
        return probabilities
    return law


def compare(job):
    training_seed, begin, end = job
    torch.set_num_threads(1)
    team = Team()
    team.load_state_dict(torch.load(ROOT / f"weight-100-seed-{training_seed}.pt",
                                    map_location="cpu", weights_only=True))
    base_policy = numpy_policy(team)
    layouts = test_layouts("test")
    discounts = GAMMA ** np.arange(HORIZON)
    rows = []
    for index in range(begin, end):
        layout = layouts[index]
        env = simulator(layout)
        for repeat in range(3):
            seed = 81000 + 100 * index + repeat
            for fire_probability in FIRE_PROBABILITIES:
                policy = combat_policy(base_policy, env, fire_probability)
                trace, alive, clear, _ = rollout(layout, seed, policy)
                entropy_by_time = trace[3].sum(axis=1) * discounts
                cutoff = clear if clear is not None else HORIZON
                rows.append(dict(training_seed=training_seed, layout=index, repeat=repeat,
                                 fire_probability=fire_probability, survivors=sum(alive),
                                 clear_step=cutoff, threat_cleared=int(clear is not None),
                                 combat_entropy=float(entropy_by_time[:cutoff].sum()),
                                 postcombat_entropy=float(entropy_by_time[cutoff:].sum()),
                                 total_entropy=float(entropy_by_time.sum())))
    return rows


def main():
    total = len(test_layouts("test"))
    jobs = [(seed, start, min(start + 24, total)) for seed in range(3)
            for start in range(0, total, 24)]
    with ProcessPoolExecutor(max_workers=15) as pool:
        rows = [row for group in pool.map(compare, jobs) for row in group]
    with (ROOT / "fire-entropy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for chance in FIRE_PROBABILITIES:
        selected = [row for row in rows if row["fire_probability"] == chance]
        means = {key: float(np.mean([row[key] for row in selected]))
                 for key in ("clear_step", "combat_entropy", "postcombat_entropy", "total_entropy")}
        print(chance, "all survive", sum(row["survivors"] == 3 for row in selected), len(selected),
              {key: round(value, 3) for key, value in means.items()})


if __name__ == "__main__":
    main()
