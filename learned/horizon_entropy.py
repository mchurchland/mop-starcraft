"""Extend the same two combat policies and rescore their action entropy."""

from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np
import torch

from fire_entropy import combat_policy
from team_entropy import ROOT, Team, numpy_policy, rollout, simulator, test_layouts

HORIZONS = (14, 24, 40, 60, 80)
DISCOUNTS = (.95, .98, .99, 1.)


def compare(job):
    model_seed, start, stop = job
    torch.set_num_threads(1)
    team = Team()
    team.load_state_dict(torch.load(ROOT / f"weight-100-seed-{model_seed}.pt",
                                    map_location="cpu", weights_only=True))
    base = numpy_policy(team)
    uniform = numpy_policy(None)
    layouts = test_layouts("test")
    rows = []
    for index in range(start, stop):
        env = simulator(layouts[index])
        policies = [combat_policy(base, env, p, extension=uniform) for p in (0., 1.)]
        for repeat in range(3):
            seed = 81000 + 100 * index + repeat
            entropy = []
            for policy in policies:
                trace, _, _, _ = rollout(layouts[index], seed, policy, horizon=max(HORIZONS))
                entropy.append(trace[3].sum(axis=1))
            delta = entropy[1] - entropy[0]
            for discount in DISCOUNTS:
                cumulative = np.cumsum(discount ** np.arange(len(delta)) * delta)
                for horizon in HORIZONS:
                    rows.append(dict(model_seed=model_seed, layout=index, repeat=repeat,
                                     horizon=horizon, discount=discount,
                                     fire_minus_learned=float(cumulative[horizon - 1])))
    return rows


def main():
    count = len(test_layouts("test"))
    jobs = [(seed, start, min(start + 12, count)) for seed in range(3)
            for start in range(0, count, 12)]
    with ProcessPoolExecutor(max_workers=15) as pool:
        raw = [row for group in pool.map(compare, jobs) for row in group]
    field = "fire_minus_learned"
    discounts = np.asarray(DISCOUNTS)
    summaries = []
    for horizon in HORIZONS:
        for discount in discounts:
            values = [row[field] for row in raw if row["horizon"] == horizon and row["discount"] == discount]
            summaries.append(dict(horizon=horizon, discount=discount, pairs=len(values),
                                  mean_gain=np.mean(values), fires_score_higher=np.mean(np.asarray(values) > 0)))
    for name, rows in (("horizon-entropy.csv", summaries), ("horizon-entropy-paired.csv", raw)):
        with (ROOT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
