"""Paired bootstrap summary for the custom Baneling SMAClite pilot."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
with (ROOT / "paired.csv").open() as f:
    rows = list(csv.DictReader(f))
by_seed = {}
for row in rows:
    by_seed.setdefault(int(row["seed"]), {})[row["opening"]] = row
seeds = sorted(by_seed)
rng = np.random.default_rng(102)
B = 20_000

for metric in ["besties_alive_20", "bestie_alive_steps", "focal_alive_steps", "enemy_kills"]:
    attack = np.array([float(by_seed[s]["attack"][metric]) for s in seeds])
    withdraw = np.array([float(by_seed[s]["withdraw"][metric]) for s in seeds])
    delta = attack - withdraw
    boot = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    print(f"{metric}: attack={attack.mean():.3f}, withdraw={withdraw.mean():.3f}, "
          f"paired_delta={delta.mean():+.3f}, 95% CI=[{lo:+.3f}, {hi:+.3f}], "
          f"positive_pairs={(delta > 0).sum()}/{len(delta)}")
