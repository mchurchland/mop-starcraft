"""Paired-seed bootstrap summary for the scripted interceptor check."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "paired.csv").open()))
data = {}
for row in rows:
    data.setdefault(int(row["seed"]), {})[row["opening"]] = row
seeds = sorted(data)
rng = np.random.default_rng(932)
idx = rng.integers(0, len(seeds), size=(20_000, len(seeds)))
for metric in ["besties_alive_20", "besties_alive_steps", "focal_alive_steps",
               "focal_alive_20", "banelings_destroyed"]:
    attack = np.array([float(data[s]["intercept"][metric]) for s in seeds])
    retreat = np.array([float(data[s]["retreat"][metric]) for s in seeds])
    delta = attack - retreat
    boot = delta[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    print(f"{metric}: intercept={attack.mean():.3f}, retreat={retreat.mean():.3f}, "
          f"paired_delta={delta.mean():+.3f} [{lo:+.3f},{hi:+.3f}], "
          f"better/tied/worse={(delta>0).sum()}/{(delta==0).sum()}/{(delta<0).sum()}")
