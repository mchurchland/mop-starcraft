"""Paired-seed bootstrap summary of the Marine/Baneling MOP-style sweep."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
raw = list(csv.DictReader((ROOT / "mop-paired.csv").open()))
groups = {}
for row in raw:
    key = (row["formation"], row["threat"], row["coupling"])
    groups.setdefault(key, {}).setdefault(int(row["seed"]), {})[row["opening"]] = row

rng = np.random.default_rng(3_141_592)
N_BOOT = 20_000


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def lambda50(di, dg, scale):
    dgroup = dg if scale == "total" else dg / 3
    if di < 0 < dgroup:
        return -di / (dgroup - di)
    return np.nan


for key, seeds in groups.items():
    n = len(seeds)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    di = np.array([
        float(seeds[s]["intercept"]["personal_action_entropy"])
        - float(seeds[s]["retreat"]["personal_action_entropy"])
        for s in range(n)
    ])
    dg = np.array([
        float(seeds[s]["intercept"]["group_joint_action_entropy"])
        - float(seeds[s]["retreat"]["group_joint_action_entropy"])
        for s in range(n)
    ])
    db = np.array([
        int(seeds[s]["intercept"]["besties_alive_20"])
        - int(seeds[s]["retreat"]["besties_alive_20"])
        for s in range(n)
    ])
    di_boot, dg_boot = di[boot_idx].mean(axis=1), dg[boot_idx].mean(axis=1)
    db_boot = db[boot_idx].mean(axis=1)
    print(f"\n{key}: {n} paired seeds")
    for label, data, boot in [
        ("delta_personal_H", di, di_boot),
        ("delta_group_H", dg, dg_boot),
        ("delta_besties_alive", db, db_boot),
    ]:
        lo, hi = np.quantile(boot, [.025, .975])
        print(f"  {label}: {data.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for scale in ("total", "per-capita"):
        print(f"  {scale}:", end="")
        for lam in (0, .5, 1):
            if scale == "total":
                z = (1-lam)*di.mean() + lam*dg.mean()
                bz = (1-lam)*di_boot + lam*dg_boot
            else:
                denom = (1-lam) + lam/3
                z = ((1-lam)*di.mean() + lam*dg.mean()/3) / denom
                bz = ((1-lam)*di_boot + lam*dg_boot/3) / denom
            p = sigmoid(z)
            bp = sigmoid(bz)
            lo, hi = np.quantile(bp, [.025, .975])
            print(f" lambda={lam:.1f}: {p:.3f} [{lo:.3f}, {hi:.3f}]", end=";")
        vals = np.array([lambda50(a, b, scale) for a, b in zip(di_boot, dg_boot)])
        vals = vals[np.isfinite(vals)]
        center = lambda50(di.mean(), dg.mean(), scale)
        if np.isfinite(center):
            lo, hi = np.quantile(vals, [.025, .975]) if len(vals) else (np.nan, np.nan)
            print(f" lambda50={center:.3f} [{lo:.3f}, {hi:.3f}]")
        else:
            print(" lambda50=no crossing")
