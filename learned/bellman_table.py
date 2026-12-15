"""Empirical one-step policy evaluation with state aggregation."""
import numpy as np
import torch

def assign(x, centers):
    dist = np.square(centers).sum(1) - 2 * x @ centers.T
    return dist.argmin(axis=1)


def vectors(x, h):
    # Rows contain this Marine's policy inputs, legal actions, cooldown, HP,
    # target indicator, current entropy, and teammates' relative locations.
    parts = [x, h[...,None]]
    for k in (1, 2):
        ally = np.roll(x, k, axis=-2)
        parts.extend([ally[..., :2] - x[..., :2], ally[..., 10:11]])
    return np.concatenate(parts, axis=-1)


def fit(states, h, gamma, groups=96):
    """Group by Marine and threat presence. Estimate transitions from actual visits."""
    rng = np.random.default_rng(811)
    state = states.numpy()
    # Both endpoints need the entropy feature for assignment.
    data = vectors(state, h)
    result = {}
    for i in range(3):
        row = data[:,:,i]
        labels = np.zeros(row.shape[:2], dtype=int)
        start = 1  # 0 is absorbing
        for mode in [0, 1]:
            live = (row[:,:,10] == 0) & (row[:,:,9] == mode)
            seen = row[:,:-1][live[:,:-1]]
            if not len(seen):
                continue
            centers = seen[rng.choice(len(seen), size=min(groups, len(seen)), replace=False)]
            for _ in range(10):
                ids = assign(seen, centers)
                count = np.bincount(ids, minlength=len(centers))
                sums = np.zeros_like(centers)
                np.add.at(sums, ids, seen)
                centers = sums[count>0] / count[count>0,None]
            result[f'centers{i}_{mode}'] = centers
            labels[live] = start + assign(row[live], centers)
            start += len(centers)
        now, nxt = labels[:,:-1].ravel(), labels[:,1:].ravel()
        counts = np.zeros((start, start))
        np.add.at(counts, (now, nxt), 1.)
        sums = np.bincount(now, weights=h[:,:-1,i].ravel(), minlength=start)
        visits = np.maximum(counts.sum(1), 1.)
        # V = mean entropy + gamma * P V. State 0 has zero entropy and no exit.
        values = np.linalg.solve(np.diag(visits) - gamma * counts, sums)
        result[f'values{i}'] = values
    return result


def predict(states, h, table):
    out = np.zeros_like(h)
    features = vectors(states, h)
    for i in range(3):
        row = features[:,i]
        start = 1
        for mode in [0, 1]:
            key = f'centers{i}_{mode}'
            if key not in table:
                continue
            centers = table[key]
            live = (row[:,10] == 0) & (row[:,9] == mode)
            out[live,i] = table[f'values{i}'][start + assign(row[live], centers)]
            start += len(centers)
    return out


@torch.no_grad()
def estimate(actors, windows, gamma, probabilities):
    # Recompute current entropy on replay, including every successor.
    flat = windows.flatten(0, 1)
    p, logp = probabilities(actors, flat)
    entropy = -(p * logp).sum(-1)
    table = fit(windows, entropy.reshape(*windows.shape[:3]).numpy(), gamma)
    v = predict(flat.numpy(), entropy.numpy(), table)
    return torch.from_numpy(v).reshape(*windows.shape[:3]), table
