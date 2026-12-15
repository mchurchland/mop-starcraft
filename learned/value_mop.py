"""A one-step least-squares TD value estimate under each frozen personal policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
import torch

from soft_mop import GAMMA, SCALE, OUTPUT, Learner, sample, probabilities, write_csv, test_layouts


@torch.no_grad()
def features(actors, x):
    p, logp = probabilities(actors, x)
    h = -(p * logp).sum(-1)
    # Separate regimes for a continuing encounter and for free exploration.
    live = ~x[...,10].bool()
    combat = x[...,9].bool() & live
    free = live & ~combat
    positions = x[...,:2]
    local = torch.cat([torch.ones_like(h[...,None]), positions, positions.square(),
                       x[...,12:16], h[...,None]], -1)
    encounter = torch.cat([local, x[...,2:9], x[...,17:20]], -1)
    phi = torch.cat([free[...,None]*local, combat[...,None]*encounter], -1)
    return phi.double().numpy(), h.double().numpy()


def fit(actors, states):
    # For each Marine, solve E[phi(s) (V(s) - gamma V(s') - H(s))] = 0.
    phi, entropy = features(actors, states.flatten(0,1))
    phi = phi.reshape(*states.shape[:3], -1)
    entropy = entropy.reshape(*states.shape[:3])
    weights = []
    for i in range(3):
        now = phi[:,:-1,i].reshape(-1, phi.shape[-1])
        nxt = phi[:,1:,i].reshape(now.shape)
        h = entropy[:,:-1,i].ravel()
        lhs = now.T @ (now - GAMMA*nxt)
        weights.append(np.linalg.solve(lhs + .01*np.eye(len(lhs)), now.T @ h))
    return np.stack(weights)


def predict(actors, states, weights):
    phi, _ = features(actors, states)
    return np.einsum('bif,if->bi', phi, weights).clip(0., SCALE)


def run(pool, root, score_only=False):
    agent = Learner(0)
    agent.actors.load_state_dict(torch.load(root / 'round-40.pt', weights_only=True)['actors'])
    out = root / 'audit-round-40'
    out.mkdir(exist_ok=True)
    if score_only:
        weights = np.load(out / 'value.npy')
    else:
        rng = np.random.default_rng(893478)
        cases = zip(rng.integers(len(test_layouts('train')), size=192), rng.integers(2**30, size=192))
        states, _, _, _ = sample(pool, agent.actors, 'train', cases)
        weights = fit(agent.actors, states)
        np.save(out / 'value.npy', weights)
    ids = list(range(1,72,9))
    initial, _, _, _ = sample(pool, agent.actors, 'validation', [(i,310000+i*100) for i in ids])
    v = predict(agent.actors, initial[:,0], weights)
    print('predicted values', v.mean(axis=0), v.mean(), flush=True)
    if score_only or (out / 'critic.csv').exists():
        with (out / 'critic.csv').open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row['lstd'] = v[ids.index(int(row['layout'])), int(row['marine'])]
            row['error_lstd'] = row['lstd'] - float(row['measured'])
        print('MAE', np.mean([abs(r['error_lstd']) for r in rows]))
        write_csv(out / 'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--neural-only', action='store_true', help='Score the neural-only run')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        run(pool, OUTPUT / ('uniform' if args.neural_only else 'grouped') / f'seed-{args.seed}', args.score_only)
