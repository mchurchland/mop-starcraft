"""One-step empirical Bellman evaluation for a fixed policy on grouped states."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from soft_mop import GAMMA, OUTPUT, Learner, sample, test_layouts, write_csv


from bellman_table import fit, predict


def run(pool, root):
    from soft_mop import probabilities
    agent = Learner(0)
    agent.actors.load_state_dict(torch.load(root / 'round-40.pt', weights_only=True)['actors'])
    out = root / 'audit-round-40'
    rng = np.random.default_rng(893478)
    cases = zip(rng.integers(len(test_layouts('train')), size=192), rng.integers(2**30, size=192))
    states, _, h, _ = sample(pool, agent.actors, 'train', cases)
    with torch.no_grad():
        p, logp = probabilities(agent.actors, states[:,-1])
        entropy = torch.cat([h, -(p * logp).sum(-1)[:,None]], 1).numpy()
    table = fit(states, entropy, GAMMA)
    np.savez(out / 'bellman.npz', **table)
    ids = list(range(1,72,9))
    x, _, ent, _ = sample(pool, agent.actors, 'validation', [(i,310000+i*100) for i in ids])
    values = predict(x[:,0].numpy(), ent[:,0].numpy(), table)
    with (out / 'comparison.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['grouped'] = values[ids.index(int(row['layout'])), int(row['marine'])]
        row['error_grouped'] = row['grouped'] - float(row['measured'])
    print('Mean, MAE',values.mean(), np.mean([abs(r['error_grouped']) for r in rows]))
    write_csv(out / 'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--neural-only', action='store_true', help='Score the neural-only run')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        run(pool, OUTPUT / ('uniform' if args.neural_only else 'grouped') / f'seed-{args.seed}')
