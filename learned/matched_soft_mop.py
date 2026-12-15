"""Paired evaluation of two training procedures at their fixed final checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from soft_mop import GAMMA, OUTPUT, SCALE, Learner, sample, soft_value, write_csv


@torch.no_grad()
def evaluate(pool, root):
    agent = Learner(0)
    model = torch.load(root / 'round-40.pt', weights_only=True)
    agent.actors.load_state_dict(model['actors'])
    agent.q.load_state_dict(model['q'])
    cases = [(i,930000+101*i) for i in np.linspace(0,143,15,dtype=int).tolist()]
    x, _, ent, logs = sample(pool, agent.actors, 'test', cases, 1400)
    v = soft_value(agent.q, agent.actors, x[:,0]).numpy() * SCALE
    h = (ent.numpy() * (GAMMA**np.arange(ent.shape[1]))[None,:,None]).sum(1)
    alive = (~x[:,-1,:,10].bool()).all(1)
    for k, row in enumerate(logs):
        row['all_alive_final'] = int(alive[k])
        for i in range(3):
            row[f'v{i}'] = v[k,i]
            row[f'entropy{i}'] = h[k,i]
    write_csv(root / 'matched-long.csv', logs)
    print(root.name, root.parent.name, 'alive 40, final, v, entropy, single-draw MAE',
          sum(r['all_alive'] for r in logs), int(alive.sum()), v.mean(), h.mean(), np.abs(v-h).mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool:
        for setting in ['grouped','uniform']:
            evaluate(pool, OUTPUT / setting / f'seed-{args.seed}')
