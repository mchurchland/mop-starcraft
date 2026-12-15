"""Matched outcome and opening-move audit for personal MOP policies."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from arena import WEST, layouts
from branch_mop import OUTPUT
from personal_mop import DISCOUNTS, HORIZON, ROOT, episode, initialize, policy
from team_entropy import (RELATIVE_INPUT_DIM, Team, numpy_policy, perceive_relative,
                          rollout, test_layouts, write_csv)


def audit(job):
    name, split, index = job
    torch.set_num_threads(1)
    if split == 'fresh':
        layout = layouts('test', seed=138977)[2*index]
        seed = 331001 + 101*index
    else:
        layout = test_layouts(split)[index]
        seed = 41000 + 100*index if split == 'validation' else 930000 + 101*index
    if name == 'original':
        source = ROOT / 'horizon120-relative-personal'
        actors = Team(RELATIVE_INPUT_DIM)
        actors.load_state_dict(torch.load(source / 'weight-000-seed-0.pt', weights_only=True))
        trace, alive, end, _ = rollout(layout, seed, numpy_policy(actors), horizon=HORIZON,
                                       time_scale=HORIZON, encoder=perceive_relative)
        entropy = DISCOUNTS @ trace[3]
        row = dict(all_alive=int(all(alive)), team_alive=sum(alive), focal_alive=int(alive[0]),
                   ent0=entropy[0], ent1=entropy[1], ent2=entropy[2], total=entropy.sum(),
                   end=end, tracked_in_first_six=int(trace[0][:6, 25].sum()))
        with (source / 'heldout-results.csv').open() as f:
            old = next(r for r in csv.DictReader(f) if int(r['layout']) == index)
        assert np.isclose(row['total'], float(old['joint_entropy']))
        row['cause'] = old['cause']
    else:
        actors = initialize(0)
        if name != 'initial':
            source = ROOT / 'horizon120-personal-multistart' if name.startswith('mc-') else OUTPUT
            file = name.replace('mc-', 'actors-')
            actors.load_state_dict(torch.load(source / f'{file}.pt', weights_only=True))
        film = split == 'test' and index == 0
        trace, row, frames = episode(layout, seed, policy(actors), film=film)
        if film:
            from quick40 import video
            video(OUTPUT / f'{name}.mp4', frames, dict(layout=index, **row),
                  'Personal MOP  |  Paired PPO', HORIZON)
    moves = trace[2][:min(row['end'] or 6, 6)]
    return dict(layout=index, seed=seed, **row, west_first_six=int((moves[:, 0] == WEST).sum()),
                opening=' '.join(''.join('x-NSEW*'[a] for a in joint)
                                 for joint in moves))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('split', choices=['test', 'validation', 'fresh'])
    args = parser.parse_args()
    if args.name == 'original' and args.split != 'test':
        parser.error('Use test to replay the original saved benchmark.')
    ids = ([i for i in range(72) if i % 4] if args.split == 'validation'
           else np.linspace(0, 143, 15, dtype=int).tolist())
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(audit, [(args.name, args.split, i) for i in ids]))
    write_csv(OUTPUT / f'{args.name}-{args.split}.csv', rows)
    print(args.name, args.split, len(rows), 'all alive', sum(r['all_alive'] for r in rows),
          'shot down', sum(r['cause']=='shot_down' for r in rows),
          'mean entropy', np.mean([[r['ent0'], r['ent1'], r['ent2']] for r in rows], axis=0))


if __name__ == '__main__':
    main()
