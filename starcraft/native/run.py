"""Native SC2 matched-option pilot. SC2PATH must point to an installed game."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from absl import flags
from smac.env import StarCraft2Env

ROOT = Path(__file__).resolve().parent
FIELDS = 'seed action personal_entropy group_entropy focal_alive_steps partner_alive_steps focal_alive_20 partners_alive_20 steps'.split()

def episode(seed, opening):
    env = StarCraft2Env(map_name='3s_vs_5z', seed=seed+1, step_mul=8)
    entropy = np.zeros(3)
    duration = np.zeros(3)
    noise = np.random.default_rng(seed+7000).random((40,3))
    try:
        env.reset()
        for t in range(40):
            masks = env.get_avail_actions()
            actions = []
            for i, mask in enumerate(masks):
                legal = np.flatnonzero(mask)
                duration[i] += (0 not in legal)
                if i == 0 and t < 6:
                    actions.append(opening if opening in legal else int(legal[0]))
                else:
                    actions.append(int(legal[int(noise[t,i]*len(legal))]))
                    entropy[i] += .95**t*math.log(len(legal))
            _, done, info = env.step(actions)
            if done and not info:
                raise RuntimeError('SC2 episode interrupted')
            if t == 19 or (t < 19 and done):
                mid = [int(env.get_unit_by_id(i).health > 0) for i in range(3)]
            if done:
                break
        if seed == 0:
            (ROOT/f'opening-{opening}.SC2Replay').write_bytes(env._controller.save_replay())
        return [seed,opening,entropy[0],entropy.sum(),duration[0],duration[1:].sum(),mid[0],sum(mid[1:]),t+1]
    finally:
        env.close()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=16)
    args=p.parse_args()
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(['native-pilot'])
    with (ROOT/'paired.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(FIELDS)
        for seed in range(args.seeds):
            for option in (4,5):
                writer.writerow(episode(seed,option))
                f.flush()
