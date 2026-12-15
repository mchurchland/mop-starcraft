"""Full-health SMAClite. Independent personal-entropy PPO with multiple starts."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from personal_actors import Actor, initialize, observe, policy
from team_entropy import BlastLog, ROOT, rollout, test_layouts, write_csv

OUTPUT = ROOT / "horizon120-personal-multistart"
HORIZON = 120
GAMMA = .995
DISCOUNTS = GAMMA ** np.arange(HORIZON)


def episode(layout, seed, predict, horizon=HORIZON, film=False):
    blast = BlastLog()
    trace, alive, end, frames = rollout(layout, int(seed), predict, film=film, horizon=horizon,
                                        time_scale=HORIZON, encoder=observe, blast_log=blast)
    score = DISCOUNTS[:horizon] @ trace[3]
    cause = "still_alive" if end is None else "detonated" if blast.detonated else "shot_down"
    row = dict(cause=cause, end=end, all_alive=int(all(alive)), focal_alive=int(alive[0]),
               team_alive=sum(alive), ent0=score[0], ent1=score[1], ent2=score[2],
               total=score.sum())
    return trace, row, frames


def screen(job):
    seed, scenarios, horizon = job
    predict = policy(initialize(seed))
    rows = [episode(TRAIN[i], rng_seed, predict, horizon)[1] for i, rng_seed in scenarios]
    return dict(seed=seed, horizon=horizon, layouts=len(rows),
                **{k: np.mean([row[k] for row in rows]) for k in ('ent0','ent1','ent2','total')})


TRAIN = test_layouts('train')


def starts(count, workers):
    rng = np.random.default_rng(64820)
    candidates = range(count)
    with ProcessPoolExecutor(workers) as pool:
        for n, horizon, keep in [(1, 16, 128), (5, 24, 16), (8, HORIZON, 4)]:
            scenarios = list(zip(rng.choice(len(TRAIN), n, replace=False), rng.integers(2**30, size=n)))
            scores = list(pool.map(screen, [(seed, scenarios, horizon) for seed in candidates],
                                   chunksize=max(1, min(8,len(candidates)//(workers*4)))))
            scores.sort(key=lambda r: r['total'], reverse=True)
            write_csv(OUTPUT / f'starts-{horizon}.csv', scores)
            candidates = [r['seed'] for r in scores[:keep]]
            print('Screen:', horizon, 'steps', len(scores), 'starts', scores[:2], flush=True)
    return candidates


def update(actors, optimizers, samples):
    """Monte Carlo PPO with the analytic derivative of current action entropy."""
    x, masks, actions, entropy, logp = [
        torch.from_numpy(np.stack(col)) for col in zip(*samples)
    ]
    discounts = torch.tensor(DISCOUNTS, dtype=torch.float32)
    weighted = entropy.float() * discounts[None, :, None]
    future = weighted.flip(1).cumsum(1).flip(1) - weighted
    for i, (actor, optimizer) in enumerate(zip(actors, optimizers)):
        live = ~masks[:, :, i, 0]
        # A leave-one-out baseline at the same timestep, using only this
        # Marine's other episodes. No future value estimate after death.
        returns = future[:, :, i]
        baseline = (returns.sum(0) - returns) / (len(samples) - 1)
        advantage = (returns - baseline)[live]
        times = discounts.expand_as(live)[live]
        for _ in range(4):
            dist = actor(x[:, :, i][live], masks[:, :, i][live])
            ratios = (dist.log_prob(actions[:, :, i][live]) - logp[:, :, i][live]).exp()
            clipped = torch.minimum(ratios * advantage, ratios.clamp(.85, 1.15) * advantage)
            loss = -(clipped + times * dist.entropy()).sum() / len(samples)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.)
            optimizer.step()


def evaluate(actors, split, ids):
    layouts = test_layouts(split)
    predict = policy(actors)
    results = []
    for i in ids:
        seed = 41000 + 100*i if split == 'validation' else 930000 + 101*i
        _, row, frames = episode(layouts[i], seed, predict, film=split == 'test' and i == 0)
        results.append(dict(layout=i, seed=seed, **row))
        if frames:
            from quick40 import video
            video(OUTPUT / 'replay.mp4', frames, results[-1], 'Personal MOP  |  PPO', HORIZON)
    return results


def train(job):
    seed, steps = job
    actors = initialize(seed)
    opt = [torch.optim.Adam(actor.parameters(), lr=.003) for actor in actors]
    rng = np.random.default_rng(3361)
    history = []
    for step in range(steps + 1):
        if step in (0, steps//2, steps):
            data = evaluate(actors, 'validation', range(0, 72, 4))
            score = float(np.mean([r['total'] for r in data]))
            history.append(dict(seed=seed, step=step, score=score,
                                all_alive=sum(r['all_alive'] for r in data),
                                shot_down=sum(r['cause']=='shot_down' for r in data),
                                **{k: np.mean([r[k] for r in data]) for k in ('ent0','ent1','ent2')}))
            print('Validation', seed, step, round(score,2), history[-1]['all_alive'],
                  history[-1]['shot_down'], flush=True)
            write_csv(OUTPUT / f'validation-{seed}-{step}.csv', data)
            torch.save(actors.state_dict(), OUTPUT / f'actors-{seed}-{step}.pt')
        if step == steps:
            break
        predict = policy(actors)
        samples = [episode(TRAIN[int(rng.integers(len(TRAIN)))], rng.integers(2**30), predict)[0]
                   for _ in range(8)]
        update(actors, opt, samples)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-screen', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.reuse_screen:
        with (OUTPUT / 'starts-120.csv').open() as f:
            selected = [int(r['seed']) for r in list(csv.DictReader(f))[:4]]
    else:
        selected = starts(4096, 12)
    with ProcessPoolExecutor(8) as pool:
        jobs = [(seed, 32) for seed in selected + [0, 1, 2, 3]]
        records = [r for history in pool.map(train, jobs) for r in history]
    for row in records:
        row['screened'] = int(row['seed'] in selected)
    write_csv(OUTPUT / 'training.csv', records)
    chosen = max((r for r in records if r['step'] > 0), key=lambda r: r['score'])
    actors = initialize(chosen['seed'])
    filename = "actors-{seed}-{step}.pt".format(**chosen)
    actors.load_state_dict(torch.load(OUTPUT / filename, weights_only=True))
    print('Selected', chosen, flush=True)
    write_csv(OUTPUT / 'selection.csv', [chosen])
    rows = evaluate(actors, 'test', np.linspace(0, 143, 15, dtype=int).tolist())
    write_csv(OUTPUT / 'heldout.csv', rows)
    print('Survived', sum(r['all_alive'] for r in rows), 'of', len(rows))


if __name__ == '__main__':
    main()
