"""Personal MOP continuation values for the paired PPO experiment."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from branch_mop import OUTPUT as SOURCE, branch_batch, improve
from personal_mop import GAMMA, HORIZON, initialize, policy, observe, evaluate
from team_entropy import rollout, test_layouts, write_csv

OUTPUT = SOURCE / 'continuing'
TAIL = 1400
START = SOURCE / 'actors-0-12.pt'


def collect(job):
    split, index = job
    layout = test_layouts(split)[index]
    seed = 555000 + index if split == 'train' else 930000 + 101*index
    actors = initialize(0)
    actors.load_state_dict(torch.load(START, weights_only=True))
    trace, alive, end, _ = rollout(layout, seed, policy(actors), horizon=HORIZON+TAIL,
                                  encoder=observe, time_scale=HORIZON)
    features, legal, _, entropy, _ = trace
    np.savez_compressed(OUTPUT / 'data' / f'{split}-{index}.npz', x=features, legal=legal,
                        entropy=entropy, alive=alive)
    return (index, end, sum(alive))


def collect_data():
    (OUTPUT / 'data').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        for split, ids in [('train', range(96)), ('test', np.linspace(0,143,15,dtype=int).tolist())]:
            rows = list(pool.map(collect, [(split, i) for i in ids]))
            print(split, len(rows), 'active past 120', [row for row in rows if row[1] is None or row[1]>HORIZON])


def basis(x, legal, entropy):
    """Per-agent features for the stationary value after the rollout window."""
    px, py = x[..., 0], x[..., 1]
    present = x[..., 9]
    free = np.stack([np.ones_like(px), px, py, px**2, py**2, entropy,
                     *[legal[..., i] for i in range(2,6)]], axis=-1)
    active = np.stack([np.ones_like(px), entropy], axis=-1)
    phi = np.concatenate([free * (1-present[..., None]), active * present[..., None]], -1)
    return np.where(legal[..., :1], 0., phi).astype(np.float64)


def fit():
    # 120-step least-squares TD. Fit V(s) = E[G_120 + gamma^120 V(s_120)]
    # only at states after the first 120 steps. The recording cut is not death.
    matrix, rhs = 0., 0.
    for path in sorted((OUTPUT / 'data').glob('train-*.npz')):
        with np.load(path) as data:
            entropy = data['entropy'][HORIZON:].astype(np.float64)
            phi = basis(data['x'][HORIZON:], data['legal'][HORIZON:], entropy)
        g = np.zeros_like(entropy)
        g[-1] = entropy[-1]
        for t in reversed(range(len(g)-1)):
            g[t] = entropy[t] + GAMMA*g[t+1]
        future = GAMMA**HORIZON
        a = phi[:-HORIZON].reshape(-1, phi.shape[-1])
        b = phi[HORIZON:].reshape(a.shape)
        returns = (g[:-HORIZON] - future*g[HORIZON:]).ravel()
        matrix += a.T @ (a - future*b)
        rhs += a.T @ returns
    weights = np.linalg.solve(matrix + .001*np.eye(len(rhs)), rhs)
    np.save(OUTPUT / 'critic.npy', weights)
    return weights


def make_critic(weights, actors):
    predict = policy(actors)

    def value(x, legal):
        prob = predict(x, legal)
        entropy = -(prob*np.log(prob.clip(min=1e-30))).sum(axis=1)
        estimate = basis(x, legal, entropy) @ weights
        return np.clip(estimate, 0., np.log(6)/(1-GAMMA))

    return value


def audit_critic(critic):
    rows = []
    for path in sorted((OUTPUT / 'data').glob('test-*.npz')):
        with np.load(path) as data:
            x, legal = data['x'][HORIZON], data['legal'][HORIZON]
            prediction = critic(x, legal)
            measured = GAMMA**np.arange(TAIL) @ data['entropy'][HORIZON:]
            for i in range(3):
                rows.append(dict(layout=int(path.stem.split('-')[1]), marine=i,
                                 active=int(x[i,9]), alive=int(not legal[i,0]),
                                 predicted=prediction[i], measured=measured[i],
                                 error=prediction[i]-measured[i]))
    write_csv(OUTPUT / 'tail-audit.csv', rows)
    print('Mean absolute error', np.mean(np.abs([r['error'] for r in rows])))


def replay_action(job):
    layout_id, seed, row = job
    actors = initialize(0)
    actors.load_state_dict(torch.load(START, weights_only=True))
    predict = policy(actors)
    step, i, action = (int(row[k]) for k in ('step', 'marine', 'action'))
    t = 0

    def intervene(x, legal):
        nonlocal t
        prob = predict(x, legal)
        if t == step:
            prob[i] = 0
            prob[i, action] = 1
        t += 1
        return prob

    stop = step + HORIZON
    trace, _, _, _ = rollout(test_layouts('train')[layout_id], seed, intervene,
                             horizon=stop+TAIL, encoder=observe)
    scores = GAMMA**np.arange(stop+TAIL) * trace[3][:, i]
    if not np.isclose(scores[step+1:stop].sum(), float(row['simulated']), atol=1e-4):
        raise RuntimeError('Replayed branch does not match training trajectory')
    return scores[step+1:].sum()


def audit_changes():
    groups = defaultdict(list)
    with (OUTPUT / 'action-values.csv').open() as f:
        for row in csv.DictReader(f):
            groups[int(row['case']), int(row['marine'])].append(row)
    rng = np.random.default_rng(BATCH_SEED)
    cases = [(int(rng.integers(len(test_layouts('train')))), int(rng.integers(2**30)))
             for _ in range(BATCH_SIZE)]
    jobs = []
    for (case, marine), rows in groups.items():
        before = max(rows, key=lambda r: float(r['simulated']))
        after = max(rows, key=lambda r: float(r['bootstrapped']))
        if before != after:
            jobs.extend([(*cases[case], r) for r in (before, after)])
    if jobs:
        with ProcessPoolExecutor(10) as pool:
            observed = list(pool.map(replay_action, jobs))
        results = [dict(**job[2], extended=score) for job, score in zip(jobs, observed)]
        write_csv(OUTPUT / 'changed-actions.csv', results)
        print('Longer rollout favored hybrid', sum(b > a for a,b in zip(observed[::2],observed[1::2])),
              'of', len(observed)//2)


BATCH_SIZE = 24
BATCH_SEED = 98745


def experiment():
    actors = initialize(0)
    actors.load_state_dict(torch.load(START, weights_only=True))
    critic = make_critic(fit(), actors)
    audit_critic(critic)
    records = []
    with ProcessPoolExecutor(10) as pool:
        batch = branch_batch(pool, actors, np.random.default_rng(BATCH_SEED), BATCH_SIZE,
                             critic, records)
    write_csv(OUTPUT / 'action-values.csv', records)
    optimizers = [torch.optim.Adam(a.parameters(), lr=.002) for a in actors]
    improve(actors, optimizers, batch)
    torch.save(actors.state_dict(), OUTPUT / 'hybrid-update.pt')
    validation = evaluate(actors, 'validation', range(0,72,4))
    write_csv(OUTPUT / 'validation.csv', validation)
    print('All survived', sum(row['all_alive'] for row in validation), '/', len(validation))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-data', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.reuse_data:
        collect_data()
    experiment()
    audit_changes()
