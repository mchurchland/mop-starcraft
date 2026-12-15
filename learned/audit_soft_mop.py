"""Refit the critic with frozen policies, then score on separate simulator paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from soft_mop import GAMMA, SCALE, OUTPUT, WINDOW, Learner, sample, soft_value, write_csv, test_layouts


def refit(pool, agent, out):
    """Use fresh training transitions from the final actors, without policy updates."""
    rng = np.random.default_rng(893478)
    cases = zip(rng.integers(len(test_layouts('train')), size=192), rng.integers(2**30, size=192))
    states, actions, _, _ = sample(pool, agent.actors, 'train', cases)
    x, a, nxt = [col.flatten(0, 1) for col in (states[:,:-1], actions, states[:,1:])]
    active = x[:,:,9].any(1)
    combat, free = (torch.where(flag)[0] for flag in (active, ~active))
    torch.manual_seed(3699)
    agent.fit = torch.optim.Adam(agent.q.parameters(), lr=.0003)
    for _ in range(960):
        idx = torch.cat([group[torch.randint(len(group), (count,))]
                         for group, count in [(combat, 144), (free, 48)] if len(group)])
        agent.update(x[idx], a[idx], nxt[idx], False)
    torch.save(dict(actors=agent.actors.state_dict(), q=agent.q.state_dict(),
                    targets=agent.targets.state_dict(), gamma=GAMMA, scale=SCALE,
                    updates=agent.updates), out / 'refit.pt')


def audit(pool, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    out = path.parent / ('audit-' + path.stem)
    out.mkdir(exist_ok=True)
    agent = Learner(0)
    agent.actors.load_state_dict(checkpoint['actors'])
    agent.q.load_state_dict(checkpoint['q'])
    agent.targets.load_state_dict(checkpoint['targets'])
    agent.updates = checkpoint['updates']
    agent.actors.requires_grad_(False)
    refit(pool, agent, out)
    with torch.no_grad():
        score(pool, agent, checkpoint, out)


def score(pool, agent, checkpoint, out):
    ids = np.linspace(0,143,15,dtype=int).tolist()
    cases = [(i,930000+101*i) for i in ids]
    _, _, entropy, logs = sample(pool, agent.actors, 'test', cases)
    for log, trace in zip(logs, entropy):
        log['entropy40'] = float((GAMMA**np.arange(WINDOW) @ trace.numpy()).sum())
    write_csv(out / 'matched.csv', logs)
    print('Matched', sum(r['all_alive'] for r in logs), 'all alive,',
          sum(r['cause']=='shot_down' for r in logs), 'shot down')
    # These paths never enter replay or checkpoint selection.
    repeat = 8
    scenarios = [(i, 310000+i*100+j) for i in range(1,72,9) for j in range(repeat)]
    states, _, h, rows = sample(pool, agent.actors, 'validation', scenarios, 1400)
    assert torch.equal(states[:,0], states[::repeat,0].repeat_interleave(repeat,0))
    x = states[:,:WINDOW+1].flatten(0,1)
    dead = x[:,:,10].bool()
    if dead.any():
        assert (soft_value(agent.q,agent.actors,x)[dead] == 0.).all()
    after = soft_value(agent.q, agent.actors, states[:,0]).numpy() * SCALE
    agent.q.load_state_dict(checkpoint['q'])
    before = soft_value(agent.q, agent.actors, states[:,0]).numpy() * SCALE
    realized = (h.numpy() * (GAMMA**np.arange(h.shape[1]))[None,:,None]).sum(1)
    results = []
    for k in range(0,len(rows),repeat):
        for i in range(3):
            samples = realized[k:k+repeat,i]
            results.append(dict(layout=rows[k]['layout'], marine=i, before=before[k,i],
                                after=after[k,i], measured=samples.mean(),
                                error_before=before[k,i]-samples.mean(),
                                error_after=after[k,i]-samples.mean(),
                                standard_error=samples.std(ddof=1)/np.sqrt(repeat)))
    write_csv(out / 'critic.csv', results)
    print('Before, after, measured, MAE before and after, max missing return',
          before.mean(), after.mean(), realized.mean(),
          *[np.mean([abs(r[key]) for r in results]) for key in ['error_before','error_after']],
          SCALE * GAMMA**h.shape[1])
    print('Still in combat at 40', sum(r['end'] is None or r['end'] > WINDOW for r in rows),
          'all alive at final step', int((~states[:,-1,:,10].bool()).all(1).sum()))
    print('Alive after 40 on audit draws', sum(r['all_alive'] for r in rows), '/',len(rows),
          'dead values checked', int(dead.sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--round', type=int, default=40)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--legacy-start', action='store_true')
    parser.add_argument('--neural-only', action='store_true', help='Score the neural-only run')
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = OUTPUT if args.legacy_start else OUTPUT / ('uniform' if args.neural_only else 'grouped')
    with ProcessPoolExecutor(args.workers) as pool:
        audit(pool, root / f'seed-{args.seed}' / f'round-{args.round}.pt')
