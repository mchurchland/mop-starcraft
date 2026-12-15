"""Exact entropy planning and forward simulation. Run this before render.py."""
from pathlib import Path
from functools import lru_cache
import csv, json, math
import numpy as np

ROOT = Path(__file__).resolve().parent
MOVES = [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
BASE_H, BASE_G = 20, .95

@lru_cache(None)
def room(n, h, gamma):
    cells = [(x,y) for x in range(n) for y in range(n)]
    index = {p:i for i,p in enumerate(cells)}
    edges = [[index[(x+dx,y+dy)] for dx,dy in MOVES if (x+dx,y+dy) in index] for x,y in cells]
    values = [np.zeros(len(cells))]
    policies = [None]
    for _ in range(h):
        scores = [gamma*values[-1][e] for e in edges]
        v = np.array([np.logaddexp.reduce(s) for s in scores])
        policies.append([np.exp(s-v[i]) for i,s in enumerate(scores)])
        values.append(v)
    return cells, edges, values, policies

def starts(n,h,g):
    # Own refuge is entered at the midpoint of its right edge.
    own = room(3,h,g)
    other = room(n,h,g)
    return own[2][h][own[0].index((2,1))], other[2][h][0]

def predict(n,h,g,w,scale):
    own, other = starts(n,h,g)
    group = 1 if scale=='joint' else 1/3
    coef = 1-w+w*group  # focal action entropy at the fork
    gain = g*(w*group*2*other-coef*own)
    return 1/(1+math.exp(-gain/coef))

def threshold(n,h,g,scale):
    a,b = starts(n,h,g)
    c = 1 if scale=='joint' else 1/3
    return a/(a+c*(2*b-a)) if 2*b>=a else None

def path(n,h,g,start,rng):
    cells, edges, _, pol = room(n,h,g)
    i=cells.index(start); out=[start]
    for t in range(h,0,-1):
        i=int(rng.choice(edges[i],p=pol[t][i])); out.append(cells[i])
    return out

def rollout(n,w,seed,h=BASE_H,g=BASE_G):
    rng=np.random.default_rng(seed)
    p=predict(n,h,g,w,'joint')
    save=bool(rng.random()<p)
    tracks=[None,None,None]
    if save:
        for i in [1,2]:
            tracks[i]=path(n,h,g,(0,0),rng)
    else:
        tracks[0]=path(3,h,g,(2,1),rng)
    return dict(n=n,weight=w,seed=seed,p=p,save=save,tracks=tracks)

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for h in [1,5,20,50]:
        for g in [.8,.95,.99]:
            for n in [1,2,3,5]:
                for scale in ['joint','per-capita']:
                    for w in np.linspace(0,1,101):
                        p=predict(n,h,g,w,scale)
                        rows.append((n,h,g,scale,w,p,1-p,p,1+p,threshold(n,h,g,scale)))
    with (ROOT/'sweep.csv').open('w') as f:
        writer=csv.writer(f); writer.writerow('side horizon gamma scale lambda p_sacrifice focal_survival each_partner_survival expected_survivors crossover'.split());writer.writerows(rows)
    # Independent joint-state recursion: brute-force product moves for a small case.
    cells,e,v,_=room(2,5,.95)
    j=np.zeros((4,4))
    for _ in range(5):
        j=np.array([[np.logaddexp.reduce((.95*j[np.ix_(a,b)]).ravel()) for b in e] for a in e])
    assert np.allclose(j,v[-1][:,None]+v[-1][None,:])
    for n in [1,2,3,5]:
        for scale in ['joint','per-capita']:
            t=threshold(n,20,.95,scale)
            if t is not None: assert abs(predict(n,20,.95,t,scale)-.5)<1e-10
    for n in [1,2,3,5]:
        for w in [0,.5,1]:
            trial=rollout(n,w,1)
            assert sum(s is not None for s in trial['tracks']) == 1+trial['save']
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),sharey=True,layout='constrained')
    for ax,scale,title in zip(axs,['joint','per-capita'],['Total joint entropy','Joint entropy divided by three']):
        for n in [1,2,3,5]:
            x=np.linspace(0,1,301); ax.plot(x,[predict(n,20,.95,w,scale) for w in x],label=f'{n} × {n} room',lw=2.4)
        ax.axhline(.5,color='grey',ls=':',lw=1);ax.set(xlabel='Collective weight λ',title=title,xlim=(0,1),ylim=(-.03,1.03));ax.grid(alpha=.15)
    axs[0].set_ylabel('Probability focal agent takes gate');axs[1].legend()
    fig.savefig(ROOT/'sacrifice-curves.png',dpi=180);plt.close(fig)
    demos=[[rollout(n,w,1) for w in [0,.5,1]] for n in [1,2,5]]
    (ROOT/'video-trajectories.json').write_text(json.dumps(demos,indent=1))
    for n in [1,2,3,5]:
        print(n, starts(n,20,.95),threshold(n,20,.95,'joint'),threshold(n,20,.95,'per-capita'),[round(predict(n,20,.95,w,'joint'),4) for w in [0,.5,1]])
if __name__=='__main__': main()
