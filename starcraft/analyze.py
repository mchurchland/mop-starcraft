"""Paired differences and bootstrap intervals across matched episode seeds."""
from pathlib import Path
import argparse
import numpy as np
D=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('csv',nargs='?',default=D/'paired.csv',type=Path)
args=parser.parse_args()
x=np.genfromtxt(args.csv,names=True,delimiter=',')
advance=x[x['action']==4];withdraw=x[x['action']==5]
assert np.array_equal(advance['seed'],withdraw['seed'])
draw=np.random.default_rng(414).integers(len(advance),size=(10000,len(advance)))
def bounds(d):
    return np.percentile(d[draw].mean(axis=1),[2.5,97.5])
print('Advance minus withdraw, 95% paired bootstrap interval')
for key in ['personal_entropy','group_entropy','focal_alive_steps','partner_alive_steps','focal_alive_20','partners_alive_20']:
    delta=advance[key]-withdraw[key]
    print(key,round(delta.mean(),4),bounds(delta).round(3))
d=advance['personal_entropy']-withdraw['personal_entropy']
g=advance['group_entropy']-withdraw['group_entropy']
print('Weight   estimated P(advance)   bootstrap interval')
for w in [0,.25,.5,.75,1]:
    v=(1-w)*d+w*g
    print(w,1/(1+np.exp(-v.mean())),1/(1+np.exp(-bounds(v))))
print('crossover (only meaningful if within [0,1]):',d.mean()/(d.mean()-g.mean()))
