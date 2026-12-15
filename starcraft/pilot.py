"""Paired Monte Carlo policy evaluation in the SMAClite 3s_vs_5z benchmark."""
import os
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
import csv, math, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gymnasium as gym
import numpy as np
import smaclite
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
H=40
def episode(env,seed,action,film=False):
    env.reset(seed=seed)
    rand=np.random.default_rng(seed+7000).random((H,3))
    ent=np.zeros(3); duration=np.zeros(3); frames=[]
    for t in range(H):
        if film: frames.append(env.render().copy())
        masks=env.get_avail_actions()
        alive=np.array([i in env.agents for i in range(3)])
        duration+=alive
        acts=[]
        for i,m in enumerate(masks):
            a=np.flatnonzero(m)
            if i==0 and t<6:
                acts.append(action if action in a else int(a[0]))
            else:
                ent[i]+=.95**t*math.log(len(a))
                acts.append(int(a[int(rand[t,i]*len(a))]))
        _,_,done,trunc,_=env.step(acts)
        if t==19 or (t<19 and (done or trunc)):
            mid=[int(i in env.agents) for i in range(3)]
        if done or trunc: break
    if film: frames.append(env.render().copy())
    return [seed,action,ent[0],sum(ent),duration[0],sum(duration[1:]),mid[0],sum(mid[1:]),t+1],frames

def batch(seeds):
    e=gym.make('smaclite/3s_vs_5z-v0',disable_env_checker=True).unwrapped
    rows=[episode(e,int(seed),a)[0] for seed in seeds for a in [4,5]]
    e.close()
    return rows

def movie():
    e=gym.make('smaclite/3s_vs_5z-v0',disable_env_checker=True,render_mode='rgb_array').unwrapped
    pairs=[episode(e,0,a,True)[1] for a in [4,5]]
    e.close()
    out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x528','-r','6','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'seed-0-paired.mp4')],stdin=subprocess.PIPE)
    for t in range(max(map(len,pairs))):
        im=Image.new('RGB',(960,528),'#202b36')
        for i,seq in enumerate(pairs):
            im.paste(Image.fromarray(seq[min(t,len(seq)-1)]).resize((480,480)),(480*i,48))
            ImageDraw.Draw(im).text((12+i*480,14),f"Seed 0 | focal {'advances' if i==0 else 'withdraws'} | step {min(t,len(seq)-1)}",fill='white')
        out.stdin.write(im.tobytes())
    out.stdin.close()
    if out.wait():raise RuntimeError('video')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[r for b in pool.map(batch,np.array_split(np.arange(64),6)) for r in b]
    with (ROOT/'paired.csv').open('w') as f:
        w=csv.writer(f);w.writerow('seed action personal_entropy group_entropy focal_alive_steps partner_alive_steps focal_alive_20 partners_alive_20 steps'.split());w.writerows(rows)
    movie()
