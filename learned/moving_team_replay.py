"""Render the real SMAClite world ticks from matched encounter 61."""
import csv
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from arena import simulator
from branch_mop import OUTPUT
from personal_mop import HORIZON, episode, initialize, policy, test_layouts

COLORS = ('#ffb658', '#4fe2c3', '#86abff', '#ff657f')
NAMES = ('Focal Marine', 'Teammate 1', 'Teammate 2', 'Baneling')
MOVES = ('Inactive', 'Hold', 'Move north', 'Move south', 'Move east', 'Move west', 'Attack')
WIDTH, HEIGHT = 1440, 810
WHITE, MUTED = '#ecf3ff', '#9eafc4'


def font(size, bold=False):
    return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)


def capture():
    with (OUTPUT / 'actors-0-12-test.csv').open() as f:
        saved = next(row for row in csv.DictReader(f) if int(row['layout']) == 61)
    actors = initialize(0)
    actors.load_state_dict(torch.load(OUTPUT / 'actors-0-12.pt', weights_only=True))
    layout = test_layouts('test')[int(saved['layout'])]
    env = simulator(layout)
    world_step = env._SMACliteEnv__world_step
    positions, health = [], []

    def record():
        units = [env.agents[i] for i in range(3)] + [env.enemies.get(0)]
        positions.append([u.pos.copy() if u else (np.nan, np.nan) for u in units])
        health.append(units[-1].hp if units[-1] else 0.)

    def tick():
        if not positions:
            record()
        result = world_step()
        record()
        return result

    env._SMACliteEnv__world_step = tick
    try:
        trace, result, _ = episode(layout, int(saved['seed']), policy(actors))
    finally:
        del env._SMACliteEnv__world_step
    if (result['cause'] != saved['cause'] or result['end'] != int(saved['end'])
            or not np.isclose(result['total'], float(saved['total']))):
        raise RuntimeError('The recorded episode differs from the saved result')
    return np.asarray(positions), np.asarray(health), trace[2]


def main():
    pos, hp, actions = capture()
    ticks = (len(pos) - 1) // HORIZON
    distances = np.linalg.norm(np.diff(pos[:, :3], axis=0), axis=2)
    distance = np.vstack([np.zeros(3), distances.cumsum(0)])
    print('Distance at steps 1 and 10', distance[[ticks, 10*ticks]])
    base = Image.new('RGB', (WIDTH, HEIGHT), '#0b1422')
    label, body, title, marker = font(17, True), font(21), font(32, True), font(18, True)
    d = ImageDraw.Draw(base)
    d.text((42, 21), 'Marine movement', font=title, fill=WHITE)
    d.text((44, 67), 'SMAClite    /    Personal MOP    /    Layout 61', font=body, fill=MUTED)
    for i, name in enumerate(NAMES):
        x = 40 + 346*i
        d.rounded_rectangle((x, 651, x+322, 783), 16, fill='#152337')
        d.ellipse((x+18, 670, x+48, 700), fill=COLORS[i])
        d.text((x+33, 685), 'F12B'[i], fill='#0b1422', font=label, anchor='mm')
        d.text((x+61, 674), name, font=label, fill=COLORS[i])
    # Hold a fixed view through contact, then include the full area explored.
    lo, hi = np.nanmin(pos, axis=(0, 1)), np.nanmax(pos, axis=(0, 1))
    full_scale = min(1290/(hi[0]-lo[0]), 430/(hi[1]-lo[1]))
    out = OUTPUT / 'mobile-teammates.mp4'
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{WIDTH}x{HEIGHT}','-r','24','-i','-','-an','-c:v','libx264',
           '-threads','4','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t, points in enumerate(pos):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        step = max(0, (t-1)//ticks)
        zoom = np.clip((t/ticks-11)/3, 0., 1.)
        zoom = zoom**2 * (3-2*zoom)
        center = np.array([10.,16.5])*(1-zoom) + (hi+lo)*.5*zoom
        scale = 62*(1-zoom) + full_scale*zoom
        xy = (pos[max(0,t-20):t+1]-center)*[scale,-scale] + [720,369]
        draw.rounded_rectangle((40,113,1400,625), 18, fill='#112335')
        for n in range(0,33,2):
            x = 720+(n-center[0])*scale
            y = 369-(n-center[1])*scale
            if 51 < x < 1389:
                draw.line((x,125,x,613), fill='#1c3447' if n else '#486079', width=2)
            if 125 < y < 613:
                draw.line((52,y,1388,y), fill='#1c3447', width=2)
        draw.text((1397, 28), f'Step {(t+ticks-1)//ticks:03} / 120', anchor='ra', fill=WHITE, font=body)
        draw.text((1397, 69), 'Slow replay' if t <= ticks*12 else 'Exploration',
                  font=label, fill=MUTED, anchor='ra')
        for i, color in enumerate(COLORS):
            if not np.isfinite(points[i]).all():
                continue
            # Separate overlapping trails where the Marines use the same route.
            trail = xy[:, i] + [0, (0,-8,8,0)[i]]
            if len(trail)>1:
                draw.line([tuple(v) for v in trail], fill=color, width=4, joint='curve')
        if hp[t] and t:
            for i in range(3):
                if actions[step,i] == 6:
                    draw.line((*xy[-1,i], *xy[-1,3]), fill=COLORS[i], width=2)
        for i, color in enumerate(COLORS):
            x,y = xy[-1,i]
            if np.isnan(x):
                continue
            draw.ellipse((x-20,y-20,x+20,y+20), fill=color, outline='#0b1422', width=2)
            draw.text((x,y-1), 'F12B'[i], font=marker, fill='#0b1422', anchor='mm')
        for i in range(4):
            x = 60+i*346
            if i < 3:
                command = MOVES[actions[step,i]] if t else 'Ready'
                detail = f'{distance[t,i]:.1f} units traveled'
            else:
                command = 'Active' if hp[t] else 'Shot down'
                detail = f'{hp[t]:.1f} / 30 HP'
            draw.text((x,711),command,font=body,fill=WHITE)
            draw.text((x,746),detail,font=label,fill=MUTED)
        repeats = 36 if t in (0,len(pos)-1) else 4 if t<=ticks*12 else 1
        data = frame.tobytes()
        for _ in range(repeats):
            proc.stdin.write(data)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    main()
