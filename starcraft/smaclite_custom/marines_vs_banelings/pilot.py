"""Paired SMAClite pilot: a Marine intercepts or retreats from Banelings."""
from __future__ import annotations
import csv
from pathlib import Path
import subprocess
import numpy as np
import gymnasium as gym
import smaclite
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MAP = ROOT / "map.json"
HORIZON = 20


def run(seed: int, focal_action: int, film: bool = False):
    env = gym.make("smaclite/custom-v0", map_file=str(MAP),
                   render_mode="rgb_array" if film else "human").unwrapped
    env.reset(seed=seed)
    alive_steps = np.zeros(3)
    frames = []
    at_horizon = [1, 1, 1]
    # Agent 0 is the front Marine. East intercepts; west retreats. The two
    # teammates stop and stay clustered in both branches.
    for t in range(HORIZON):
        if film:
            frames.append(env.render().copy())
        masks = env.get_avail_actions()
        alive_steps += np.array([i in env.agents for i in range(3)])
        actions = []
        for i, mask in enumerate(masks):
            legal = np.flatnonzero(mask)
            chosen = focal_action if i == 0 else 1
            if chosen not in legal:
                chosen = int(legal[0])
            actions.append(int(chosen))
        _, _, done, trunc, _ = env.step(actions)
        if t == HORIZON - 1 or done or trunc:
            at_horizon = [int(i in env.agents) for i in range(3)]
        if done or trunc:
            break
    if film:
        frames.append(env.render().copy())
    row = {
        "seed": seed,
        "opening": "intercept" if focal_action == 4 else "retreat",
        "focal_alive_steps": float(alive_steps[0]),
        "besties_alive_steps": float(alive_steps[1:].sum()),
        "focal_alive_20": at_horizon[0],
        "besties_alive_20": sum(at_horizon[1:]),
        "banelings_destroyed": env.n_enemies - len(env.enemies),
        "steps": t + 1,
    }
    env.close()
    return row, frames


def write_video(seed=0):
    branches = [run(seed, a, True) for a in (4, 5)]
    seqs = [b[1] for b in branches]
    h, w = seqs[0][0].shape[:2]
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w*2}x{h+30}", "-r", "6", "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(ROOT / "marine-intercept.mp4")
    ], stdin=subprocess.PIPE)
    for t in range(max(map(len, seqs))):
        panels = []
        for i, seq in enumerate(seqs):
            step = min(t, len(seq) - 1)
            canvas = Image.new("RGB", (w, h + 30), "#182431")
            canvas.paste(Image.fromarray(seq[step]), (0, 30))
            text = "Marine intercepts" if i == 0 else "Marine retreats"
            ImageDraw.Draw(canvas).text((12, 8), f"Seed {seed}, step {step}: {text}", fill="white")
            panels.append(canvas)
        combined = Image.new("RGB", (w * 2, h + 30), "#182431")
        combined.paste(panels[0], (0, 0)); combined.paste(panels[1], (w, 0))
        proc.stdin.write(combined.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    rows = []
    for seed in range(64):
        for action in (4, 5):
            row, _ = run(seed, action)
            rows.append(row)
    with (ROOT / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    write_video()
