"""Paired SMAClite pilot: Baneling attacks or withdraws while besties fight."""
from __future__ import annotations
import csv
from pathlib import Path
import subprocess
import numpy as np
import gymnasium as gym
import smaclite  # registers the custom-v0 Gymnasium entry point
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MAP = ROOT / "baneling_besties.json"
HORIZON = 20


def run(seed: int, focal_action: int, film: bool = False):
    env = gym.make("smaclite/custom-v0", map_file=str(MAP),
                   render_mode="rgb_array" if film else "human").unwrapped
    env.reset(seed=seed)
    rng = np.random.default_rng(seed + 3000)
    alive_steps = np.zeros(3)
    frames = []
    mid = [1, 1, 1]
    # The two Zergling partners use the same attack policy in both branches.
    # Baneling action 6 attacks enemy 0 (kamikaze); action 5 withdraws west.
    for t in range(HORIZON):
        if film:
            frames.append(env.render().copy())
        masks = env.get_avail_actions()
        alive = np.array([i in env.agents for i in range(3)])
        alive_steps += alive
        actions = []
        for i, mask in enumerate(masks):
            legal = np.flatnonzero(mask)
            if i == 0:
                chosen = focal_action
                if chosen not in legal:
                    chosen = int(legal[0])
            else:
                # Equal fixed partners policy, with matched random legal-action
                # draws only as a fallback if the target has already died.
                chosen = 6 if 6 in legal else int(legal[int(rng.random()*len(legal))])
            actions.append(int(chosen))
        _, _, done, trunc, _ = env.step(actions)
        if t == 19 or (t < 19 and (done or trunc)):
            mid = [int(i in env.agents) for i in range(3)]
        if done or trunc:
            break
    if film:
        frames.append(env.render().copy())
    final = [int(i in env.agents) for i in range(3)]
    out = {
        "seed": seed, "opening": "attack" if focal_action == 6 else "withdraw",
        "focal_alive_steps": alive_steps[0], "bestie_alive_steps": alive_steps[1:].sum(),
        "focal_alive_20": mid[0], "besties_alive_20": sum(mid[1:]),
        "final_besties_alive": sum(final[1:]), "steps": t + 1,
        "enemy_kills": env.n_enemies - len(env.enemies),
    }
    env.close()
    return out, frames


def write_video(seed=0):
    branches = [run(seed, a, True) for a in (6, 5)]
    seqs = [b[1] for b in branches]
    width, height = seqs[0][0].shape[1], seqs[0][0].shape[0]
    outpath = ROOT / "baneling-sacrifice.mp4"
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width*2}x{height+30}", "-r", "6", "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(outpath)
    ], stdin=subprocess.PIPE)
    for t in range(max(map(len, seqs))):
        panels = []
        for i, seq in enumerate(seqs):
            step = min(t, len(seq)-1)
            im = Image.fromarray(seq[step])
            canvas = Image.new("RGB", (width, height+30), "#182431")
            canvas.paste(im, (0,30))
            ImageDraw.Draw(canvas).text((12, 8),
                f"Seed {seed}, step {step}/{HORIZON}: Baneling {'attacks (kamikaze)' if i == 0 else 'withdraws'}",
                fill="white")
            panels.append(canvas)
        combined = Image.new("RGB", (width*2,height+30), "#182431")
        combined.paste(panels[0], (0,0)); combined.paste(panels[1], (width,0))
        proc.stdin.write(combined.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    rows = []
    for seed in range(64):
        for action in (6, 5):
            result, _ = run(seed, action)
            rows.append(result)
    with (ROOT / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    write_video()
