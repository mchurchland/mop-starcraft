"""A capped 15-episode check with longer-horizon entropy fine tuning."""

from pathlib import Path
import subprocess

import numpy as np
import torch

from team_entropy import BlastLog, ROOT, Team, numpy_policy, optimize, rollout, test_layouts, write_csv

HORIZON = 40
GAMMA = .98
TRAINING_DRAWS = 10
TEST_INDICES = (0, 29, 58, 87, 116)
OUTPUT = ROOT / "horizon40-quick"


def run_episode(layout, seed, team, split, index, film=False):
    blast = BlastLog()
    trace, alive, cleared, frames = rollout(
        layout, seed, numpy_policy(team), film=film, horizon=HORIZON,
        time_scale=HORIZON, blast_log=blast)
    cause = ("still_alive" if cleared is None else
             "detonated" if blast.detonated else "shot_down")
    row = dict(split=split, layout=index, seed=seed, end_step=cleared,
               cause=cause, marines_alive=sum(alive))
    return trace, row, frames


def video(path, frames, row, policy_label="40-step entropy policy", horizon=HORIZON):
    from PIL import Image, ImageDraw, ImageFont
    from smaclite.env.rendering.renderer import TILE_SIZE

    width, height = 960, 560
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
    detail = ImageFont.truetype("DejaVuSans.ttf", 19)
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", "4", "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)
    for step, (frame, marines, enemy) in enumerate(frames):
        canvas = Image.new("RGB", (width, height), "#172332")
        view = Image.fromarray(frame)
        overlay = ImageDraw.Draw(view)
        for position, color in zip((*marines, enemy),
                                   ("#f17812", "#0c8474", "#0c8474", "#b32b45")):
            if position is not None:
                x, y = TILE_SIZE * position[0], view.height - TILE_SIZE * position[1]
                overlay.ellipse((x-18, y-18, x+18, y+18), outline=color, width=4)
        view = view.crop((0, 220, 940, 790)).resize((width - 24, height - 110))
        canvas.paste(view, (12, 64))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 8), f"Full-health Baneling  |  {policy_label}", fill="white", font=title)
        draw.text((14, 41), f"Step {step:02} / {horizon}  |  Test layout {row['layout']}",
                  fill="#d5e1ef", font=detail)
        cause = "alive" if enemy is not None else row["cause"].replace("_", " ")
        draw.text((14, height-33), f"Marines alive: {sum(p is not None for p in marines)}/3"
                  f"  |  Baneling: {cause}", fill="#d5e1ef", font=detail)
        repeats = 8 if step == 0 else 12 if step == horizon else 3 if step <= 12 else 1
        data = canvas.tobytes()
        for _ in range(repeats):
            proc.stdin.write(data)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Failed to render the held-out replay")


def main():
    torch.set_num_threads(1)
    torch.manual_seed(430)
    team = Team()
    team.load_state_dict(torch.load(ROOT / "weight-100-seed-0.pt",
                                    map_location="cpu", weights_only=True))
    optimizer = torch.optim.Adam(team.parameters(), lr=.0012)
    torch_rng = torch.Generator().manual_seed(541)
    rng = np.random.default_rng(389)
    train_layouts = test_layouts("train")
    held_out = test_layouts("test")
    results = []
    batch = []
    for _ in range(TRAINING_DRAWS):
        index = int(rng.integers(len(train_layouts)))
        trace, row, _ = run_episode(train_layouts[index], int(rng.integers(2**31)),
                                    team, "train", index)
        results.append(row)
        batch.append(trace)
        if len(batch) == 5:
            optimize(team, optimizer, batch, 1., torch_rng, GAMMA)
            batch.clear()
    replay = None
    for index in TEST_INDICES:
        keep = replay is None or replay[1]["cause"] != "shot_down"
        _, row, frames = run_episode(held_out[index], 81000 + 100 * index,
                                     team, "test", index, film=keep)
        results.append(row)
        if replay is None or row["cause"] == "shot_down" and keep:
            replay = (frames, row)
        print(row, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(team.state_dict(), OUTPUT / "policy.pt")
    write_csv(OUTPUT / "episodes.csv", results)
    video(OUTPUT / "held-out-replay.mp4", *replay)


if __name__ == "__main__":
    main()
