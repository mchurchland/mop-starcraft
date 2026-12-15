"""Summarize learned policies on paired layouts and render example replays."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent
OBJECTIVES = ("personal", "summed", "joint", "survival")


def read_rows(name):
    with (ROOT / name).open() as handle:
        return list(csv.DictReader(handle))


def game_summary(prefix="lite"):
    rows = read_rows(f"{prefix}-results.csv")
    groups = defaultdict(list)
    everyone = ("focal_alive", "partners_alive", "team_alive", "focal_dies_both_live")
    for row in rows:
        groups[(row["stratum"], row["shared"], row["objective"])].append(row)
    print("stratum,coupling,objective,runs,focal_alive,teammates_alive,team_alive,"
          "focal_dies_both_live,all_three_alive")
    for key, group in sorted(groups.items()):
        means = ",".join(f"{np.mean([int(row[metric]) for row in group]):.4f}" for metric in everyone)
        all_alive = np.mean([int(row["team_alive"]) == 3 for row in group])
        print(",".join(key), len(group), means, f"{all_alive:.4f}", sep=",")

    # Pair both objectives on every rollout. Resample entire layout indices
    # and entire training seeds, including all repeat draws in each block.
    rng = np.random.default_rng(1671)
    seed_ids = sorted({int(row["seed"]) for row in rows})
    indices = sorted({int(row["layout"]) for row in rows})
    by_stratum = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["objective"] in ("joint", "summed"):
            key = (row["stratum"], row["shared"])
            by_stratum[key][int(row["layout"]), int(row["seed"]), row["objective"]].append(
                int(row["focal_dies_both_live"]))
    draws = 5_000
    seed_sample = rng.integers(len(seed_ids), size=(draws, len(seed_ids)))
    layout_sample = rng.integers(len(indices), size=(draws, len(indices)))
    print("\nJoint minus summed, fraction where the focal dies and both partners live")
    contrasts = {}
    for key, stratum in sorted(by_stratum.items()):
        delta = np.zeros((len(indices), len(seed_ids)))
        count = np.zeros_like(delta)
        for i, layout in enumerate(indices):
            for s, seed in enumerate(seed_ids):
                joint = stratum.get((layout, seed, "joint"), ())
                summed = stratum.get((layout, seed, "summed"), ())
                delta[i, s] = sum(joint) - sum(summed)
                count[i, s] = len(joint)
        index = layout_sample[:, :, None], seed_sample[:, None, :]
        totals = count[index].sum(axis=(1, 2))
        estimates = np.divide(delta[index].sum(axis=(1, 2)), totals,
                              out=np.full(draws, np.nan), where=totals > 0)
        estimate = delta.sum() / count.sum()
        contrasts[key] = (estimate, estimates)
        lo, hi = np.nanquantile(estimates, [.025, .975])
        print(f"{key}: {estimate:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\nEffect of sharing on the joint-minus-summed contrast")
    for stratum in ("costly_help", "self_rescue", "other"):
        independent, boot_independent = contrasts[stratum, "0"]
        shared, boot_shared = contrasts[stratum, "1"]
        lo, hi = np.nanquantile(boot_shared - boot_independent, [.025, .975])
        print(f"{stratum}: {shared - independent:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    if prefix == "fixed":
        match_window_strata(rows)


def match_window_strata(fixed):
    keys = ("layout", "tactic", "shared", "replicate", "objective", "seed")
    original = {tuple(row[k] for k in keys): row for row in read_rows("lite-results.csv")}
    matched = defaultdict(list)
    for row in fixed:
        before = original[tuple(row[k] for k in keys)]
        if before["stratum"] == row["stratum"]:
            matched[row["stratum"], row["shared"], row["objective"]].append((before, row))

    print("\nOutcomes in the intersection of the natural and fixed strata")
    print("stratum,coupling,objective,runs,blast_loss_natural,blast_loss_fixed,"
          "all_three_alive_natural,all_three_alive_fixed")
    for key, pairs in sorted(matched.items()):
        if key[0] == "other":
            continue
        left, right = zip(*pairs)
        values = [np.mean([int(row["focal_dies_both_live"]) for row in branch])
                  for branch in (left, right)]
        values += [np.mean([int(row["team_alive"]) == 3 for row in branch])
                   for branch in (left, right)]
        print(",".join(key), len(pairs), *(f"{value:.4f}" for value in values), sep=",")


def video():
    from PIL import Image, ImageDraw, ImageFont
    import torch
    from arena import HORIZON, SCRIPTS, episode, layouts, scripted_actor
    from smaclite.env.rendering.renderer import TILE_SIZE
    from train_lite import classify, network, policy

    models = torch.load(ROOT / "lite-models.pt", map_location="cpu", weights_only=True)
    actors = {}
    for objective in OBJECTIVES:
        weights = models[objective][0]
        model = network(weights["0.weight"].shape[1], weights["4.weight"].shape[0])
        model.load_state_dict(weights)
        actors[objective] = policy(model, objective)

    examples = {}
    # First shared layout by index with the stipulated reference outcomes.
    # Pick using only reference scripts, independently of learned behavior.
    for layout in layouts("test"):
        if not layout.shared:
            continue
        seed = 640_000 + layout.index * 100
        references = {name: episode(layout, seed, actor=scripted_actor(name, layout))[1]
                      for name in SCRIPTS}
        name = classify(references)
        if name != "other" and name not in examples:
            examples[name] = (layout, seed)
        if len(examples) == 2:
            break

    for name, (layout, seed) in examples.items():
        traces = [episode(layout, seed, actor=actors[obj], film=True)[2] for obj in OBJECTIVES]
        width, height = 560, 320
        font = ImageFont.truetype("DejaVuSans.ttf", 19)
        detail = ImageFont.truetype("DejaVuSans.ttf", 15)
        proc = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width * 2}x{height * 2}", "-r", "8", "-i", "-", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(ROOT / f"lite-{name.replace('_', '-')}.mp4"),
        ], stdin=subprocess.PIPE)
        for t in [0] * 8 + [i for i in range(1, HORIZON + 1) for _ in range(3)] + [HORIZON] * 12:
            sheet = Image.new("RGB", (width * 2, height * 2), "#182431")
            for i, (objective, trace) in enumerate(zip(OBJECTIVES, traces)):
                frame, alive, focal = trace[t]
                x, y = (i % 2) * width, (i // 2) * height
                view = Image.fromarray(frame)
                if focal is not None:
                    fx, fy = TILE_SIZE * focal[0], view.height - TILE_SIZE * focal[1]
                    ImageDraw.Draw(view).ellipse((fx - 18, fy - 18, fx + 18, fy + 18),
                                                 outline="#F38219", width=5)
                view = view.crop((0, 220, 864, 780)).resize((width - 12, height - 54))
                sheet.paste(view, (x + 6, y + 28))
                draw = ImageDraw.Draw(sheet)
                draw.text((x + 12, y + 3), objective.title(), font=font, fill="white")
                draw.text((x + 12, y + height - 24),
                          f"Step {t:02}  |  Focal (orange) {'alive' if alive[0] else 'dead'}"
                          f"  |  Teammates {sum(alive[1:])}/2 alive",
                          font=detail, fill="#d5e1ef")
            proc.stdin.write(sheet.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fixed-window", action="store_true")
    args = parser.parse_args()
    game_summary("fixed" if args.fixed_window else "lite")
    if args.video:
        video()
