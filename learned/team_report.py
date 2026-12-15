"""Summarize the three Marine weight sweep and render slow paired replays."""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from team_entropy import BlastLog, HORIZON, ROOT, Team, WEIGHTS, numpy_policy, rollout, test_layouts


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def summarize(rows, directory):
    outcomes = ("all_alive", "team_alive", "front_alive", "front_dies_both_live",
                "back_left_alive", "back_right_alive", "threat_cleared", "joint_entropy")
    if "shot_down" in rows[0]:
        outcomes += ("shot_down", "detonated")
    learned = [row for row in rows if row["percentage"] != "uniform"]
    seeds = sorted({row["training_seed"] for row in learned}, key=int)
    layouts = sorted({row["layout"] for row in learned}, key=int)
    rng = np.random.default_rng(520)
    seed_draws = rng.integers(len(seeds), size=(10_000, len(seeds)))
    layout_draws = rng.integers(len(layouts), size=(10_000, len(layouts)))
    index = seed_draws[:, :, None], layout_draws[:, None, :]
    summary, rates = [], {}

    for percentage in (*WEIGHTS, "uniform"):
        group = [row for row in rows if row["percentage"] == str(percentage)]
        if not group:
            continue
        metric = {key: np.mean([float(row[key]) for row in group]) for key in outcomes}
        metric["all_alive_and_clear"] = np.mean([
            int(row["all_alive"]) and int(row["threat_cleared"]) for row in group
        ])
        if "shot_down" in metric:
            metric["all_alive_and_shot_down"] = np.mean([
                int(row["all_alive"]) and int(row["shot_down"]) for row in group
            ])
        per_cell = {}
        for row in group:
            key = row["training_seed"], row["layout"]
            per_cell.setdefault(key, []).append(int(row["all_alive"]))
        # Uniform has no trained seeds. Reuse its one evaluation across the
        # seed axis so differences still pair on exactly the same layouts.
        rate = np.asarray([[np.mean(per_cell["0" if percentage == "uniform" else seed, layout])
                            for layout in layouts] for seed in seeds])
        rates[percentage] = rate
        low, high = np.quantile(rate[index].mean(axis=(1, 2)), [.025, .975])
        summary.append(dict(collective_percent=percentage, episodes=len(group), **metric,
                            all_alive_lo=low, all_alive_hi=high))
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    pairs = []
    for weight in WEIGHTS:
        if weight not in rates:
            continue
        for reference in (0, 100, "uniform"):
            if reference not in rates or reference == weight:
                continue
            delta = rates[weight] - rates[reference]
            low, high = np.quantile(delta[index].mean(axis=(1, 2)), [.025, .975])
            pairs.append(dict(percentage=weight, reference=reference, delta=delta.mean(),
                              low=low, high=high))
    with (directory / "paired-contrasts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    return summary


def chart(summary, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    trained = [row for row in summary if row["collective_percent"] != "uniform"]
    uniform = next(row for row in summary if row["collective_percent"] == "uniform")
    percent = np.array([row["collective_percent"] for row in trained])
    alive = np.array([row["all_alive"] for row in trained])
    fig, (first, second) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    first.errorbar(percent, alive, yerr=[
        alive - np.array([row["all_alive_lo"] for row in trained]),
        np.array([row["all_alive_hi"] for row in trained]) - alive,
    ], marker="o", capsize=4, color="#226899", label="Learned policies")
    first.axhline(uniform["all_alive"], color="#575a61", linestyle="--", label="Uniform actions")
    first.set_title("All three Marines survive")
    first.yaxis.set_major_formatter(PercentFormatter(1))
    first.set_ylim(0, 1)
    first.legend(loc="lower right", frameon=False, fontsize=9)
    if "shot_down" in uniform:
        second.plot(percent, [row["shot_down"] for row in trained], "o-", color="#226899")
        second.axhline(uniform["shot_down"], color="#575a61", linestyle="--")
        second.set_title("Baneling shot down before detonation")
        second.set_ylim(0, max(.10, min(1, 1.15 * max(row["shot_down"] for row in summary))))
        second.yaxis.set_major_formatter(PercentFormatter(1))
    else:
        second.plot(percent, [row["team_alive"] for row in trained], "o-", color="#226899")
        second.axhline(uniform["team_alive"], color="#575a61", linestyle="--")
        second.set_title("Mean number of survivors")
        second.set_ylim(0, 3)
    for axis in (first, second):
        axis.set_xticks(percent)
        axis.set_xlabel("Collective weight (%)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.23)
    fig.savefig(directory / "survival-sweep.png", dpi=190)
    plt.close(fig)


def load_policy(directory, weight, seed):
    import torch
    if weight == "uniform":
        return numpy_policy(None)
    team = Team()
    team.load_state_dict(torch.load(directory / f"weight-{weight:03}-seed-{seed}.pt",
                                    map_location="cpu", weights_only=True))
    return numpy_policy(team)


def examples(rows):
    # One fixed case and one illustrated case with an intermediate advantage.
    base = {"layout": 0, "episode_seed": 81000, "training_seed": 0}
    episodes = {}
    for row in rows:
        if row["percentage"] == "uniform":
            continue
        key = tuple(int(row[field]) for field in ("layout", "episode_seed", "training_seed"))
        outcome = "shot_down" if "shot_down" in row else "all_alive"
        episodes.setdefault(key, {})[int(row["percentage"])] = int(row[outcome])
    if "shot_down" in rows[0]:
        successes = [key for key, outcomes in episodes.items() if any(outcomes.values())]
        result = [("matched-layout", base, "Same held out layout and action draws")]
        if successes:
            layout, episode_seed, training_seed = min(successes)
            result.append(("learned-shot-down",
                           dict(layout=layout, episode_seed=episode_seed, training_seed=training_seed),
                           "Selected example of a learned team shooting down the Baneling"))
        return result
    middle_only = [key for key, outcomes in episodes.items()
                   if 0 in outcomes and 100 in outcomes and outcomes[0] == outcomes[100] == 0
                   and any(outcomes.get(weight, 0) for weight in WEIGHTS[1:-1])]
    result = [("matched-layout", base, "Same held out layout and action draws")]
    if middle_only:
        layout, episode_seed, training_seed = min(middle_only)
        result.append(("intermediate-example",
                       dict(layout=layout, episode_seed=episode_seed, training_seed=training_seed),
                       "Selected example with survival at an intermediate weight"))
    else:
        alternatives = [key for key, outcomes in episodes.items() if any(outcomes.values())]
        if alternatives:
            layout, episode_seed, training_seed = min(alternatives)
            result.append(("all-survive-example",
                           dict(layout=layout, episode_seed=episode_seed, training_seed=training_seed),
                           "Selected example where a learned team keeps all three alive"))
        else:
            result.append(("second-layout", dict(layout=2, episode_seed=81200, training_seed=0),
                           "A second held out layout with matched action draws"))
    return result


def render(rows, directory, enemy_hp, horizon):
    from PIL import Image, ImageDraw, ImageFont
    from smaclite.env.rendering.renderer import TILE_SIZE

    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 16)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    maps = test_layouts("test")
    conditions = (*[weight for weight in WEIGHTS if any(row["percentage"] == str(weight)
                                                        for row in rows)], "uniform")
    panel_width, panel_height, top = 500, 302, 66
    size = (3 * panel_width, 2 * panel_height + top)
    for name, sample, title in examples(rows):
        traces, kill_causes = [], []
        for weight in conditions:
            actor = load_policy(directory, weight, sample["training_seed"])
            blast = BlastLog()
            _, _, clear_step, frames = rollout(
                maps[sample["layout"]], sample["episode_seed"], actor, film=True,
                enemy_hp=enemy_hp, horizon=horizon, time_scale=horizon, blast_log=blast)
            traces.append(frames)
            kill_causes.append("alive" if clear_step is None else
                               "detonated" if blast.detonated else "shot down")
        output = directory / f"{name}.mp4"
        proc = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-r", "4", "-i", "-", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(output),
        ], stdin=subprocess.PIPE)
        for step in range(horizon + 1):
            canvas = Image.new("RGB", size, "#172332")
            labels = ImageDraw.Draw(canvas)
            labels.text((14, 4), title, font=heading, fill="white")
            threat_label = (f"Baneling starts at {enemy_hp:g} HP"
                            if enemy_hp is not None else "Full health Baneling")
            labels.text((14, 35),
                        f"Step {step:02} / {horizon}   |   Front Marine: orange ring   |   "
                        f"Layout {sample['layout']}   |   Training seed {sample['training_seed']}   |   "
                        f"{threat_label}",
                        font=small, fill="#cbdfef")
            for panel, (weight, trace) in enumerate(zip(conditions, traces)):
                frame, marines, threat = trace[step]
                x, y = panel % 3 * panel_width, top + (panel // 3) * panel_height
                view = Image.fromarray(frame)
                overlay = ImageDraw.Draw(view)
                for position, color in zip((*marines, threat),
                                           ("#f17812", "#0c8474", "#0c8474", "#b32b45")):
                    if position is None:
                        continue
                    mx = TILE_SIZE * position[0]
                    my = view.height - TILE_SIZE * position[1]
                    overlay.ellipse((mx-19, my-19, mx+19, my+19), outline=color, width=5)
                view = view.crop((0, 245, 940, 764)).resize((panel_width-12, panel_height-57))
                canvas.paste(view, (x+6, y+26))
                caption = f"{weight}% collective" if weight != "uniform" else "Uniform actions"
                labels.text((x+12, y+2), caption, font=font, fill="white")
                count = sum(pos is not None for pos in marines)
                labels.text((x+12, y+panel_height-27),
                            f"{count}/3 Marines alive   |   Baneling "
                            f"{'alive' if threat else kill_causes[panel]}",
                            font=small, fill="#d5e1ef")
            repeats = 8 if step == 0 else 12 if step == horizon else 3 if step <= 14 else 2
            pixels = canvas.tobytes()
            for _ in range(repeats):
                proc.stdin.write(pixels)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg could not render {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--enemy-hp", type=float)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    args = parser.parse_args()
    rows = [row for row in read(args.directory / "team-results.csv") if row["split"] == "test"]
    chart(summarize(rows, args.directory), args.directory)
    if args.video:
        render(rows, args.directory, args.enemy_hp, args.horizon)


if __name__ == "__main__":
    main()
