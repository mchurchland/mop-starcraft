"""Plot the primary learned-policy outcomes."""

import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ("personal", "summed", "joint", "survival")
LABELS = ("Personal", "Summed", "Joint", "Team survival")


def read(name):
    with (ROOT / name).open() as handle:
        return list(csv.DictReader(handle))


rooms = read("rooms-results.csv")
parser = argparse.ArgumentParser()
parser.add_argument("--fixed-window", action="store_true")
args = parser.parse_args()
lite = read("fixed-results.csv" if args.fixed_window else "lite-results.csv")
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), layout="constrained", sharey=True)
for axis, title in zip(axes, ("Rooms (2 × 2)", "SMAClite: costly help", "SMAClite: all can survive")):
    axis.set_title(title, fontsize=11)
    axis.set_xticks(np.arange(4), LABELS, rotation=30, ha="right")
    axis.set_ylim(0, 1.07)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.spines[["right", "top"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=.21)
for shared, color, hatch in ((0, "#2874A6", ""), (1, "#D3993A", "//")):
    mode = ("Independent", "Shared draw")[shared]
    for axis_index, axis in enumerate(axes):
        estimates = []
        for name in NAMES:
            if axis_index == 0:
                values = [float(row["gate_rate"]) for row in rooms
                          if row["side"] == "2" and row["coupling"] == mode.lower().split()[0]
                          and row["objective"] == name]
            else:
                stratum = ("costly_help", "self_rescue")[axis_index - 1]
                values = [int(row["focal_dies_both_live"]) for row in lite
                          if row["stratum"] == stratum and row["shared"] == str(shared)
                          and row["objective"] == name]
            estimates.append(np.mean(values))
        axis.bar(np.arange(4) + .18 * (2 * shared - 1), estimates, width=.34,
                 color=color, hatch=hatch, edgecolor="#172c3e", linewidth=.4,
                 label=mode)
axes[0].set_ylabel("Fraction taking the gate")
axes[1].set_ylabel("Focal dead, both teammates alive\nFraction of runs", fontsize=9)
handles, labels = axes[2].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", fontsize=9, ncols=2, frameon=False)
fig.suptitle("Fixed seven decision combat window" if args.fixed_window else
             "Learned policies with natural encounter length", fontsize=13)
fig.savefig(ROOT / ("fixed-outcomes.png" if args.fixed_window else "learned-outcomes.png"), dpi=190)
