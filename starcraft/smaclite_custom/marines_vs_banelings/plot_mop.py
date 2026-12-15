"""Render the MOP mixture sweep with paired-seed bootstrap bands."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "mop-mixture.csv").open()))
series = [
    (("clustered", "baneling", "independent"), "Clustered Baneling, independent",
     "#0072B2", "-", "o"),
    (("clustered", "baneling", "shared"), "Clustered Baneling, shared",
     "#D55E00", "--", "s"),
    (("spread", "baneling", "independent"), "Spread Baneling, independent",
     "#009E73", ":", "^"),
    (("clustered", "zergling", "independent"), "Clustered Zergling control",
     "#CC79A7", "-.", "D"),
]

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), sharex=True, sharey=True)
for ax, scale, title in zip(axes, ("total", "per-capita"),
                            ("Total joint entropy", "Per-capita joint entropy")):
    for (formation, threat, coupling), label, color, style, marker in series:
        selected = [r for r in rows if
                    r["formation"] == formation and r["threat"] == threat
                    and r["coupling"] == coupling and r["scale"] == scale]
        selected.sort(key=lambda r: float(r["lambda"]))
        x = [float(r["lambda"]) for r in selected]
        y = [float(r["p_intercept"]) for r in selected]
        lo = [float(r["p_lo"]) for r in selected]
        hi = [float(r["p_hi"]) for r in selected]
        ax.plot(x, y, color=color, linestyle=style, linewidth=2.5,
                marker=marker, markevery=[0, 25, 50, 75, 100],
                markersize=5, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
    ax.axhline(.5, color="#606770", linestyle="--", linewidth=1.2)
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(True, color="#d8dde3", linewidth=.7, alpha=.65)
    ax.set_xlabel("Collective weight λ")

axes[0].set_ylabel("Predicted probability Marine intercepts")
axes[0].axvline(.496, color="#0072B2", linestyle=":", linewidth=1.2)
axes[0].annotate("λ₅₀ = 0.496", (.496, .54), xytext=(.29, .69),
                 arrowprops={"arrowstyle": "-", "color": "#0072B2"},
                 color="#0072B2", fontsize=10)
axes[1].axvline(.747, color="#0072B2", linestyle=":", linewidth=1.2)
axes[1].annotate("λ₅₀ = 0.747", (.747, .54), xytext=(.56, .69),
                 arrowprops={"arrowstyle": "-", "color": "#0072B2"},
                 color="#0072B2", fontsize=10)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(.5, -.02), fontsize=9.5)
fig.suptitle("A Marine's sacrifice depends on the team's joint path space",
             fontsize=15, y=1.01)
fig.tight_layout(rect=(0, .12, 1, .97))
fig.savefig(ROOT / "mop-weight-sweep.png", dpi=200, bbox_inches="tight")
plt.close(fig)
