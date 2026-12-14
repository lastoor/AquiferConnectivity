"""Two-switch supplement for the fixed ten-field regular benchmark."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__:
    from .regular_report import BLUE, ORANGE, TEAL, GRAY, INK, RULE, GRID, text, rule, footer
    from .ensemble_figures import path_metrics
    from .regular_benchmark import SEEDS
else:
    from regular_report import BLUE, ORANGE, TEAL, GRAY, INK, RULE, GRID, text, rule, footer
    from ensemble_figures import path_metrics
    from regular_benchmark import SEEDS


STYLES = ((BLUE, "-", "o", 3.3), (ORANGE, (0, (4., 1.7)), "s", 2.3),
          ("#1E2330", (0, (4., 1.5, 1., 1.5)), "^", 1.9))


def panel(ax, curves, coord):
    for p, (color, style, marker, width) in zip(curves, STYLES):
        ax.plot(p[:, 0], p[:, coord], c=color, lw=width, ls=style, clip_on=False)
        ax.scatter(0., p[0, coord], c=color, marker=marker, edgecolor="white",
                   linewidths=.6, s=49, zorder=4, clip_on=False)
    ax.set(xlim=(0., 100.), ylim=(0., 80.), xticks=[0, 25, 50, 75, 100],
           yticks=[0, 20, 40, 60, 80])
    ax.set_aspect("equal")
    ax.set_xlabel("x  (cells)", fontsize=10.5, color=INK)
    ax.set_ylabel("yz"[coord-1]+"  (cells)", fontsize=10.5, color=INK)
    ax.grid(color=GRID, lw=.75)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, length=0, colors=GRAY, pad=4)
    for spine in ax.spines.values():
        spine.set_color(RULE)


def draw(run):
    data, original, revised = [], [], []
    for seed in SEEDS:
        with np.load(run/"multistart"/f"candidates_{seed}.npz", allow_pickle=False) as f:
            rank = int(f["winner_rank"])
            first, best = f["refined_xyz_1"], f[f"refined_xyz_{rank}"]
            values = f["action_time"]
            np.testing.assert_equal(rank, np.argmin(values)+1)
        with np.load(run/"adaptive"/f"pooled_{seed}.npz", allow_pickle=False) as f:
            p = f["particle_xyz"]
            np.testing.assert_allclose(first, f["refined_path_xyz"], atol=1.e-8)
        original.append(path_metrics(p, first)["hausdorff_cells"])
        revised.append(path_metrics(p, best)["hausdorff_cells"])
        if rank != 1:
            data.append((seed, rank, (p, first, best), values, original[-1], revised[-1]))
    with (run/"multistart"/"halfstep.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 80 or len(data) != 2:
        raise ValueError("This supplement is designed for the ten-field, two-switch experiment")
    stable = sum(r["halfstep_selected"] == r["selected"] == "True" for r in rows)
    half = [abs(float(r["halfstep_action"])/float(r["action"])-1.) for r in rows
            if r["selected"] == "True"]
    fig = plt.figure(figsize=(13., 10.4), facecolor="white")
    text(fig, .05, .956, "3D  /  REGULAR RANDERS", 11, TEAL, weight="bold")
    text(fig, .95, .956, "SUPPLEMENT     /     EIGHT INLETS", 11, GRAY, ha="right")
    text(fig, .05, .899, "Two of ten fields switched corridors", 26, weight="bold")
    text(fig, .05, .86, "Eight inlet nodes were chosen by FMM label, at least five cells apart. "
         "The route with the lowest refined action won.", 12.7, GRAY)
    rule(fig, .837)
    for x, label, (c, ls, mark, width) in zip(
        (.055, .37, .68),
        ("Pooled particle winner", "Refined, lowest grid label", "Refined, best of eight"),
        STYLES,
    ):
        fig.add_artist(Line2D([x, x+.043], [.801, .801], color=c, lw=width, ls=ls))
        fig.add_artist(Line2D([x], [.801], marker=mark, color=c, lw=0., ms=6))
        text(fig, x+.054, .801, label, 11.5, va="center")
    for i, (seed, rank, paths, actions, before, after) in enumerate(data):
        y = .535 - i*.331
        for coord, x in ((1, .097), (2, .401)):
            panel(fig.add_axes([x, y, .222, .222]), paths, coord)
        a, b = actions[0], actions[rank-1]
        text(fig, .683, y+.196, f"Field {seed}   /   rank 1 → {rank}", 15, weight="bold")
        text(fig, .683, y+.147, f"Randers action  (−{100.*(1.-b/a):.2f}%)", 11.6, GRAY)
        text(fig, .683, y+.106, f"{a:.2f}  →  {b:.2f}", 17, TEAL, weight="bold")
        text(fig, .683, y+.058, "3D Hausdorff distance to particle", 11.5, GRAY)
        text(fig, .683, y+.017, f"{before:.2f}  →  {after:.2f} cells", 16, weight="bold")
    rule(fig, .452)
    text(fig, .05, .121, f"Across all fields, median distance fell from {np.median(original):.2f} to "
         f"{np.median(revised):.2f} cells. Halving the refinement step kept {stable}/10 winners "
         f"(action change ≤ {100.*max(half):.3f}%).", 11.6)
    footer(fig, "Only the two changed winners are shown. Particle data were used for comparison "
           "after route selection, never to choose a Finsler route.",
           "The pooled particle is the fastest sampled release from both launch searches. "
           "A lower Randers action need not mean earlier passive arrival.")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="regular_benchmark output root")
    args = parser.parse_args()
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = draw(args.out)
    for ext in ("pdf", "png"):
        fig.savefig(args.out/"multistart"/f"Inlet_switches.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
