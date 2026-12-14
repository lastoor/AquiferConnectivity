"""Plot paired 3-D path comparisons from regular_benchmark.py. No flow solve here."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

if __package__:
    from .regular_results import SEEDS, load_results, vector, write_results
else:
    from regular_results import SEEDS, load_results, vector, write_results

INK, GRAY, RULE, GRID = "#0F293D", "#465E6D", "#B8CAD4", "#DEE6EB"
BLUE, ORANGE, PURPLE, TEAL = "#005C9D", "#B34400", "#633E92", "#006B63"
H = "hausdorff_cells"
STYLES = {"particle": (BLUE, "-", "o"), "free": (ORANGE, (0, (4, 1.8)), "s"),
          "shared": (PURPLE, (0, (4, 1, 1, 1)), "^")}
med = np.median


def text(fig, x, y, line, size=12, color=INK, **kw):
    fig.text(x, y, line, fontsize=size, color=color, **kw)


def rule(fig, y, lo=.05, hi=.95, color=RULE):
    fig.add_artist(Line2D([lo, hi], [y, y], color=color, lw=.9))


def page(index, section, title, subtitle):
    fig = plt.figure(figsize=(13., 10.4), facecolor="white")
    text(fig, .05, .956, "3D  /  REGULAR RANDERS", 11, TEAL,
         weight="bold")
    text(fig, .95, .956, f"{section.upper()}     /     {index:02d}", 11, GRAY, ha="right")
    text(fig, .05, .899, title, 26, weight="bold")
    text(fig, .05, .86, subtitle, 13, GRAY)
    rule(fig, .837)
    return fig


def footer(fig, line1, line2):
    rule(fig, .099)
    text(fig, .05, .063, line1, 11.4, INK)
    text(fig, .05, .035, line2, 11.4, GRAY)


def path_key(fig, x, y, code, label):
    c, ls, marker = STYLES[code]
    fig.add_artist(Line2D([x, x+.045], [y, y], color=c, lw=2.3, ls=ls))
    fig.add_artist(Line2D([x], [y], marker=marker, color=c, lw=0., ms=6))
    text(fig, x+.056, y, label, 11.5, va="center")


def project(ax, data, coord, kinds, labels=True, small=False):
    for key in ("particle",) + tuple(kinds):
        c, ls, marker = STYLES[key]
        curve = data[{"particle": "particle_xyz", "free": "path_xyz",
                      "shared": "path_xyz_same_start"}[key]]
        width = (2.7 if key == "particle" else 2.) * (.8 if small else 1.)
        ax.plot(curve[:, 0], curve[:, coord], color=c, ls=ls, lw=width, clip_on=False)
        ax.plot(0., curve[0, coord], marker=marker, color=c, mec="white",
                mew=.6, ms=5 if small else 7, clip_on=False, zorder=4)
    ax.set(xlim=(0., 100.), ylim=(0., 80.), xticks=[0, 50, 100], yticks=[0, 40, 80])
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=.75)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.7 if small else 10, length=0, labelbottom=coord == 2,
                   labelleft=labels, colors=GRAY, pad=4)
    for spine in ax.spines.values():
        spine.set_color(RULE)
    if labels:
        ax.set_ylabel("yz"[coord-1]+"  (cells)", color=INK, fontsize=10)


def pair_plot(ax, free, shared, labels, xmax=None):
    y = np.arange(len(free))
    ax.hlines(y, free, shared, color=RULE, lw=2.)
    for vals, color, marker, name in zip((free, shared), (ORANGE, PURPLE), ("s", "^"), labels):
        ax.scatter(vals, y, c=color, marker=marker, s=65, zorder=4, edgecolors="white",
                   linewidths=.6, label=name)
    ax.set(yticks=y, yticklabels=SEEDS, ylim=(len(free)-.4, -.6),
           xlim=(0., xmax or 1.07*max(max(free), max(shared))))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=11, colors=GRAY, pad=5)
    ax.set_ylabel("Field seed", color=INK, labelpad=12)


def overview(paths, rows):
    free, shared = (vector(rows, H, i) for i in ("free", "shared"))
    seed = SEEDS[np.argsort(free, kind="stable")[4]]
    count = sum(shared + .02 < free)
    fig = page(1, "Main comparison", "Do the fastest paths follow the same corridor?",
               "Ten new conductivity fields  •  100 × 80 × 80 unit cells (x, y, z)  •  "
               "SD(ln K) = 1.5  •  cross-flow and upstream cost = 10×")
    text(fig, .05, .778, f"{med(free):.2f} cells", 24, ORANGE, weight="bold")
    text(fig, .05, .742, "Median distance, independent inlets", 12)
    text(fig, .375, .778, f"{med(shared):.2f} cells", 24, PURPLE, weight="bold")
    text(fig, .375, .742, "Median distance, same inlet", 12)
    text(fig, .695, .778, f"{count} of {len(SEEDS)} fields", 24, TEAL, weight="bold")
    text(fig, .695, .742, "Closer with a fixed launch (>0.02 cell)", 12)
    rule(fig, .708)
    text(fig, .05, .67, "Separation in three dimensions", 15, weight="bold")
    text(fig, .566, .67, f"Field {seed}  /  two projections", 15, weight="bold")
    path_key(fig, .06, .623, "free", "FMM: independent inlet")
    path_key(fig, .31, .623, "shared", "FMM: same inlet")
    path_key(fig, .567, .623, "particle", "Fastest sampled passive particle")
    ax = fig.add_axes([.11, .204, .372, .385])
    pair_plot(ax, free, shared, ("Independent", "Same inlet"))
    ax.set_xlabel("Symmetric Hausdorff distance (cells)", fontsize=11, labelpad=10)
    for j, b in [(1, .391), (2, .176)]:
        ax = fig.add_axes([.55, b, .215, .193])
        project(ax, paths[seed, "adaptive"], j, ("free", "shared"))
        if j == 2:
            ax.set_xlabel("x  (cells)", fontsize=10)
    i = SEEDS.index(seed)
    for y, label, d, color in ((.546, "Different inlets", free[i], ORANGE),
                               (.309, "Same inlet", shared[i], PURPLE)):
        text(fig, .79, y, label, 11.5, color, weight="bold")
        text(fig, .79, y-.043, f"{d:.2f} cells", 17, color, weight="bold")
    text(fig, .79, .206, "Fifth-smallest free-inlet\ndistance of ten fields.", 10.5, GRAY,
         linespacing=1.45)
    launches = vector(rows, "launched").sum()
    footer(fig, f"Particle: best per field from {launches:,} launches in total. "
           "FMM: raw adaptive Finsler fast-marching trace, before local refinement.",
           "Only the same-inlet test uses the particle’s start. Both paths end anywhere "
           "on x = 100. The particle cannot steer; the Randers model can.")
    return fig


def projections(paths, rows, shared):
    name, inlet = (("Same inlet", "shared") if shared else ("Independent inlets", "free"))
    fig = page(3 if shared else 2, "Path atlas", name+"  /  all ten fields",
               ("The FMM policy starts at the exact particle launch. The outlet remains free."
                if shared else "Particle tracking selects its fastest sampled release. "
                "FMM selects its lowest inlet grid label."))
    path_key(fig, .053, .805, "particle", "Fastest sampled particle")
    path_key(fig, .344, .805, inlet, "Raw adaptive FMM trace")
    text(fig, .593, .805, "Field seed   /   3D Hausdorff distance in cells", 11.6, GRAY, va="center")
    distances = vector(rows, H, inlet)
    for index, seed in enumerate(SEEDS):
        block, col = divmod(index, 5)
        x, top = .063+.184*col, .768-.341*block
        text(fig, x+.075, top, f"{seed}   /   {distances[index]:.2f}", 12.2, ha="center", weight="bold")
        for coord in (1, 2):
            ax = fig.add_axes([x, top-.008-coord*.143, .15, .126])
            project(ax, paths[seed, "adaptive"], coord, (inlet,), labels=col == 0, small=True)
    footer(fig, "Each pair shows y against x above and z against x below. Horizontal position "
                "is x in cells. Markers denote the inlet at x = 0.",
           "Distances use both full 3D polylines, not the projections. Arclength sampling "
           "contributes at most 0.01 cell to the reported Hausdorff distance.")
    return fig


def cost_table(rows):
    fig = page(4, "Time and action", "One passive clock, two numerical quantities",
               "The particle clock measures advection. The FMM label and the action "
               "of a reconstructed route need not agree.")
    cols = [("Seed", np.array(SEEDS), INK), ("Time", vector(rows, "particle_time"), BLUE),
            ("Action", vector(rows, "particle_action"), BLUE)]
    for inlet, c in (("free", ORANGE), ("shared", PURPLE)):
        for label, key, route in (("Label", "fm_label", "raw"), ("Raw J", "action", "raw"),
                                  ("Local J", "action", "refined"), ("Gap", "gap_pct", "raw")):
            cols.append((label, vector(rows, key, inlet, trace=route), c))
    x = np.array([.079, .162, .243, .338, .417, .496, .576, .673, .751, .830, .913])
    for a, b, group, c in ((1, 2, "Passive path", BLUE), (3, 6, "FMM: independent inlet", ORANGE),
                           (7, 10, "FMM: same inlet", PURPLE)):
        text(fig, .5*(x[a]+x[b]), .787, group, 13, c, weight="bold", ha="center")
        rule(fig, .771, x[a]-.039, x[b]+.039, c)
    for i, (label, values, c) in enumerate(cols):
        text(fig, x[i], .743, label, 11.5, c, ha="center", weight="bold")
        for j, v in enumerate([*values, med(values)]):
            is_med = j == len(SEEDS)
            if i == 0 and not j % 2:
                fig.add_artist(Rectangle((.05, .696-j*.038), .90, .036, facecolor="#F1F5F8",
                                         edgecolor="none", zorder=0))
            val = ("Median" if is_med else str(int(v))) if i == 0 else (
                f"{v:+.1f}%" if label == "Gap" else f"{v:.1f}")
            text(fig, x[i], .708-j*.038, val, 11.5, c if is_med else INK,
                 weight="bold" if is_med else "normal", ha="center")
    rule(fig, .357)
    text(fig, .05, .27, "Reading the columns", 15, weight="bold")
    text(fig, .05, .229, "J is the integrated Randers action in model time units. The passive "
         "curve is also scored with this same gauge, separately from its clock.", 11.6)
    text(fig, .05, .191, "Raw J follows the interpolated policy. Local J follows a subsequent "
         "action-only refinement with the same starting point and a free outlet.", 11.6)
    text(fig, .05, .153, "Gap = 100 × (raw J / label − 1). The median gap is calculated from "
         "the ten ratios, not from the two column medians.", 11.6)
    footer(fig, "For displacement w, decompose w into signed along-flow distance a and "
           "transverse length b. Local cost: [√((5.5a)² + (10b)²) − 4.5a] / speed.",
           "FMM uses vertex-averaged velocities and permits steering. Pollock tracking "
           "uses face-linear velocities and cannot leave the streamline.")
    return fig


def ablation(rows):
    fig = page(5, "Paired comparison", "What changed with the adaptive stencil?",
               "On the same ten fields, hold the velocity, directional costs, boundary "
               "conditions and sampled particle winners fixed.")
    faces = [med(vector(rows, "mean_faces", stencil=m)) for m in ("uniform", "adaptive")]
    old = vector(rows, "march_cpu_s", stencil="uniform")
    new = vector(rows, "march_cpu_s")
    text(fig, .05, .778, f"{faces[0]:.0f}  →  {faces[1]:.1f}", 23, TEAL, weight="bold")
    text(fig, .05, .744, "Median of mean faces per node", 11.7)
    text(fig, .371, .778, f"{med(old):.1f} s  →  {med(new):.1f} s", 23, TEAL, weight="bold")
    text(fig, .371, .744, "Median CPU time for the front solve", 11.7)
    text(fig, .699, .778, f"{med(old/new):.2f}×", 23, TEAL, weight="bold")
    text(fig, .699, .744, "Median paired CPU speedup", 11.7)
    rule(fig, .707)
    text(fig, .05, .66, "Median over fields", 14, weight="bold")
    for x, name, c in ((.514, "Independent inlet", ORANGE), (.806, "Same inlet", PURPLE)):
        text(fig, x, .66, name, 14, c, weight="bold", ha="center")
        rule(fig, .642, x-.134, x+.134, c)
        for j, lab in enumerate(("3D distance", "Action J", "|Gap|")):
            text(fig, x+.092*(j-1), .607, lab, 10.8, c, ha="center", weight="bold")
    for i, (mode, kind, desc) in enumerate((
        ("uniform", "raw", "R4 uniform  /  raw"),
        ("uniform", "refined", "R4 uniform  /  local refinement"),
        ("adaptive", "raw", "Adaptive  /  raw"),
        ("adaptive", "refined", "Adaptive  /  local refinement"))):
        y = .55-i*.063
        if kind == "raw":
            fig.add_artist(Rectangle((.05, y-.019), .90, .058, facecolor="#F1F5F8", edgecolor="none"))
        text(fig, .06, y, desc, 12, weight="bold" if kind == "raw" else "normal")
        for inlet, x in (("free", .514), ("shared", .806)):
            for j, key in enumerate((H, "action", "abs_gap_pct")):
                value = med(vector(rows, key, inlet, mode, kind))
                txt = f"{value:.2f}" if key == H else f"{value:.1f}" + ("%" if j == 2 else "")
                text(fig, x+.092*(j-1), y, txt, 12.3, ha="center")
    rule(fig, .326)
    text(fig, .05, .283, "How to interpret the changes", 14, weight="bold")
    text(fig, .05, .244, "3D distance is symmetric Hausdorff distance in cells. |Gap| is the "
         "absolute percentage difference between the route action and its grid label.", 11.6)
    text(fig, .05, .204, "A smaller gap means better agreement between a discrete value and "
         "its reconstruction. It does not measure error against a known exact solution.", 11.6)
    n = int(vector(rows, "fallback_nodes").sum())
    change = med(vector(rows, H)) - med(vector(rows, H, stencil="uniform"))
    text(fig, .05, .164, f"Uniform fallback: {n:,} nodes. Median free-inlet distance "
         f"changed by {change:+.2f} cells for the raw adaptive trace compared with the uniform trace.", 11.6)
    footer(fig, "CPU time includes stencil setup, queue processing and compiled solver startup "
           "as incurred. It excludes hydraulics, tracking, tracing and refinement.",
           "These are measured timings on this machine, not complexity bounds. "
           "The outlet-only problem is not the whole-boundary theorem.")
    return fig


def csv_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def field_values(records, name):
    values = {int(r["seed"]): float(r[name]) for r in records}
    if sorted(values) != list(SEEDS) or len(records) != len(SEEDS):
        raise ValueError(f"Expected exactly one observation per field in {name}")
    return np.array([values[s] for s in SEEDS])


def sensitivity(paths, rows, primary):
    fig = page(6, "Sampling check", "Does a denser particle search change the winner?",
               "Each search refined 64 promising starts over six rounds. "
               "The denser midpoint grid does not contain the original points.")
    inputs = [paths[s, "adaptive"] for s in SEEDS]
    original = vector(primary, "particle_time")
    second = np.array([float(x["challenge_time"]) for x in inputs])
    pooled = vector(rows, "particle_time")
    np.testing.assert_allclose(pooled, np.minimum(original, second))
    diff = 100.*(second/original-1.)
    inlets = np.array([float(x["inlet_change"]) for x in inputs])
    text(fig, .05, .774, f"{int(vector(primary,'launched').sum()):,}", 21, BLUE, weight="bold")
    text(fig, .05, .738, "Original: 1², 4² and 8² per inlet cell", 11.8)
    text(fig, .374, .774, f"{int(vector(rows,'launched').sum()-vector(primary,'launched').sum()):,}",
         21, TEAL, weight="bold")
    text(fig, .374, .738, "Additional: 16² per inlet cell", 11.8)
    text(fig, .687, .774, f"{sum(diff < 0)} of 10 fields", 21, TEAL, weight="bold")
    text(fig, .687, .738, "Earlier arrival in the denser search", 11.8)
    rule(fig, .705)
    for x, vals, title, xlabel in ((.1, diff, "Change in passive arrival time", "Denser / original − 1  (%)"),
                                   (.582, inlets, "Shift of the winning inlet", "Transverse distance  (cells)")):
        text(fig, x-.025, .653, title, 14.5, weight="bold")
        ax = fig.add_axes([x, .295, .359, .316])
        y = np.arange(len(SEEDS))
        ax.barh(y, vals, height=.54, color=[TEAL if t <= 0 else BLUE for t in vals])
        ax.set(yticks=y, yticklabels=SEEDS, ylim=(len(SEEDS)-.45, -.55))
        ax.spines[:].set_visible(False)
        ax.axvline(0, lw=1., color=INK)
        ax.tick_params(colors=GRAY, labelsize=10, length=0, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylabel("Field seed", labelpad=8)
    text(fig, .05, .192, f"Median absolute time change: {med(abs(diff)):.3f}%. "
         f"Maximum: {max(abs(diff)):.3f}%. The largest launch shift was {max(inlets):.3f} cell.", 12.5)
    text(fig, .05, .146, "Across the ten fields, switching to the pooled winner changed "
         f"median same-inlet separation from {med(vector(primary, H, 'shared')):.2f} "
         f"to {med(vector(rows, H, 'shared')):.2f} cells.", 12.5)
    footer(fig, "Launch counts include local refinement. The pooled reference retains the "
           "faster sampled trajectory in each field, not always the denser one.",
           "These tests check sampling sensitivity, not global optimality. "
           "The free-inlet FMM solve never sees either set of particle results.")
    return fig


def velocity_page(base, rows, index):
    records = csv_table(base / "velocity" / "same_wind_actions.csv")
    native, passive, raw, local = (field_values(records, k) for k in
                                  ("pollock_time", "vertex_time", "adaptive_raw_action",
                                   "adaptive_refined_action"))
    for calc, key, route in ((native, "particle_time", "raw"), (raw, "action", "raw"),
                             (local, "action", "refined")):
        np.testing.assert_allclose(calc, vector(rows, key, "shared", trace=route), rtol=1e-8)
    fig = page(index, "Velocity control", "Changing velocity interpolation changes the clock",
               "Hold the launch fixed at the winning particle’s inlet. First change only "
               "the velocity interpolation, then allow steering.")
    for x, ratio, c, descr in ((.05, passive/native, BLUE, "Passive: vertex vs face velocity"),
                              (.367, raw/passive, PURPLE, "Raw FMM vs vertex passive"),
                              (.688, local/passive, TEAL, "Local action vs vertex passive")):
        text(fig, x, .771, f"{100.*med(ratio-1.):+.1f}%", 23, c, weight="bold")
        text(fig, x, .735, descr, 11.8)
    rule(fig, .698)
    ax = fig.add_axes([.11, .251, .806, .345])
    y = np.arange(len(SEEDS))
    clocks = np.stack([native, passive, raw, local])
    ax.hlines(y, clocks.min(axis=0), clocks.max(axis=0), lw=1.6, color=RULE)
    for values, color, marker, desc in ((native, BLUE, "o", "Face-linear passive time"),
                                         (passive, INK, "D", "Vertex passive time"),
                                         (raw, PURPLE, "^", "Raw action"),
                                         (local, TEAL, "s", "Local action")):
        ax.scatter(values, y, marker=marker, color=color, s=65, edgecolors="white",
                   linewidths=.6, label=desc, zorder=3)
    ax.legend(ncols=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.04),
              fontsize=11.2, handletextpad=.5)
    ax.set(yticks=y, yticklabels=SEEDS, ylim=(len(SEEDS)-.4, -.6))
    ax.set_ylabel("Field seed", labelpad=12)
    ax.set_xlabel("Time or integrated action  (model time units)", labelpad=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GRAY, length=0, pad=5)
    text(fig, .05, .136, f"The median paired change from native tracking to the local action "
         f"was {100.*med(local/native-1.):+.1f}%. This comparison combines both effects.", 12.1)
    footer(fig, "Vertex passive time follows the trilinear FMM velocity without steering. "
           "It is not the action of the original particle curve in that field.",
           "All percentages are medians of paired ratios, not differences of medians. "
           "A lower Randers action does not imply earlier passive arrival.")
    return fig


def screening_available(base):
    """The optional screen needs pooled reference scores for both rankings."""
    files = ((base / "adaptive" / "screening.csv", "pooled_time"),
             (base / "adaptive" / "screening_dense.csv", "fm_regret_pooled"),
             (base / "uniform" / "screening_dense.csv", "fm_regret_pooled"))
    for path, key in files:
        if not path.is_file():
            return False
        with path.open(newline="") as f:
            if key not in next(csv.reader(f), []):
                return False
    return True


def screening_page(base, rows, index):
    fig = page(index, "Exploratory screening", "Can FMM narrow a passive launch search?",
               "Each field: 409,600 subface centers. Rank by FMM or inlet-normal "
               "pore speed, then compare passive travel times.")
    records = csv_table(base / "adaptive" / "screening.csv")
    dense = {mode: csv_table(base / mode / "screening_dense.csv")
             for mode in ("adaptive", "uniform")}
    budgets = (1, 4, 16, 64)
    ranked = (1, 5, 10)
    observed = vector(rows, "particle_time")
    def score(table, column, group, key):
        subset = [r for r in table if int(r[column]) == group]
        return field_values(subset, key)

    def series(table, key):
        return np.array([100.*med(score(table, "percent", p, key)) for p in ranked])

    short = {}
    for key in ("fm", "vx", "sobol"):
        values = []
        for n in budgets:
            def x(col):
                return score(records, "budget", n, col)
            np.testing.assert_allclose(x("pooled_time"), observed, rtol=1.e-8)
            if key == "sobol":
                regret = (1.+x("sobol_median_regret_grid"))*x("grid_time")/observed-1.
            else:
                regret = x(key+"_time")/observed-1.
            values.append(100.*med(regret))
        short[key] = values
    a = dense["adaptive"]
    for table in dense.values():
        for p in ranked:
            np.testing.assert_allclose(score(table, "percent", p, "fm_time") / observed - 1.,
                                       score(table, "percent", p, "fm_regret_pooled"),
                                       rtol=1.e-8, atol=1.e-10)
    counts = [int(score(a, "percent", p, "fm_includes_winner").sum()) for p in ranked]
    for left, head, labels, marks, xlabel in (
        (.103, "Separated launches", budgets,
         ((short["fm"], "Adaptive FMM", ORANGE, "o"),
          (short["vx"], "Inlet speed", BLUE, "s"),
          (short["sobol"], "Sobol", GRAY, "^")), "Number of releases, at least 5 cells apart¹"),
        (.586, "Ranked launches, no separation", [f"{p}%" for p in ranked],
         ((series(a, "fm_regret_pooled"), "Adaptive FMM", ORANGE, "o"),
          (series(a, "vx_regret_pooled"), "Inlet speed", BLUE, "s"),
          (series(dense["uniform"], "fm_regret_pooled"), "Uniform FMM", PURPLE, "^")),
         "Fraction of 409,600 releases retained")):
        text(fig, left-.05, .768, head, 15, weight="bold")
        ax = fig.add_axes([left, .378, .345, .265])
        for j, (values, name, col, marker) in enumerate(marks):
            ax.plot(np.arange(len(labels)), values, lw=2., c=col, label=name,
                    marker=marker, ls=("-", "--", ":")[j], ms=7., mec="white", mew=.5)
        ax.set(xticks=np.arange(len(labels)), xticklabels=labels)
        ax.set_ylim(bottom=0.)
        ax.set_ylabel("Median excess time (%)", labelpad=7)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRAY, length=0, pad=5)
        ax.legend(frameon=False, ncols=3, loc="lower center", fontsize=9.9, handlelength=1.8,
                  bbox_to_anchor=(.49, 1.05), handletextpad=.45, columnspacing=1.)
    text(fig, .05, .262, f"With 64 separated launches, the median excess was "
         f"{short['fm'][-1]:.1f}% for FMM versus {short['vx'][-1]:.1f}% for inlet speed.", 13,
         weight="bold")
    text(fig, .05, .215, f"Keeping the best-ranked 1% (4,096 releases) gave "
         f"{series(a, 'fm_regret_pooled')[0]:.2f}% median excess for adaptive FMM. "
         f"It included the 8×8 grid winner in {counts[0]}/10 fields.", 11.9)
    text(fig, .05, .166, "Excess time compares the earliest shortlisted passive trajectory "
         "with the pooled reference. The 8×8 grid winner is a separate, coarser target.", 11.7)
    footer(fig, "¹ Five-cell spacing applies to the FMM and inlet-speed lists only. "
           "Sobol uses the within-field median of 256 scrambled designs.",
           "Both screens reuse previously computed arrivals. This is not a wall-time "
           "speedup or evidence that the same ranking works in new aquifers.")
    return fig


def report(base, out, pooled):
    primary_paths, primary = load_results(base, False)
    write_results(out, primary_paths, primary, False)
    if pooled:
        paths, rows = load_results(base, True)
        for seed in SEEDS:
            for mode in ("adaptive", "uniform"):
                for key in ("policy_sha256", "particle_sha256", "path_xyz"):
                    np.testing.assert_array_equal(paths[seed, mode][key], primary_paths[seed, mode][key])
        write_results(out, paths, rows, True)
    else:
        paths, rows = primary_paths, primary
    pages = [
        ("overview", overview(paths, rows)),
        ("free_inlet", projections(paths, rows, False)),
        ("same_inlet", projections(paths, rows, True)),
        ("action", cost_table(rows)),
        ("ablation", ablation(rows)),
    ]
    if pooled:
        pages.append(("sampling", sensitivity(paths, rows, primary)))
        if (base / "velocity" / "same_wind_actions.csv").exists():
            pages.append(("velocity", velocity_page(base, rows, len(pages)+1)))
        if screening_available(base):
            pages.append(("screening", screening_page(base, rows, len(pages)+1)))
    ref = "POOL OF TWO SEARCHES" if pooled else "ORIGINAL SEARCH"
    final = out / ("Regular_Randers_fastest_paths.pdf" if pooled else "Regular_Randers_primary.pdf")
    with PdfPages(final, metadata={"Title": "Fastest paths in ten 3D aquifers",
                                   "Author": "AquiferConnectivity"}) as pdf:
        for name, fig in pages:
            text(fig, .306, .956, f"PARTICLE REFERENCE: {ref}", 10.5, GRAY)
            pdf.savefig(fig)
            fig.savefig(out / f"{name}.png", dpi=176)
            plt.close(fig)
    print(f"{final}: {len(pages)} pages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool16", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "axes.labelcolor": INK, "text.color": INK})
    report(args.base, args.out, args.pool16)
