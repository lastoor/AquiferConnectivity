"""Render a 3D flow overview and a paired, same-inlet travel-time comparison."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#152b44"
MUTED = "#455870"
TEAL = "#006e70"
ORANGE = "#bd4900"
BLUE = "#245ba1"
PAPER = "#fafbfd"


def _frame(fig, label, title, subtitle):
    fig.text(.055, .947, label.upper(), fontsize=11, weight="bold", color=TEAL)
    fig.text(.055, .89, title, fontsize=23, weight="bold", color=INK)
    fig.text(.055, .848, subtitle, fontsize=12, color=MUTED)
    fig.add_artist(Line2D([.055, .945], [.818, .818], color="#cbd6df", lw=.9))


def _save(fig, destination):
    for suffix in (".png", ".pdf"):
        fig.savefig(destination.with_suffix(suffix), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def _sample(case, data):
    nz, ny, _ = case["k_field"].shape
    grid = np.full((nz, ny), np.nan)
    starts = case["release_xyz"]
    k = np.searchsorted(case["z_faces"], starts[:, 2]) - 1
    j = np.searchsorted(case["y_faces"], starts[:, 1]) - 1
    grid[k, j] = data
    return grid


def _overview(case, summary, path):
    nz, ny, nx = case["k_field"].shape
    lx, ly, lz = (case[f"{a}_faces"][-1] for a in "xyz")
    fig = plt.figure(figsize=(14, 8.5), facecolor=PAPER)
    _frame(fig, "01   /   Hydraulic field",
           "Three-dimensional flow through heterogeneous conductivity",
           f"{nx} × {ny} × {nz} cells (x, y, z)    /    Seed {summary['seed']}    /    "
           f"SD of ln K = {summary['actual_std_logk']:.2f}    /    Head drop = 1    /    "
           f"Porosity = {summary['porosity']:.2f}")
    x, y, z = [(case[f"{a}_faces"][1:] + case[f"{a}_faces"][:-1]) / 2 for a in "xyz"]
    qx = (case["qx"][..., 1:] + case["qx"][..., :-1]) / 2
    qy = (case["qy"][:, 1:, :] + case["qy"][:, :-1, :]) / 2
    qz = (case["qz"][1:, ...] + case["qz"][:-1, ...]) / 2
    logk = np.log(case["k_field"])
    vmax = np.max(np.abs(logk))
    # Slice colors use a common range and quiver arrows show direction only.
    slices = [
        ([.085, .515, .34, .225], logk[nz//2], qx[nz//2], qy[nz//2], y, ly,
         "y", f"A    Horizontal section at z = {z[nz//2]:g}"),
        ([.085, .211, .34, .225], logk[:, ny//2], qx[:, ny//2], qz[:, ny//2], z, lz,
         "z", f"B    Vertical section at y = {y[ny//2]:g}"),
    ]
    for i, (rect, data, u, v, lateral, extent, label, title) in enumerate(slices):
        ax = fig.add_axes(rect)
        im = ax.imshow(data, origin="lower", extent=[0, lx, 0, extent], cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
        dy, dx = max(1, len(lateral) // 5), max(1, int(np.ceil(len(x) / 10)))
        norm = np.hypot(u, v)
        ax.quiver(x[::dx], lateral[::dy], (u/norm)[::dy, ::dx], (v/norm)[::dy, ::dx],
                  width=.0036, color=INK, scale=16, pivot="mid", angles="xy",
                  headwidth=3.2, headlength=4.5)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(label, rotation=0, labelpad=13)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        if i == 1:
            ax.set_xlabel("Downstream coordinate x")
        else:
            ax.tick_params(labelbottom=False)
    cb = fig.colorbar(im, cax=fig.add_axes([.085, .097, .34, .015]), orientation="horizontal")
    cb.set_label("ln K   •   Arrows show projected Darcy-flow direction", fontsize=10)
    cb.locator = MaxNLocator(5)
    cb.update_ticks()
    fig.text(.485, .755, "C    Particle paths from the inlet to the outlet", weight="bold", fontsize=12)
    ax = fig.add_axes([.447, .201, .525, .53], projection="3d", computed_zorder=False)
    ax.set_facecolor(PAPER)
    ax.set_box_aspect([lx, ly, lz], zoom=1.14)
    ax.view_init(elev=23, azim=-62)
    ax.set_proj_type("ortho")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#ecf1f6")
        axis.set_major_locator(MaxNLocator(4, integer=True))
    ax.set(xlim=(0, lx), ylim=(0, ly), zlim=(0, lz), xlabel="x", ylabel="y", zlabel="z")
    ax.tick_params(labelsize=9, pad=0)
    offsets = case["trajectory_offsets"]
    xyz = case["trajectory_xyz"]
    best = int(case["fastest_id"])
    for i in range(len(offsets)-1):
        if i != best:
            curve = xyz[offsets[i]:offsets[i+1]]
            ax.plot(*curve.T, lw=.9, color=BLUE, alpha=.32)
    curve = case["fastest_path_xyz"]
    ax.plot(*curve.T, color="white", lw=5, zorder=5)
    ax.plot(*curve.T, color=ORANGE, lw=3, zorder=6)
    ax.scatter(*curve[[0, -1]].T, marker="o", s=40, c=ORANGE, edgecolor="white", zorder=7)
    fig.text(.492, .167, f"{summary['n_launches']} launches", color=BLUE, weight="bold", fontsize=13)
    fig.text(.649, .167, f"Earliest sampled arrival: {case['travel_time'][best]:.3f}",
             color=ORANGE, weight="bold", fontsize=13)
    fig.text(.492, .118, "One Pollock particle starts at each inlet face center.\n"
             "Paths connect recorded cell crossings; horizontal and vertical\n"
             "sections at left show the same realization.", color=MUTED, fontsize=11, va="top",
             linespacing=1.45)
    _save(fig, path / "flow_and_paths_3d")


def _comparison(case, samples, summary, path):
    methods = ["Pollock", "Advection", "Randers", "Zermelo"]
    names = {"Pollock": "Pollock particles", "DOP853": "RK reference",
             "Advection": "Advection slab", "Randers": "Randers FMM", "Zermelo": "Zermelo slab"}
    fig = plt.figure(figsize=(15, 10), facecolor=PAPER)
    _frame(fig, "02   /   Paired comparison",
           "Time to the outlet from identical inlet locations",
           f"{summary['n_launches']} launches    /    Same 3D flow field    /    "
           "Each map shows starting coordinates, not outlet coordinates.")
    vmin = min(np.min(samples[k]) for k in methods)
    vmax = max(np.max(samples[k]) for k in methods)
    ly, lz = case["y_faces"][-1], case["z_faces"][-1]
    for i, key in enumerate(methods):
        ax = fig.add_axes([.064 + i*.213, .57, .195, .19])
        im = ax.imshow(_sample(case, samples[key]), origin="lower", extent=[0, ly, 0, lz],
                       vmin=vmin, vmax=vmax, cmap="viridis", interpolation="nearest", aspect="auto")
        ax.set_title(names[key], loc="left", pad=9)
        ax.set_xlabel("y")
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        if i == 0:
            ax.set_ylabel("z", rotation=0, labelpad=13)
        else:
            ax.tick_params(labelleft=False)
        start = case["release_xyz"][np.argmin(samples[key])]
        ax.scatter(start[1], start[2], marker="*", s=135, facecolor="white", edgecolor=INK)
    cb = fig.colorbar(im, cax=fig.add_axes([.917, .57, .011, .19]))
    cb.ax.tick_params(labelsize=9)
    cb.ax.set_title("Time", fontsize=10, pad=9)
    fig.text(.064, .48, "Stars mark each method’s earliest sampled start. All times are in model units.",
             color=MUTED, fontsize=11)
    ax = fig.add_axes([.077, .113, .33, .292])
    lower, upper = vmin - .04*(vmax-vmin), vmax + .04*(vmax-vmin)
    ax.plot([lower, upper], [lower, upper], color=MUTED, lw=1.15, ls="--", label="Equal time")
    for key, color, marker in (("Advection", TEAL, "o"), ("Randers", BLUE, "^"),
                               ("Zermelo", ORANGE, "s")):
        ax.scatter(samples["Pollock"], samples[key], c=color, marker=marker, s=25, alpha=.70,
                   linewidths=.35, edgecolors="white", label=names[key])
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="Pollock travel time",
           ylabel="Grid travel time")
    ax.set_axisbelow(True)
    ax.grid(True, color="#e5ecf2", lw=.8)
    ax.set_title("Matched launches", loc="left", pad=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2, handletextpad=.45,
              columnspacing=1.2)
    fig.text(.458, .425, "Differences from Pollock", fontsize=13, weight="bold")
    xloc = [.458, .645, .73, .815, .89]
    for i, label in enumerate(("Method", "Min. time", "Median |Δ|", "Max |Δ|", "RMSE")):
        fig.text(xloc[i], .388, label, color=MUTED, fontsize=10, weight="bold",
                 ha="left" if i == 0 else "right")
    for i, key in enumerate(("DOP853", "Advection", "Randers", "Zermelo")):
        m = summary["methods"][key]
        y = .35 - .035 * i
        fig.add_artist(Line2D([.458, .892], [y+.022, y+.022], color="#dce3eb", lw=.7))
        row = (names[key], f"{m['min_time']:.2f}",
               f"{m['median_abs_relative']:.2%}" if key != "DOP853" else f"{100*m['median_abs_relative']:.1e}%",
               f"{m['max_abs_relative']:.2%}" if key != "DOP853" else f"{100*m['max_abs_relative']:.1e}%",
               f"{m['rmse']:.2f}" if key != "DOP853" else f"{m['rmse']:.1e}")
        for j, value in enumerate(row):
            fig.text(xloc[j], y, value, fontsize=10.5, ha="left" if j == 0 else "right")
    fig.text(.458, .199, "Δ = (method − Pollock) / Pollock.  RMSE is in time units.", fontsize=10, color=MUTED)
    fig.text(.458, .158,
             f"Pollock minimum: {np.min(samples['Pollock']):.2f}. The RK reference integrates the\n"
             "same face-linear velocity; advection samples a vertex-averaged field.\n"
             "Randers: perp. ratio 0.5, back factor 2. Zermelo: 0.2 × min Wₓ.\n"
             "Those last two differences are not particle-tracking errors.",
             va="top", color=INK, fontsize=11, linespacing=1.5)
    _save(fig, path / "paired_travel_times_3d")


def draw(case, samples, summary, dense, weights, path):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#b9c7d3", "axes.titleweight": "bold",
                         "axes.titlesize": 12, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        _overview(case, summary["heterogeneous"], path)
        _comparison(case, samples, summary["heterogeneous"], path)
        _dense(case, summary, dense, weights, path)


def _dense(case, summary, dense, weights, path):
    info = summary["dense"]
    fixed = summary["fixed_wind"]
    nz, ny = info["inlet_shape_zy"]
    fig = plt.figure(figsize=(15, 10), facecolor=PAPER)
    _frame(fig, "03   /   Dense sampling and sensitivity",
           "More inlet launches test the arrival-time distribution",
           f"{ny} × {nz} = {ny*nz:,} CPU particles    /    Same hydraulic grid and velocity field"
           "    /    Dense launch spacing does not refine the flow solve.")
    ly, lz = case["y_faces"][-1], case["z_faces"][-1]
    ax = fig.add_axes([.075, .515, .34, .24])
    im = ax.imshow(dense["Pollock"].reshape(nz, ny), origin="lower", extent=[0, ly, 0, lz],
                   cmap="viridis", interpolation="nearest", aspect="auto")
    ax.scatter(*info["earliest_start"][1:], marker="*", s=170, facecolor="white", edgecolor=INK)
    ax.set(xlabel="Inlet coordinate y", ylabel="Inlet coordinate z")
    ax.set_title("A    Pollock travel time by launch location", loc="left", pad=10)
    cb = fig.colorbar(im, cax=fig.add_axes([.427, .515, .012, .24]))
    cb.ax.set_title("Time", fontsize=10, pad=9)
    cb.locator = MaxNLocator(6)
    cb.update_ticks()
    ax = fig.add_axes([.565, .515, .36, .24])
    curves = (("Pollock", INK, "-"), ("Advection", TEAL, "--"),
              ("Randers", BLUE, ":"), ("Zermelo", ORANGE, "-."))
    for key, color, style in curves:
        order = np.argsort(dense[key])
        # Downsample only the drawn CDF, not diagnostics or quantiles.
        use = np.unique(np.linspace(0, len(order)-1, min(len(order), 3000)).astype(int))
        ax.plot(dense[key][order[use]], 100*np.cumsum(weights[order])[use], color=color,
                ls=style, lw=2.1, label=key)
    ax.set_axisbelow(True)
    ax.grid(True, color="#e5ecf2")
    ax.set(xlabel="Time to the outlet", ylabel="Inlet discharge fraction (%)", ylim=(-2, 102))
    ax.set_title("B    Cumulative distribution by inlet flux", loc="left", pad=10)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax = fig.add_axes([.075, .107, .364, .24])
    refinement = fixed["advection_vs_vertex_rk"]
    for k, color, marker, ls, label in (("maximum", BLUE, "o", "-", "Maximum"),
                                        ("relative_l2", TEAL, "s", "--", "Relative L₂"),
                                        ("median", ORANGE, "^", ":", "Median")):
        xx = np.arange(len(refinement))
        yy = [100*r[k] for r in refinement.values()]
        ax.plot(xx, yy, marker=marker, color=color, ls=ls, lw=2., ms=6.5, label=label)
    ax.set(xlabel="Refinement of the same interpolated velocity field",
           ylabel="Difference from vertex RK (%)", xticks=xx,
           xticklabels=[f"{f}×" for f in refinement], ylim=(0, None))
    ax.set_axisbelow(True)
    ax.grid(True, color="#e5ecf2")
    ax.set_title("C    Advection slab at fixed velocity", loc="left", pad=10)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    n = summary["heterogeneous"]["n_launches"]
    fmt = info["methods"]["Pollock"]
    fig.text(.533, .36, "What the two checks measure", fontsize=13, weight="bold")
    fig.text(.533, .314,
             f"The star marks the earliest sampled arrival ({fmt['min_time']:.3f}).\n"
             f"The flux-weighted particle mean is {fmt['flux_mean']:.4f}; pore volume\n"
             f"divided by discharge is {info['pore_volume_over_discharge']:.4f}. The grid curves use the\n"
             "same launch weights, not independently tracked water parcels.",
             fontsize=11, va="top", linespacing=1.46)
    fig.text(.533, .179,
             f"Panel C returns to the {n} inlet centers. It isolates slab error\n"
             "by integrating the same trilinear field with DOP853. Changing\n"
             f"from face-linear to trilinear velocity alone shifts the times by\n"
             f"{fixed['vertex_rk_vs_pollock']['relative_l2']:.2%} in relative L₂. These error norms do not add.",
             fontsize=11, va="top", linespacing=1.46)
    _save(fig, path / "dense_arrivals_3d")
