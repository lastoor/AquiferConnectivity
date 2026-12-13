"""Paired particle and 3-D Randers fast-marching trajectories, seeds 123–132.

CLI: python ensemble_figures.py --input-dir DATA --output-dir FIGURES
Inputs: flow_{seed}.npz, pt_{seed}.npz and fm_{seed}.npz produced by the
two repositories' ensemble benchmarks with the default dimensions. Paths use (x,y,z).
Outputs: per-seed path metrics and vector figures with PNG previews. Only a
same-launch diagnostic, not the main free-inlet result, uses path_xyz_same_start.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import cKDTree

LENGTHS = np.array([100., 80., 80.])
STEP = .02
SEEDS = range(123, 133)
INK, MUTED, RULE = "#112D43", "#446078", "#BDCCD6"
BLUE, ORANGE, PURPLE, GREEN = "#005C9D", "#B84206", "#744596", "#007562"
GRID, SOFT, PAPER = "#DEE8EE", "#F3F8FB", "#FFFFFF"
FMM_DASH = (0, (3.6, 1.35))


@dataclass(frozen=True)
class Parameters:
    logk_std: float
    correlation_length_cells: float
    randers_perp_ratio: float
    randers_back_factor: float

    def __post_init__(self):
        if not (
            np.isfinite(list(asdict(self).values())).all()
            and self.logk_std >= 0.
            and self.correlation_length_cells >= 0.
            and 0. < self.randers_perp_ratio <= 1.
            and self.randers_back_factor >= 1.
        ):
            raise ValueError("Invalid conductivity or Randers parameters")

    @property
    def baseline(self):
        return self == Parameters(.55, 1.8, .5, 2.)

    @property
    def exact_cross(self):
        return 1. / self.randers_perp_ratio

    def fmm_label(self):
        if self.baseline:
            return "Finsler fast marching"
        return (f"{self.exact_cross:g}× / {self.randers_back_factor:g}× Randers"
                if not np.isclose(self.exact_cross, self.randers_back_factor)
                else f"{self.exact_cross:g}× Randers fast marching")

    def direction_note(self):
        return (f"Cost per distance relative to downstream: {self.exact_cross:g}× exactly "
                f"cross-flow and {self.randers_back_factor:g}× exactly upstream.")


def check_path(path):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Expected a finite path with rows (x,y,z)")
    if np.any(path < -1.e-7) or np.any(path > LENGTHS + 1.e-7):
        raise ValueError("Path leaves the domain")
    np.testing.assert_allclose(path[[0,-1],0], [0., LENGTHS[0]], rtol=0, atol=1.e-7)
    return path


def arc(path):
    """Accumulated 3D arclength. Remove repeated vertices, including corners."""
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0., np.cumsum(ds)]
    take = np.r_[True, np.diff(s) > 0]
    if s[-1] <= 0:
        raise ValueError("Zero-length path")
    return s[take], path[take]


def uniform(s, path, n):
    q = np.linspace(0., s[-1], n + 1)
    return np.column_stack([np.interp(q, s, v) for v in path.T])


def path_metrics(p, f, step=STEP):
    """Both directions use uniform-arclength samples with endpoints.

    For a polyline P and samples P' spaced by at most h along arc, every point
    of P lies within h/2 of P'. The directed max-min distance from P' to Q'
    differs from its continuous counterpart by at most h/2: discretizing the
    source can only reduce it by ≤h/2, discretizing the target can only increase
    it by ≤h/2. The same bound survives taking the maximum of both directions.
    This bound is on the supplied polylines and not on the physical trajectories.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Require a positive finite arclength step")
    sp, p = arc(p)
    sf, f = arc(f)
    n = int(np.ceil(max(sp[-1], sf[-1]) / step))
    a, b = uniform(sp,p,n), uniform(sf,f,n)
    ab, ba = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
    def avg(arr):
        return float((arr[1:-1].sum()+.5*(arr[0]+arr[-1])) / n)
    return dict(
        inlet_cells=float(np.linalg.norm(p[0]-f[0])),
        outlet_cells=float(np.linalg.norm(p[-1]-f[-1])),
        hausdorff_cells=float(max(ab.max(), ba.max())),
        mean_nearest_cells=.5*(avg(ab)+avg(ba)),
        equal_arc_rms_cells=float(np.sqrt(avg(((a-b)**2).sum(axis=1)))),
        particle_length_cells=float(sp[-1]), finsler_length_cells=float(sf[-1]),
        particle_x_backtrack_cells=float(-np.minimum(np.diff(p[:,0]),0).sum()),
        finsler_x_backtrack_cells=float(-np.minimum(np.diff(f[:,0]),0).sum()),
    )


def read_data(base):
    items = []
    parameters = None
    for seed in SEEDS:
        with np.load(base / f"flow_{seed}.npz") as flow:
            # Prevent a different ensemble being silently given these panel labels.
            if int(flow["seed"]) != seed or flow["k_field"].shape != (80, 80, 100):
                raise ValueError("Expected the 100 × 80 × 80 default test ensemble")
            np.testing.assert_allclose(flow["spacing"], np.ones(3))
            logk_std, ell = float(flow["std"]), float(flow["correlation_length"])
        with np.load(base / f"pt_{seed}.npz") as tr, np.load(base / f"fm_{seed}.npz") as fm:
            for src in (tr, fm):
                if "seed" in src and int(src["seed"]) != seed:
                    raise ValueError("Mismatched field identifier")
            np.testing.assert_allclose(fm["spacing"], np.ones(3))
            config = Parameters(logk_std, ell, float(fm["perp_ratio"]), float(fm["back_factor"]))
            if parameters is None:
                parameters = config
            if config != parameters:
                raise ValueError(f"Seed {seed} uses different conductivity or Randers parameters")
            pt, ff = check_path(tr["fastest_path_xyz"]), check_path(fm["path_xyz"])
            times = tr["fastest_path_time"]
            if times.shape != (len(pt),) or times[0] != 0 or not np.all(np.diff(times) >= 0):
                raise ValueError(f"Invalid time sequence for seed {seed}")
            tv = float(fm["fm_time"])
            if "T_inlet" in fm:
                if fm["T_inlet"].shape != (81,81):
                    raise ValueError(f"Expected the full inlet grid for seed {seed}")
                np.testing.assert_allclose(fm["T_inlet"].min(), tv, rtol=1.e-10)
            row = dict(seed=seed, particle_time=float(times[-1]), finsler_value=tv,
                       finsler_action=float(fm["action_time"]), **path_metrics(pt, ff))
            for key, path in (("particle", pt), ("finsler", ff)):
                for side,i in (("in", 0), ("out",-1)):
                    for j,label in enumerate("yz", 1):
                        row[f"{key}_{side}_{label}"] = float(path[i,j])
            if not np.isfinite(list(row.values())).all() or min(row[k] for k in
                    ("particle_time", "finsler_value", "finsler_action")) <= 0:
                raise ValueError(f"Invalid cost in seed {seed}")
            for k in ("n_launched", "n_arrived"):
                if k in tr:
                    row[k] = int(tr[k])
            if "alternative_path_xyz" in tr:
                other = check_path(tr["alternative_path_xyz"])
                row["alternative_particle_time"] = float(tr["alternative_path_time"][-1])
                row["alternative_inlet_cells"] = float(np.linalg.norm(other[0]-pt[0]))
                row["alternative_lag_percent"] = 100. * (row["alternative_particle_time"]/row["particle_time"] - 1.)
                if row["alternative_lag_percent"] < -1e-7:
                    raise ValueError("A faster alternate launch invalidates the winner")
            if "length" in fm:
                np.testing.assert_allclose(row["finsler_length_cells"], float(fm["length"]), rtol=1e-6)
            same = None
            if "path_xyz_same_start" in fm:
                same = check_path(fm["path_xyz_same_start"])
                np.testing.assert_allclose(same[0], pt[0], rtol=0, atol=1.e-6)
                row["shared_finsler_value"] = float(fm["fm_time_same_start"])
                if "action_time_same_start" in fm:
                    row["shared_finsler_action"] = float(fm["action_time_same_start"])
                row.update({"shared_"+k:v for k,v in path_metrics(pt,same).items()
                            if not k.startswith("particle_")})
            items.append((row, pt, ff, same))
    return items, parameters


def summarize(items, out, parameters):
    rows = [i[0] for i in items]
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("The paired analysis requires all ten default seeds")
    fields = dict.fromkeys(k for r in rows for k in r)
    with (out/"path_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for key in list(fields)[1:]:
        vals = np.asarray([r[key] for r in rows if key in r])
        stats[key] = dict(n=len(vals), median=float(np.median(vals)), mean=float(vals.mean()),
                          minimum=float(vals.min()), maximum=float(vals.max()))
    data = dict(
        seeds=list(SEEDS), spacing_xyz=[1,1,1], cells_xyz=[100,80,80],
        parameters=asdict(parameters),
        sample_step_max=STEP, polyline_hausdorff_error_bound=STEP/2,
        units="Distances in cells; times and actions in model time units.",
        scope=("Physical 3D positions, not projected distances. Free inlet = earliest "
               "sampled Pollock trajectory versus a finite-anisotropy Randers trace "
               "from the best grid node. Shared start = trace from that particle's inlet. "
               "The grid value, integrated trace cost, and particle time are distinct."),
        definitions=("Symmetric Hausdorff is the larger of the two directed maximum "
                     "nearest-curve distances. Mean nearest averages two arclength "
                     "means. Equal-arc RMS pairs equal fractions of total arclength. "
                     "Arclength resampling is applied to recorded polylines; x is not "
                     "assumed monotone. The error bound covers resampling only."),
        statistics=stats)
    if all("n_launched" in row for row in rows):
        data["total_particles_launched"] = sum(row["n_launched"] for row in rows)
    if all("n_arrived" in row for row in rows):
        data["total_particles_arrived"] = sum(row["n_arrived"] for row in rows)
    (out/"path_summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    return stats


def label(fig, x, y, text, size=12, color=INK, **kwargs):
    return fig.text(x, y, text, fontsize=size, color=color, **kwargs)


def header(fig, index, title, subtitle, *, title_size=24):
    label(fig,.05,.957,f"3D AQUIFER CONNECTIVITY     /     {index:02d}",11,GREEN,weight="bold")
    label(fig,.05,.90,title,title_size,weight="bold")
    label(fig,.05,.865,subtitle,12,MUTED)
    fig.add_artist(Line2D([.05,.95],[.842,.842],color=RULE,lw=.9))


def line_key(fig, x,y, color, style, marker, text, size=12):
    fig.add_artist(Line2D([x,x+.047],[y,y],color=color,ls=style,lw=2.6))
    fig.add_artist(Line2D([x],[y],marker=marker,mfc=color,mec=PAPER,ms=8,ls=""))
    label(fig,x+.06,y,text,size,va="center",weight="bold",color=color)


def atlas(items, parameters):
    """Ten pairs of orthographic projections with equal coordinate scales."""
    fig = plt.figure(figsize=(13.5,16.5))
    label(fig,.046,.968,"3D AQUIFER CONNECTIVITY     /     01",11,GREEN,weight="bold")
    if not parameters.baseline:
        label(fig,.954,.968,f"SD(ln K) = {parameters.logk_std:g}",12,MUTED,weight="bold",ha="right")
    label(fig,.046,.933,"Fastest paths in ten conductivity fields",26,weight="bold")
    label(fig,.046,.906,"The two methods choose their own starts on x = 0. Both can finish anywhere on x = 100.",14,MUTED)
    line_key(fig,.049,.878, BLUE, "-", "o", "Fastest sampled particle")
    line_key(fig,.37,.878, ORANGE, FMM_DASH, "D", parameters.fmm_label())
    label(fig,.670,.878,"H = 3D Hausdorff distance (cells)",12,INK,va="center",weight="bold")
    w = .192
    h = w*13.5/16.5*.8
    for idx,(r,p,f,_) in enumerate(items):
        col,row = idx%2,idx//2
        x0 = .067+.481*col
        y0 = .706-.1545*row
        label(fig,x0,y0+h+.009,f"Seed {r['seed']}",13,INK,weight="bold")
        label(fig,x0+2*w+.039,y0+h+.009,f"H = {r['hausdorff_cells']:.1f}",12,MUTED,ha="right",weight="bold")
        for j in (1,2):
            ax = fig.add_axes([x0+(w+.039)*(j-1),y0,w,h])
            ax.set(xlim=(0,100),ylim=(0,80),xticks=[0,50,100],yticks=[0,40,80])
            ax.set_aspect("equal")
            ax.set_axisbelow(True)
            ax.grid(color=GRID,lw=.75)
            ax.set_yticklabels(["0", "", "80"])
            ax.text(-.07, .5, "yz"[j-1], transform=ax.transAxes, fontsize=13,
                    weight="bold", ha="center", va="center")
            ax.tick_params(axis="both",labelsize=9,length=2,pad=2,labelbottom=row==4)
            if row==4:
                ax.set_xlabel("x",fontsize=12,labelpad=1,weight="bold")
            for path,color,style,marker in [(p,BLUE,"-","o"),(f,ORANGE,FMM_DASH,"D")]:
                ax.plot(path[:,0],path[:,j],lw=2.25,ls=style,color=color,zorder=4,
                        solid_capstyle="round",dash_capstyle="butt",clip_on=False)
                ax.plot(path[[0,-1],0],path[[0,-1],j],ls="",marker=marker,color=color,
                        ms=5.3,mec=PAPER,mew=.55,zorder=5,clip_on=False)
    label(fig,.046,.041,"Each pair shows the same 3D paths in plan (x, y) and elevation (x, z). All axes are in grid cells.",12,INK)
    note = ("Finsler paths can steer across streamlines. A crossing in one projection does not imply contact in 3D."
            if parameters.baseline else parameters.direction_note())
    label(fig,.046,.020,note,12,MUTED)
    return fig


def paired(fig, rect, v1, v2, colors, markers, limits, precision, labels, *, highlight=False):
    ax = fig.add_axes(rect)
    ax.set_xlim(*limits)
    ax.set_ylim(-.5,len(v1)-.5)
    ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="x",lw=.65,color=GRID)
    for i,(a,b) in enumerate(zip(v1,v2)):
        y = len(v1)-1-i
        if i%2==0:
            ax.axhspan(y-.5,y+.5,color=SOFT,zorder=-2)
        ax.plot([a,b],[y,y],lw=2,color=RULE,zorder=2)
        if highlight and abs(a-b) < .04*(limits[1]-limits[0]):
            sizes = (11.5, 6.8)
        else:
            sizes = (8.8, 8.8)
        for x,c,m,ms in zip((a,b),colors,markers,sizes):
            ax.plot(x,y,marker=m,ms=ms,mfc=c,mec=PAPER,mew=.8,ls="",zorder=3)
        for loc, value, c in zip((1.13, 1.37),(a,b),colors):
            ax.text(loc,y,format(value,precision),color=c,fontsize=10.5,weight="bold",
                    ha="center", va="center",transform=ax.get_yaxis_transform())
    for loc, title, c in zip((1.13, 1.37),labels,colors):
        ax.text(loc,1.019,title,transform=ax.transAxes,weight="bold",fontsize=10.5,color=c,ha="center")
    ax.tick_params(axis="both",length=0,pad=5)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.set_yticks([])
    return ax


def ensemble(items, parameters):
    rows = [i[0] for i in items]
    def data(key):
        return np.array([r[key] for r in rows])
    shared = all(i[-1] is not None for i in items)
    d1 = data("hausdorff_cells")
    d2 = data("shared_hausdorff_cells" if shared else "mean_nearest_cells")
    pt, fm, trace = [data(k) for k in ("particle_time", "finsler_value", "finsler_action")]
    fig = plt.figure(figsize=(12,10))
    header(fig,2,"How far apart are the paths?",
           "Ten realizations  ·  100 × 80 × 80 unit cells (x, y, z)  "
           f"·  SD(ln K) = {parameters.logk_std:g}  "
           f"·  Correlation length = {parameters.correlation_length_cells:g} cells")
    label(fig,.085,.792,"3D path separation (cells)",15,weight="bold")
    label(fig,.548,.792,"Time and cost (model units)",15,weight="bold")
    line_key(fig,.085,.751,INK,"-","o","Free inlet" if shared else "Hausdorff",10.6)
    line_key(fig,.267,.751,PURPLE,"-","s","Same start" if shared else "Mean nearest",10.6)
    line_key(fig,.548,.751,BLUE,"-","o","Particle",10.6)
    line_key(fig,.721,.751,ORANGE,FMM_DASH,"D",
             "Finsler grid" if parameters.baseline else "Randers grid label",10.6)
    if not parameters.baseline:
        fig.add_artist(Line2D([.548],[.722],marker="D",mfc=PAPER,mec=ORANGE,ms=7.5,ls=""))
        label(fig,.566,.722,"Integrated Randers trace cost",10.4,ORANGE,weight="bold",va="center")
    upper = np.ceil(1.07*max(d1.max(),d2.max())/10)*10
    left = paired(fig,[.085,.30,.278,.399],d1,d2,(INK,PURPLE),("o","s"),
                  (-1,upper),".1f",("Free","Same") if shared else ("H","Mean"),
                  highlight=not parameters.baseline)
    left.set_yticks(np.arange(10),[str(r["seed"]) for r in rows[::-1]],weight="bold")
    left.text(-.045,1.019,"Seed",transform=left.transAxes,ha="right",fontsize=10.5,color=MUTED,weight="bold")
    show_trace = not parameters.baseline
    lower=np.floor(min(pt.min(),fm.min(),trace.min() if show_trace else np.inf)/100)*100-50
    upper=np.ceil(max(pt.max(),fm.max(),trace.max() if show_trace else -np.inf)/100)*100+50
    right = paired(fig,[.548,.30,.278,.399],pt,fm,(BLUE,ORANGE),("o","D"),(lower,upper),",.0f",("Particle","Grid"))
    if show_trace:
        right.plot(trace,np.arange(len(rows)-1,-1,-1),marker="D",ms=7.,mfc=PAPER,mec=ORANGE,mew=1.25,
                   ls="",zorder=4)
    label(fig,.05,.225,"Median separation",13,weight="bold")
    label(fig,.05,.176,f"{np.median(d1):.1f} cells",24,INK,weight="bold")
    label(fig,.249,.178,f"vs. {np.median(d2):.1f} "+("at the same start" if shared else "mean nearest"),11,PURPLE,weight="bold")
    label(fig,.548,.225, "Median particle time and grid value" if parameters.baseline
          else "Median particle time, label, and trace cost",13,weight="bold")
    label(fig,.548,.176,f"{np.median(pt):,.0f}",24,BLUE,weight="bold")
    label(fig,.710,.176,f"{np.median(fm):,.0f}",24,ORANGE,weight="bold")
    if show_trace:
        label(fig,.865,.176,f"{np.median(trace):,.0f}",24,ORANGE,weight="normal")
    label(fig,.05,.130 if show_trace else .117,
          "Hausdorff distance measures the greatest gap from either path to the nearest point on the other.",11.5)
    foot = ("“Same start” forces the Finsler trace to begin at the fastest sampled particle’s inlet location."
            if shared else "“Mean nearest” averages the two arclength-weighted mean distances to the other path.")
    label(fig,.05,.103 if show_trace else .084,foot,11.5)
    if show_trace:
        label(fig,.05,.076,parameters.direction_note(),11.5,MUTED)
        label(fig,.05,.049,
              "Particles use face-linear velocity; Randers uses vertex-averaged velocity and allows steering.",
              11.5,MUTED)
        label(fig,.05,.022,
              "The integrated trace cost and grid label describe the Randers model, not passive travel time.",
              11.5,MUTED)
    else:
        label(fig,.05,.051,
              "The free-inlet Finsler value allows steering. Its gap from passive travel time is not a tracking error.",
              11.5,MUTED)
    return fig


def view3d(ax, p, f):
    """Orthographic projection with one scale, common orientation across panels."""
    az, el = np.radians((23.,21.))
    proj = np.array([[np.cos(az),-np.sin(az)*np.sin(el)],
                     [np.sin(az), np.cos(az)*np.sin(el)],
                     [0.,np.cos(el)]])
    def line(points, **kw):
        ax.plot(*(np.asarray(points)@proj).T,**kw)
    def text(point,s,delta=(0.,0.),ha="center",**kw):
        x,y = np.asarray(point)@proj + delta
        ax.text(x,y,s,ha=ha,va="center",**kw)
    def face(points,c):
        ax.fill(*(np.asarray(points)@proj).T, color=c, zorder=-2)
    face([(0,0,0),(100,0,0),(100,80,0),(0,80,0)],"#EFF4F7")
    face([(0,0,0),(0,80,0),(0,80,80),(0,0,80)],"#F4F7F9")
    face([(0,80,0),(100,80,0),(100,80,80),(0,80,80)],"#F9FBFC")
    for x in (0,50,100):
        for z in (0,80):
            if x!=50 or not z:
                line([(x,0,z),(x,80,z)],lw=.82,color=RULE if x!=50 else GRID)
        if x!=50:
            for y in (0,80):
                line([(x,y,0),(x,y,80)],lw=.82,color=RULE)
    for y in (0,40,80):
        for z in (0,80):
            if y!=40 or not z:
                line([(0,y,z),(100,y,z)],lw=.82,color=RULE if y!=40 else GRID)
    for path,c,ls,m in [(p,BLUE,"-","o"),(f,ORANGE,FMM_DASH,"D")]:
        for q in path[[0,-1]]:
            line([q,[q[0],q[1],0]],lw=.9,ls=(0,(2,2.5)),color=c,alpha=.56)
        line(path,lw=2.75,color=c,ls=ls,zorder=5)
        line(path[[0,-1]],ls="",marker=m,ms=7.2,mew=.65,mec=PAPER,color=c,zorder=6)
    style = dict(fontsize=10.0,color=MUTED)
    for xy,s,d in [((0,0,0),"0",(-3,-3)),((0,0,80),"80",(-5,0)),
                   ((100,0,0),"100",(1,-4)),((100,80,0),"80",(4,0))]:
        text(xy,s,d,**style)
    for xy,s,d in [((50,0,0),"x",(0,-5)),((100,40,0),"y",(4,-3)),((0,0,40),"z",(-5,0))]:
        text(xy,s,d,weight="bold",fontsize=12,color=INK)
    ax.set(xlim=(-10,132),ylim=(-21,106))
    ax.set_aspect("equal")
    ax.axis("off")


def examples(items, parameters):
    """Two prespecified ranks, no manual case selection."""
    ordered = sorted(items,key=lambda item:(item[0]["hausdorff_cells"],item[0]["seed"]))
    shared = all(i[-1] is not None for i in items)
    if not shared:
        return None
    fig = plt.figure(figsize=(11.4,13.9))
    label(fig,.052,.962,"3D AQUIFER CONNECTIVITY     /     03",11,GREEN,weight="bold")
    label(fig,.052,.919,"What if both paths start together?",24,weight="bold")
    label(fig,.052,.885,"Two fields selected by free-inlet separation: ranks 5 and 10 out of 10.",13,MUTED)
    line_key(fig,.055,.85,BLUE,"-","o","Fastest sampled particle")
    line_key(fig,.498,.85,ORANGE,FMM_DASH,"D",parameters.fmm_label())
    for j,(r,p,f,s) in enumerate((ordered[4],ordered[-1])):
        y = .806 - j*.367
        label(fig,.052,y, f"Seed {r['seed']}    /    "+("5th-smallest separation" if j==0 else "Largest separation"),
              15,INK,weight="bold")
        fig.add_artist(Line2D([.052,.95],[y-.012,y-.012],color=RULE,lw=1.0))
        for col,(path,name,dist) in enumerate([(f,"Free inlet",r["hausdorff_cells"]),
                                                  (s,"Same start",r["shared_hausdorff_cells"])]):
            x = .05+col*.471
            ax = fig.add_axes([x,y-.343,.425,.288])
            view3d(ax,p,path)
            label(fig,x+.212,y-.046,f"{name}    ·    H = {dist:.1f} cells",12,
                  PURPLE if col else MUTED,ha="center",weight="bold")
    label(fig,.052,.063,"H is the symmetric 3D Hausdorff distance. The particle trajectory is fixed within each row.",11.5,INK)
    label(fig,.052,.037,"Coordinates are in cells. The faint guides drop the endpoints to z = 0. The outlet is x = 100.",11.5,MUTED)
    return fig


def randers_direction_cost(angle_radians, parameters):
    """Local cost per distance relative to exactly downstream."""
    a = .5 * (parameters.randers_back_factor + 1.)
    c = .5 * (parameters.randers_back_factor - 1.)
    along, cross = np.cos(angle_radians), np.sin(angle_radians)
    return np.hypot(a * along, parameters.exact_cross * cross) - c * along


def metric_figure(items, parameters):
    """Draw a meridional section of the physical Randers indicatrix."""
    if parameters.baseline:
        return None
    fig = plt.figure(figsize=(12,7))
    header(fig,4,"What the directional penalties mean",
           "Local geometry at a fixed position, normalized by the pore speed.")
    alpha = np.linspace(0., 2.*np.pi, 1441)
    beta = alpha[:721]
    cost = randers_direction_cost(alpha, parameters)
    cross, back = parameters.exact_cross, parameters.randers_back_factor
    np.testing.assert_allclose(cost[[0,360,720]], [1.,cross,back])
    v = np.column_stack([np.cos(alpha), np.sin(alpha)]) / cost[:,None]
    ax = fig.add_axes([.085,.30,.39,.43])
    ax.set_title("A    Velocity bound at unit local cost",loc="left",pad=10)
    ax.fill(*v.T, color="#F5DFCF",lw=0,alpha=.85)
    ax.plot(*v.T,color=ORANGE,lw=2.2)
    ax.axhline(0,color=RULE,lw=.85,zorder=-1)
    ax.axvline(0,color=RULE,lw=.85,zorder=-1)
    ax.set_aspect("equal")
    ax.set(xlim=(min(-.28,-1./back-.07),1.09),
           ylim=(min(-.40,1.18*v[:,1].min()),max(.40,1.18*v[:,1].max())),
           xlabel="Velocity along pore flow / pore speed",
           ylabel="Transverse velocity / pore speed")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.plot([1.,-1./back,0.,0.],[0.,0.,1./cross,-1./cross],
            ls="",marker="o",ms=5.8,mec=PAPER,mfc=ORANGE,mew=.75)
    ax.annotate("Purely upstream",(-1./back,0.),xytext=(.14,-.28),
                fontsize=10.5,color=MUTED,ha="left",arrowprops=dict(arrowstyle="-",color=MUTED,lw=.75))
    ax.annotate("Purely cross-flow",(0.,1./cross),xytext=(.06,.82),
                textcoords="axes fraction",fontsize=10.5,color=MUTED,ha="left",va="bottom",
                arrowprops=dict(arrowstyle="-",color=MUTED,lw=.75))
    ax = fig.add_axes([.59,.30,.366,.43])
    ax.set_title("B    Relative cost per unit distance",loc="left",pad=10)
    ax.plot(np.degrees(beta),cost[:721], color=ORANGE,lw=2.5,zorder=3)
    ax.plot([0.,90.,180.],[1.,cross,back],color=ORANGE,zorder=4,
            marker="o",ls="",ms=6.5,mec=PAPER,mew=.75,clip_on=False)
    ax.set(xlim=(0.,180.),ylim=(0.,1.18*max(cost)),xticks=[0.,45.,90.,135.,180.],
           xlabel="Angle from the local pore velocity (degrees)",ylabel="Cost / downstream cost")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(color=GRID,lw=.8)
    ax.set_axisbelow(True)
    for x,y,style in [(0.,1.,"left"),(90.,cross,"center"),(180.,back,"right")]:
        ax.annotate(f"{y:g}×",(x,y),xytext=(0,8),textcoords="offset points",
                    ha=style,va="bottom",fontsize=10.5,weight="bold",color=ORANGE)
    label(fig,.05,.148,parameters.direction_note(),11.7,INK)
    label(fig,.05,.111,"The shifted ellipse is a section of the 3D velocity ball. A finite penalty still permits all directions.",11.7,MUTED)
    label(fig,.05,.074,"Passive particles only follow the local flow; Randers paths may deviate from it at a modeled cost.",11.7,MUTED)
    return fig


def draw(items, out, parameters, *, pdf_name="Fastest_paths_10_fields.pdf"):
    out.mkdir(parents=True, exist_ok=True)
    stats = summarize(items, out, parameters)
    rc={"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
        "axes.labelcolor":INK,"axes.edgecolor":RULE,"axes.linewidth":.8,
        "axes.titlesize":13,"axes.titleweight":"bold",
        "xtick.color":MUTED,"ytick.color":MUTED,"xtick.labelsize":10.5,
        "ytick.labelsize":10.5,"figure.facecolor":PAPER,"pdf.fonttype":42,
        "axes.unicode_minus":True}
    with plt.rc_context(rc), PdfPages(out/pdf_name,
             metadata={"Title":"Particle tracking and Finsler fast marching in ten 3D conductivity fields",
                       "Subject":"Path geometry, inlet sensitivity, and cost comparison"}) as pdf:
        for name,composition in (("01_paths_all_fields",atlas), ("02_separation_and_time",ensemble),
                                 ("03_matched_launch",examples), ("04_directional_penalty",metric_figure)):
            fig=composition(items, parameters)
            if fig is None:
                continue
            fig.savefig(out/f"{name}.png",dpi=175)
            pdf.savefig(fig)
            plt.close(fig)
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--pdf-name", default="Fastest_paths_10_fields.pdf",
                        help="Name of the atlas PDF inside the output directory")
    args=parser.parse_args()
    if Path(args.pdf_name).name != args.pdf_name or not args.pdf_name.endswith(".pdf"):
        parser.error("Expect a file name ending in .pdf")
    items, parameters = read_data(args.input_dir)
    stats=draw(items, args.output_dir, parameters, pdf_name=args.pdf_name)
    for name in ("inlet_cells","outlet_cells","hausdorff_cells","mean_nearest_cells",
                 "shared_hausdorff_cells","particle_time","finsler_value","finsler_action"):
        if name in stats:
            print(name, stats[name])


if __name__=="__main__":
    main()
