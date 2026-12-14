#!/usr/bin/env python3
"""Plot the frozen heterogeneous Randers validation CSVs (Matplotlib)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
SERIES = {
    "graded_randers_3x4": dict(label="3× upstream / 4× sideways",
                              color="#155988", marker="o", linestyle="-"),
    "graded_randers_10x10": dict(label="10× upstream / 10× sideways",
                                color="#A85403", marker="s", linestyle="--"),
}
LEVELS = [8, 16, 32, 64, 128]


def read():
    out = {case: [] for case in SERIES}
    for name in ("results.csv", "fine/results.csv"):
        with (HERE/name).open(newline="") as file:
            for row in csv.DictReader(file):
                out[row["case"]].append((int(row["n"]),*(100*float(row[k]) for k in (
                    "normalized_linf", "relative_l2", "normalized_transverse_bound"))))
    for series in out.values():
        series.sort()
    assert [len(x) for x in out.values()] == [4,5]
    return out


def draw():
    data = read()
    ink, muted, axis = "#142F43", "#516A79", "#9DB0B9"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": ink, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": axis, "axes.axisbelow": True, "axes.linewidth": .8,
        "xtick.color": muted, "ytick.color": muted, "text.color": ink, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12,6.9),facecolor="white")
    fig.text(.059,.935,"Testing 3D fast marching in heterogeneous Randers media",
             fontsize=20,weight="bold")
    fig.text(.06,.892,"Two asymmetric, anisotropic gauges tested against exact exit times on a unit cube.",
             fontsize=11,color=muted)
    fig.text(.06,.842,"Speed doubles downstream: s(x) = 1 + x.",
             fontsize=10.5,weight="bold")
    fig.text(.396,.842,"Flow direction and local cost ratios stay fixed. Zero prescribed on the exterior.",
             fontsize=10.5,color=muted)

    axs=[fig.add_axes([x,.403,.226,.346]) for x in (.076,.384,.706)]
    plots=[("A   Maximum error",1),("B   Relative L² error",2),("C   Generic a priori bound",3)]
    for ax,(title,key) in zip(axs,plots):
        for case,style in SERIES.items():
            rows=data[case]
            ax.plot([LEVELS.index(row[0]) for row in rows],[row[key] for row in rows],
                    **style,linewidth=2.0,markersize=6,markeredgecolor="white",markeredgewidth=.55)
        ax.set_title(title,loc="left",fontsize=13,pad=12,weight="bold",color=ink)
        ax.set_xticks(range(len(LEVELS)),[f"1/{n}" for n in LEVELS])
        ax.set_xlim(-.2,4.59)
        ax.set_xlabel("Mesh spacing h",labelpad=7)
        ax.grid(axis="y",linewidth=.65,color="#D5E1E7")
        ax.tick_params(axis="both",length=3)
        if key != 3:
            ax.set_ylim(0,7)
            ax.set_yticks([0,2,4,6])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p: f"{y:.0f}%"))
        else:
            ax.set_yscale("log")
            ax.set_ylim(1350,115000)
            ax.set_yticks([2000,5000,10000,50000,100000],
                          ["2,000%","5,000%","10,000%","50,000%","100,000%"])
            ax.minorticks_off()

    left,mid,right=axs
    left.annotate("2.94% → 3.52%",xy=(2,3.5209),xytext=(.53,5.25),
                  fontsize=9.5,color=SERIES["graded_randers_3x4"]["color"],
                  arrowprops={"arrowstyle":"-", "color":"#6D8EA2","lw":.9,
                              "shrinkA":2,"shrinkB":5})
    for ax,key,txt in [(left,1,"0.997%"),(mid,2,"0.438%")]:
        y=data["graded_randers_10x10"][-1][key]
        ax.annotate(txt,xy=(4,y),xytext=(0,13),textcoords="offset points",
                    ha="center",fontsize=9.5,weight="bold",color=SERIES["graded_randers_10x10"]["color"])

    fig.legend(left.lines,[v["label"] for v in SERIES.values()],
               bbox_to_anchor=(.053,.324),loc="upper left",frameon=False,
               ncols=2,fontsize=10.5,handlelength=2.6,columnspacing=2.3)
    fig.text(.06,.252,"At h = 1/128, the 10× case is below 1% maximum error.",
             fontsize=12,weight="bold")
    fig.text(.06,.214,"The 3× / 4× maximum error is not monotone under refinement. That case was not run at h = 1/128.",
             fontsize=10.3,color=muted)
    fig.lines.append(mpl.lines.Line2D([.06,.945],[.176,.176],color="#D5E1E7",
                                    linewidth=.8,transform=fig.transFigure))
    fig.text(.06,.139,"A and C are normalized by the peak exact interior time; B is normalized by the L² norm of exact interior times.",
             fontsize=9.5,color=muted)
    fig.text(.06,.104,"C shows the generic transverse error estimate for the tested stencils, not a useful error guarantee on these grids.",
             fontsize=9.5,color=muted)
    fig.text(.06,.073,"These are exit-time comparisons, not path errors or machine-certified floating-point enclosures.",
             fontsize=9.5,color=muted)
    for ext in ("pdf","png"):
        fig.savefig(HERE/f"hetero_accuracy.{ext}",dpi=190,facecolor="white",
                    metadata={"Title":"Heterogeneous Randers: 3D fast-marching validation"})
    plt.close(fig)


if __name__ == "__main__":
    draw()
