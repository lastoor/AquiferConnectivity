"""Generate the two figures from the saved CSVs. No solver calls."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

from reference import integrals

ROOT = Path(__file__).parent
BLUE, ORANGE, TEAL, INK, GREY = '#174F89', '#AE490E', '#00786D', '#172E42', '#516579'
matplotlib.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.titlesize': 12.5,
    'axes.titleweight': 700, 'axes.labelcolor': INK, 'text.color': INK,
    'axes.edgecolor': '#94A5B1', 'xtick.color': GREY, 'ytick.color': GREY,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 9.6,
    'legend.handlelength': 2.4, 'lines.linewidth': 2., 'lines.markersize': 5.5,
    'axes.labelpad': 5, 'mathtext.fontset': 'dejavusans',
})


def rows(name):
    with (ROOT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def col(data, key):
    return np.array([float(v[key]) for v in data])


def layout(title, sub):
    fig, axes = plt.subplots(2,2,figsize=(12.6,8.2))
    fig.subplots_adjust(top=.827,bottom=.13,left=.083,right=.968,hspace=.54,wspace=.26)
    fig.text(.046,.94,title,fontsize=20,weight='bold')
    fig.text(.047,.898,sub,fontsize=11.4,color=GREY)
    for ax in axes.flat:
        ax.grid(True, axis='y', color='#D8E2E8', linewidth=.75)
        ax.tick_params(which='both',length=3)
    return fig, axes.flat


def heading(ax, text):
    ax.set_title(text, loc='left',pad=10)


def powers(ax, array):
    ax.set_xscale('log',base=2)
    ax.set_xticks(array)
    ax.xaxis.set_major_formatter(mt.StrMethodFormatter('{x:g}'))
    ax.xaxis.set_minor_locator(mt.NullLocator())


def output(fig,name,footer):
    fig.text(.047,.028,footer,color=GREY,fontsize=9.3)
    for fmt in ('pdf','png'):
        fig.savefig(ROOT/f'{name}.{fmt}',dpi=175,facecolor='white')
    plt.close(fig)


def transform():
    data = rows('ball_results/volume')
    fig, axes = layout('A narrowing cone sets a hard reachability limit',
         r'3D longitudinal wind  •  $a(x)=1/(1+x)$,  $w(x)=\sqrt{a(x)^2+c}$  •  strong $c=1$ and critical $c=0$')
    ax = axes[0]
    heading(ax, 'A   Reachable transverse section, strong wind')
    x = np.linspace(0.,1.,400)
    R = np.log1p(x)
    ax.fill_between(x,-R,R,color='#DAEBF8',label='Strict interior')
    ax.plot(x,R,'--',color=BLUE,lw=1.8,label='Grazing boundary')
    ax.plot(x,-R,'--',color=BLUE,lw=1.8)
    ax.plot(x,.7*R,color=TEAL,lw=2.4,label='Admissible route')
    ax.plot([0.],[0.],'o',color=INK)
    ax.scatter([1,1],[R[-1],-R[-1]],edgecolors=BLUE,facecolors='white',zorder=5,s=41,lw=1.5)
    ax.text(.54,-.16,r'$|y|<\log(1+x)$',color=BLUE,fontsize=12)
    ax.text(.73,.695,r'$\log 2$',color=BLUE,fontsize=10.5)
    ax.set(xlim=(-.02,1.04),ylim=(-.81,.82),xlabel='Downstream position  x',
           ylabel='Transverse coordinate  y  (z = 0)')
    ax.legend(loc='lower left',bbox_to_anchor=(.01,-.005),fontsize=9.1)

    ax = axes[1]
    heading(ax, 'B   Time to a prescribed downstream point')
    base, S, _ = integrals('strong',0.)
    x = np.linspace(0.,1.22,500)
    xx = 1-np.geomspace(1e-8,1,500)[::-1]
    ax.axvspan(1.,1.22,color='#F2EDE6')
    ax.axvline(1.,color=GREY,ls=':',lw=1.4)
    ax.plot(xx,base+S*(1-np.sqrt(1-xx**2)),color=BLUE,label='Strong, strict')
    ax.plot(x,.75+.5*S*x**2,color=ORANGE,ls='--',label='Critical')
    ax.scatter([1.],[base+S],edgecolors=BLUE,facecolors='white',zorder=5,s=51,lw=1.8)
    ax.annotate('1.2220 only if grazing is allowed',xy=(1.,base+S),xytext=(.21,1.33),
                arrowprops={'arrowstyle':'->','color':GREY,'lw':1.},fontsize=9.4)
    ax.text(1.11,.59,'No strict\nstrong-wind\narrival',ha='center',color=GREY,fontsize=9.)
    ax.set(xlabel=r'Transverse displacement  $r/\log 2$  at x = 1',ylabel='Minimum travel time',
           xlim=(0.,1.22),ylim=(.48,1.405))
    ax.legend(loc='upper left',bbox_to_anchor=(.015,.78))

    ax = axes[2]
    heading(ax,'C   Closed box: measured error and bound')
    for case, color, marker in [('strong',BLUE,'o'),('critical',ORANGE,'s')]:
        d = [r for r in data if r['boundary']=='box' and r['case']==case]
        n = col(d,'n')
        ax.plot(n,100*col(d,'rel_max'),marker=marker,color=color,label=case.capitalize())
        ax.plot(n,100*col(d,'rel_bound'),ls='--',color=color,lw=1.5)
    powers(ax,n)
    ax.set_yscale('log')
    ax.set_yticks([.25,.5,1,2,5,10,20])
    ax.yaxis.set_major_formatter(mt.StrMethodFormatter('{x:g}%'))
    ax.set(xlabel='Nodes per transverse axis',ylabel='Normalized maximum error',ylim=(.21,35.))
    ax.legend(loc='lower left',ncol=2)
    ax.text(.975,.88,'Dashed: bounds',transform=ax.transAxes,ha='right',fontsize=9.8,color=GREY)

    ax = axes[3]
    heading(ax,'D   Time for the whole volume, closed box')
    for case, color, marker in [('strong',BLUE,'o'),('critical',ORANGE,'s')]:
        d = [r for r in data if r['boundary']=='box' and r['case']==case]
        nodes = col(d,'output')
        runtime = col(d,'median_s')*1.e3
        ax.plot(nodes,runtime,color=color,marker=marker,label=case.capitalize())
        ax.annotate(f'{runtime[-1]:.0f} ms',xy=(nodes[-1],runtime[-1]),xytext=(7,-3),
                    textcoords='offset points',fontsize=9.4,color=color)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set(xlabel='Returned values, including terminal slice',ylabel='Median solve time (ms)',
           xlim=(8.e2,2.1e7),ylim=(.04,1300.))
    ax.set_yticks([.1,1,10,100,1000])
    ax.yaxis.set_major_formatter(mt.StrMethodFormatter('{x:g}'))
    ax.legend(loc='upper left')
    output(fig,'conic_transform',
      'A–B: point targets.   C–D: two off-grid terminal wells; max |error| / max |reference|.   Timings: 3 warmed runs, exact longitudinal integrals supplied.')


def slab():
    fig, axes = layout('Spatial, layer and control errors behave differently',
       '3D downstream sweep  •  synthetic tests against independent continuum values  •  the first two panels isolate one error at a time')
    ax = axes[0]
    heading(ax, 'A   More directions can undo error cancellation')
    control = rows('results/controls')
    q = col(control,'Q')
    ax.plot(q,col(control,'control_abs'),marker='o',color=BLUE,label='Control error at fixed layers')
    ax.plot(q,col(control,'total_abs'),marker='s',color=ORANGE,label='Error against continuum')
    powers(ax,np.r_[q[::2],q[-1]])
    ax.set_yscale('log')
    ax.set(xlabel='Sampled directions Q (8 layers)',ylabel='Absolute error',ylim=(8e-5,.11))
    ax.legend(loc='lower left')

    ax = axes[1]
    heading(ax, 'B   With an affine payoff, midpoint helps')
    layers = rows('results/layers')
    for mode,color,marker in [('left',BLUE,'o'),('midpoint',TEAL,'s')]:
        d = [r for r in layers if r['mode']==mode]
        J = col(d,'J')
        ax.plot(J,col(d,'layer_abs'),marker=marker,color=color,label='Left point' if mode=='left' else 'Midpoint')
    powers(ax,J)
    ax.set_yscale('log')
    ax.set(xlabel='Number of layers J',ylabel='Absolute error',ylim=(2e-7,.18))
    ax.legend(loc='lower left')
    ax.text(.77,.79,r'$J^{-1}$',color=BLUE,transform=ax.transAxes)
    ax.text(.72,.28,r'$J^{-2}$',color=TEAL,transform=ax.transAxes)

    ax = axes[2]
    heading(ax, 'C   Two wells: spatial error dominates')
    space = rows('results/spatial')
    n = col(space,'n')
    ax.plot(n,col(space,'versus_frozen'),marker='o',color=BLUE,label='Spatial interpolation')
    ax.plot(n,col(space,'frozen_vs_exact'),ls='--',color=ORANGE,label='Midpoint quadrature')
    powers(ax,n)
    ax.set_yscale('log')
    ax.set(xlabel='Nodes per transverse axis (16 layers)',ylabel='Maximum absolute error',ylim=(6.e-5,.32))
    ax.legend(loc='center left',bbox_to_anchor=(.01,.32))

    ax = axes[3]
    heading(ax, 'D   Matched meshes, four different winds')
    paired = rows('results/paired')
    cases = ['strong','critical','mixed','transverse']
    x = np.arange(4)
    for method, label, color, offset, hatch in [
             ('sphere','Sampled',GREY,-.235,'//'),
             ('tri_left','Triangle, left',BLUE,0.,''),
             ('tri_mid','Triangle, midpoint',TEAL,.235,'..')]:
        data = [next(r for r in paired if r['case']==case and r['J']=='32' and r['method']==method)
                for case in cases]
        ax.bar(x+offset,100*col(data,'rel_max'),width=.23,label=label,color=color,
               hatch=hatch,edgecolor='white',linewidth=.6)
    ax.set_xticks(x,['Strong','Critical','Mixed','3D varying'])
    ax.yaxis.set_major_formatter(mt.StrMethodFormatter('{x:g}%'))
    ax.set(ylabel='Normalized maximum error',ylim=(0,2.98),xlabel='128 × 128 transverse nodes, 32 layers')
    ax.legend(loc='upper center',ncol=3,fontsize=8.7,handlelength=1.1,columnspacing=1.35)
    output(fig,'conic_slab',
      'A–B: active branch of a clipped payoff.   C: fixed strong wind profile.   D: 134 sampled directions vs continuous-action triangles; max |error| / max |reference|.')


if __name__ == '__main__':
    transform()
    slab()
