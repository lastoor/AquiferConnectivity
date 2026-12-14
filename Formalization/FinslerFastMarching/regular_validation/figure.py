"""Draw the regular 3D validation overview from the archived CSVs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
with (root/'results/barrier.csv').open() as f:
    results = list(csv.DictReader(f))
with (root/'results/quality.csv').open() as f:
    quality = list(csv.DictReader(f))
with (root/'results/orientations.csv').open() as f:
    dirs = list(csv.DictReader(f))
values = {(r['case'],int(r['n'])):r for r in results}
for row in quality:
    values[row['case'],int(row['n'])]['transverse'] = row['normalized_transverse']
names = dict(euclidean='Euclidean',ellipsoid_axis4='Ellipsoid, axis-aligned',
             ellipsoid_tilt4='Ellipsoid, tilted',drift_tilt3='Tilted drift, κ = 3',
             drift_tilt10='Tilted drift, κ = 10',randers_10x='10× back and side',
             graded_iso='Graded speed, isotropic',graded_tilt4='Graded speed, tilted')
ink, muted, blue, orange, teal = '#102D44','#476275','#1A568E','#C45E0A','#087968'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#95A9B2','axes.labelcolor':ink,
                     'xtick.color':muted,'ytick.color':muted,'text.color':ink,'pdf.fonttype':42})
fig = plt.figure(figsize=(12,8.8),facecolor='white')
def txt(x,y,s,size,**kw): fig.text(x,y,s,fontsize=size,**kw)
txt(.055,.936,'Regular 3D fast marching: error against exact exit times',19,weight='bold')
txt(.055,.899,'Unit cube  •  zero on every face  •  n intervals per axis  •  error = max |U − u| / max u on interior nodes',11,color=muted)
ax = fig.add_axes([.088,.548,.38,.252])
ax.set_title('A   Grid refinement for tilted drift, κ = 10',loc='left',fontsize=12,weight='bold',pad=13,color=ink)
N = [8,16,32,64,128]
for key,label,co,marker,dash in [('normalized_apriori','Original',muted,'s','--'),
                               ('transverse','Transverse',teal,'^','-.'),
                               ('normalized_barrier','Soft-min',orange,'D','-'),
                               ('normalized_linf','Measured',blue,'o','-')]:
    vals = [100*float(values[('drift_tilt10',n)][key]) for n in N]
    ax.loglog(N, vals, label=label,color=co,marker=marker,lw=1.9,ls=dash,ms=5)
    ax.annotate(f'{vals[-1]:.1f}%',(128,vals[-1]),xytext=(8,0),textcoords='offset points',va='center',color=co,fontsize=9)
ax.set_xlim(7,240); ax.set_ylim(.68,3900)
ax.grid(axis='y',color='#D9E3E9',lw=.65); ax.set_axisbelow(True)
ax.set_xticks(N,labels=N); ax.minorticks_off()
ax.set_yticks([1,10,100,1000],labels=['1%','10%','100%','1,000%'])
ax.set_xlabel('Intervals per axis, n')
ax.legend(fontsize=8,ncol=4,loc='lower left',bbox_to_anchor=(-.1,-.41),frameon=False,columnspacing=.85,handlelength=1.5)
ax = fig.add_axes([.56,.548,.38,.252])
ax.set_title('B   Orientation sensitivity at n = 32, κ = 10',loc='left',fontsize=12,weight='bold',pad=13,color=ink)
ang = np.sort([100*float(row['normalized_linf']) for row in dirs[3:]])
ax.vlines(np.arange(1,19),0,ang,color='#B3CFCE',lw=1.7)
ax.scatter(np.arange(1,19),ang,c=teal,s=31)
ax.axhline(np.median(ang),color=ink,ls=':',lw=1.1)
ax.text(1,2.47,'Median 2.32%',fontsize=9)
ax.set_xlim(.35,18.8);ax.set_ylim(0,4.63)
ax.set_xticks([1,6,12,18]);ax.set_yticks([0,1,2,3,4],labels=['0%','1%','2%','3%','4%'])
ax.set_xlabel('18 hemisphere directions, ranked by error')
ax.grid(axis='y',color='#D9E3E9',lw=.65);ax.set_axisbelow(True)
txt(.56,.464,'Same principal costs, same mesh, same 432 triangles per node.',9,color=muted)
txt(.055,.399,'C   Measured errors by case and resolution',12,weight='bold')
txt(.704,.399,'Bounds at n = 64',12,weight='bold')
cols=[.066,.309,.387,.465,.543,.621,.738,.837,.931]
for x,s in zip(cols,['Metric','8','16','32','64','128','Original','Transverse','Soft-min']):
    txt(x,.363,s,9,weight='bold',ha='left' if x<.1 else 'right',color=muted)
for i,(name,title) in enumerate(names.items()):
    y=.331-i*.0315
    if i%2==0: fig.add_artist(mpl.patches.Rectangle((.055,y-.006),.89,.03,color='#F0F5F7',zorder=-5,transform=fig.transFigure))
    def fmt(x):
        q=100*float(x)
        return f'{q:,.0f}%' if q>=100 else f'{q:.2f}%'
    cells = [title]+[fmt(values[(name,n)]['normalized_linf']) if (name,n) in values else '—' for n in N]
    cells.extend(fmt(values[(name,64)][key]) for key in ('normalized_apriori','transverse','normalized_barrier'))
    for j,(x,s) in enumerate(zip(cols,cells)):
        txt(x,y,s,9.5,ha='left' if j==0 else 'right',color=[ink,blue,blue,blue,blue,blue,muted,teal,orange][j])
txt(.055,.056,'These are value errors, not path errors. The soft-min bound uses extra structure; it does not apply to arbitrary gauges.',9,color=muted)
txt(.055,.031,'The 10× case has κ ≈ 11.36, not 10. Dashes mark resolutions not run. Bounds are evaluated for the corresponding numerical fan.',9,color=muted)
for ext in ('png','pdf'):
    fig.savefig(root/f'regular_accuracy.{ext}',dpi=175,bbox_inches=None)
