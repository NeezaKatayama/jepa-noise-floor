import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.52),gridspec_kw={'width_ratios':[1,1.08]})
d=np.genfromtxt('counts.csv',names=True,delimiter=',')
arms=['one','direct','observed','roll','observedcut','stop']
for j,key in enumerate(arms):
    x=d[key]/40
    c='#116963' if key in ('roll','stop') else '#304b76'
    a.scatter(x,j+np.linspace(-.16,.16,len(x)),s=6,color=c,alpha=.45,linewidths=0)
    a.scatter(x.mean(),j,marker='D',color=c,s=23,edgecolor='white',linewidth=.5,zorder=3)
a.set_yticks(range(6),['One step','Supervised','Observed','Unrolled','Observed, cut','Unrolled, cut'])
a.invert_yaxis()
a.set_xlim(left=0)
a.set_xlabel('Contact error (%)')
a.set_title('A    World B at step nine',loc='left')
b.axvline(0,color='#555555',lw=.8)
for j,path in enumerate(['../information/lewm.csv','expert.csv']):
    rows=[r for r in csv.DictReader(open(path)) if r['probe']=='ridge' and r['channel']=='iso']
    for k,row in enumerate(rows):
        x,l,h=[100*float(row[v]) for v in ('roll_minus_channel','lo','hi')]
        b.errorbar(x,j*2+k,xerr=[[x-l],[h-x]],fmt='o',ms=4,capsize=3,lw=1.2,color=['#304b76','#116963'][j])
b.set_yticks(range(4),['Custom, 1','Custom, 3','Expert, 1','Expert, 3'])
b.set_ylim(3.6,-.6)
b.set_xlabel('Forecast minus noisy target (pp)')
b.set_title('B    LeWM balanced error',loc='left')
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.4,color='#c7d2d9')
    ax.tick_params(labelsize=8,length=0,pad=4)
    ax.spines[['top','left','right']].set_visible(False)
    ax.xaxis.label.set_size(8)
    ax.title.set_size(9)
    ax.set_title(ax.get_title(loc='left'),loc='left',fontsize=9,weight='bold')
fig.tight_layout(w_pad=1.3,pad=.5)
fig.savefig('figures/comparison.pdf',metadata={'CreationDate':None})
