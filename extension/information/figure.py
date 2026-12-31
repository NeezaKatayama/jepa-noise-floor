import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=list(csv.DictReader(open('paired.csv')))
le=list(csv.DictReader(open('lewm.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.05),gridspec_kw=dict(width_ratios=[1.25,1]),layout='constrained')
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis='x',color='#e7eaed')
    ax.set_axisbelow(True)
for i,(key,name) in enumerate(zip(['physics','iso','actual','encoded','raw'],['Physics','Noisy target','Rollout','Initial code + actions','Initial obs. + actions'])):
    v=np.array([float(r[key]) for r in data])*100
    color='#a74330' if key=='actual' else '#07635d'
    a.scatter(v,i+np.linspace(-.16,.16,len(v)),s=6,color=color,alpha=.35)
    a.scatter(v.mean(),i,s=32,color=color,marker='D')
a.set_yticks(range(5),['Physics','Noisy target','Rollout','Initial code + actions','Initial obs. + actions'])
a.invert_yaxis();a.set_xlabel('Contact error (%)',fontsize=9)
a.set_title('A   World B, nine steps',fontsize=10,loc='left',weight='bold')
b.axvline(0,c='#5c6772',lw=.9)
for i,r in enumerate(x for x in le if x['channel']=='iso'):
    x,lo,hi=[float(r[k])*100 for k in ['roll_minus_channel','lo','hi']]
    b.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,color='#07635d' if i%2==0 else '#a74330')
b.set_yticks(range(4),['1 step, ridge','1 step, MLP','3 steps, ridge','3 steps, MLP'])
b.set_ylim(3.55,-.55);b.set_xlabel('Balanced error difference (pp)',fontsize=9)
b.set_title('B   LeWM, rollout minus noisy target',fontsize=9,loc='left',weight='bold')
fig.savefig('../v6/figures/comparison.pdf')
