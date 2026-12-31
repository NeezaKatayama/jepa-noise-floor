import numpy as np
import matplotlib.pyplot as plt
d=np.genfromtxt('counts.csv',names=True,delimiter=',')
fig,axes=plt.subplots(1,2,figsize=(7,2.5),layout='constrained',sharey=True)
idx=np.random.default_rng(8100).integers(20,size=(100000,20))
for a,title,suffix in zip(axes,['A   With touch','B   Without touch'],['','Blind']):
    for key,label,c,marker in [('one','One-step training','#33547c','o'),('roll','Ten-step rollout training','#007565','s')]:
        x=[9,15,20]
        y=np.stack([d[key+suffix+'_fixed'+str(h)]/40 for h in x])
        m=y.mean(1)
        lo,hi=np.quantile(y[:,idx].mean(2),[.025,.975],axis=1)
        a.errorbar(x,m,yerr=[m-lo,hi-m],color=c,capsize=3,marker=marker,lw=1.5,ms=4,label=label)
        a.text(20.48,m[-1],f'{m[-1]:.2f}%',va='center',color=c,size=8,weight='bold')
    a.set_title(title,loc='left',weight='bold',fontsize=9)
    a.set_xticks(x);a.set_xlim(8,23.4);a.set_ylim(0,17)
    a.set_yticks([0,4,8,12,16])
    a.set_xlabel('Forecast horizon (actions)',size=8)
    a.tick_params(labelsize=8)
    a.spines[['right','top']].set_visible(False)
    a.grid(axis='y',alpha=.18)
    a.legend(loc='upper left',fontsize=7,frameon=False)
axes[0].set_ylabel('Contact error (%)',size=8)
fig.savefig('figures/transfer.pdf',metadata={'CreationDate':None})
