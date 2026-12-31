from pathlib import Path
import numpy as np
import csv,json,itertools
from scipy.stats import binomtest
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
baseline=[json.loads(s) for i in (0,1) for s in Path(f'd{i}.jsonl').read_text().splitlines()]
def orig(h,i):
    x=[a for a in baseline if (a['reg'],a['lam'],a['d'],a['H'],a['seed'])==('sig',1,16,h,i)]
    assert len(x)==1
    return x[0]
def get(arm,i):
    r=json.load(open(f'{arm}-{i}.json'))
    assert (r['arm'],r['seed'],r['H'],r['d'],r['reg'],r['lam'])==(arm,i,1 if arm=='one' else 10,16,'sig',1)
    return r
fields=['Dstsp','DH','sw','one','dec','alive']
arms=['one','clean','clean_stop','roll_stop','roll']
with open('replication.csv','w') as f:
    w=csv.writer(f);w.writerow(['arm','seed','metric','archived','rerun'])
    for arm,h in [('one',1),('roll',10)]:
        for i in range(5):
            for k in fields:w.writerow([arm,i,k,orig(h,i)[k],get(arm,i)[k]])
for i in range(5):
    assert all(get(a,i)['floor']==get('roll',i)['floor'] for a in arms)
X=np.array([[[get(a,i)[k] for k in fields] for i in range(5)] for a in arms])
assert np.isfinite(X).all()
with open('metrics.csv','w') as f:
    w=csv.writer(f);w.writerow(['arm','seed',*fields])
    for a,rows in zip(arms,X):
        for i,x in enumerate(rows):w.writerow([a,i,*x])
        w.writerow([a,'mean',*rows.mean(0)]);w.writerow([a,'sd',*rows.std(0,ddof=1)])
        print(a,rows.mean(0).round(5),rows.std(0,ddof=1).round(4))
with open('effects.csv','w') as f:
    w=csv.writer(f);w.writerow(['arm','minus','metric','difference','lo95','hi95','negative_pairs','sign_p',*range(5)])
    idx=np.array(list(itertools.product(range(5),repeat=5)))
    for i,j in [(4,3),(3,2),(2,1),(1,0),(4,0),(3,0)]:
        for m,field in enumerate(fields[:2]):
            x=X[i,:,m]-X[j,:,m]
            l,h=np.quantile(x[idx].mean(1),[.025,.975],method='inverted_cdf')
            n=int(sum(x<0));nz=int(sum(x!=0))
            p=binomtest(n,nz).pvalue if nz else 1.
            w.writerow([arms[i],arms[j],field,x.mean(),l,h,n,p,*x])
            print(arms[i],'-',arms[j],field,np.round([x.mean(),l,h,n,p],5))
fig,axs=plt.subplots(1,2,figsize=(7,2.6),layout='constrained',sharey=True)
for m,ax in enumerate(axs):
    for a,x in enumerate(X[:,:,m]):
        ax.plot([min(x),max(x)],[a,a],c='#9bafb9',lw=1.3)
        ax.scatter(x,a+np.linspace(-.13,.13,5),color='#177288',s=11,alpha=.85)
        ax.scatter(x.mean(),a,marker='D',color='#c24525',s=28,zorder=3)
    ax.set_xscale('log')
    ax.set_title(['(a)   State distribution divergence','(b)   Spectral distance'][m],loc='left',weight='bold',fontsize=9)
    ax.set_xlabel([r'$D_{\mathrm{stsp}}$ (log scale)',r'$D_H$ (log scale)'][m])
    ax.set_yticks(range(5),['One step','Observed','Observed, cut','Predicted, cut','Predicted, full'])
    ax.set_ylim(4.5,-.5);ax.grid(axis='x',alpha=.22);ax.set_axisbelow(True)
    ticks=[[.03,.1,.3,1,3,6],[.02,.05,.1,.2,.5,1]][m]
    ax.set_xticks(ticks,labels=[str(x) for x in ticks])
    ax.tick_params(labelsize=8)
fig.savefig('mechanism.pdf');fig.savefig('mechanism.png',dpi=200)
