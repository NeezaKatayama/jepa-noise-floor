"""Paired summaries. Raw errors are counts per 4,000, summaries are percentages."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import matplotlib.pyplot as plt

def write(path,columns,rows):
    with open(path,'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(columns.split());w.writerows(rows)

def read(arm):
    rows=[json.loads(Path(f'results/{arm}-{s}.json').read_text()) for s in range(20)]
    assert all(r['arm']==arm and r['seed']==s for s,r in enumerate(rows))
    return {k:np.array([r[k] for r in rows]) for k in rows[0] if k not in ['seed','arm']}
arms=['one','roll','supervised']
results={a:read(a) for a in arms}
base=np.genfromtxt('reference.csv',delimiter=',',names=True,dtype=int)
assert np.array_equal(base['seed'],np.arange(20))
for a in arms[:2]:assert np.array_equal(base[a],results[a]['test'])
for h in ['9','15','20']:
    assert all(np.array_equal(results[a]['positive'+h],results['one']['positive'+h]) for a in arms)
data={a:base[a] for a in base.dtype.names[1:]}
data['supervised']=results['supervised']['test']
for a,r in results.items():
    for k,v in r.items():
        if k not in ('rms','test'):data[a+'_'+k]=v
    if 'rms' in r:print(a,'calibration RMS',r['rms'].mean())
assert all(((v>=0)&(v<=4000)).all() for v in data.values())
for row in csv.DictReader(open('reference.csv')):
    for name in ['direct','observed','observedcut','stop']:
        r=json.loads(Path('results',name+'-'+row['seed']+'.json').read_text())
        assert r['n']==4000 and r['errors']==int(row[name])
write('counts.csv','seed '+' '.join(data),zip(range(20),*data.values()))
write('summary.csv','condition total mean_pct sd_pp',[(a,x.sum(),x.mean()/40,x.std(ddof=1)/40) for a,x in data.items()])
ix=np.random.default_rng(8100).integers(0,20,(100000,20))
pairs=[('roll','one'),('roll','observed'),('supervised','roll'),('stop','observedcut'),('roll','stop')]
for mode in ['fixed','refit']:
    pairs.extend(('roll_'+mode+h,'one_'+mode+h) for h in ['9','15','20'])
pairs.extend((a,a+'_iso') for a in arms[:2])
rows=[]
for a,b in pairs:
    d=data[a]-data[b]
    n=(d!=0).sum()
    p=binomtest((d<0).sum(),n).pvalue if n else 1.
    rows.append([a,b,d.mean()/40,*np.quantile(d[ix].mean(1)/40,[.025,.975]),(d<0).sum(),20-n,p])
write('paired.csv','first second difference_pp low high lower tied sign_p',rows)

fig,axes=plt.subplots(1,2,figsize=(7.0,2.45),layout='constrained')
for ax,mode,title in zip(axes,['fixed','refit'],['A    Fixed step-nine readout','B    Readout refitted at each horizon']):
    for a,name,c,m in zip(arms,['One-step JEPA','Unrolled JEPA','Supervised'],['#31557a','#00826b','#a54924'],['o','s','^']):
        if a=='supervised':continue
        x=[9,15,20]
        y=np.array([data[a+'_'+mode+str(h)] for h in x])/40
        lo,hi=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
        avg=y.mean(1)
        ax.errorbar(x,avg,yerr=[avg-lo,hi-avg],color=c,marker=m,ms=4,linewidth=1.4,capsize=3,label=name)
    ax.set_title(title,loc='left',size=9,weight='bold')
    ax.set_xticks(x);ax.set_xlim(7.5,21.5);ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22);ax.set_xlabel('Forecast horizon (actions)',size=8)
    ax.legend(fontsize=7,frameon=False,loc='best')
axes[0].set_ylabel('Contact error (%)',size=8)
top=max(ax.get_ylim()[1] for ax in axes)
for ax in axes:ax.set_ylim(0,top*1.12)
fig.savefig('figures/horizons.pdf',metadata={'CreationDate':None})
