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
arms=['one','roll','supervised','dense9','dense10','oneBlind','rollBlind']
results={a:read(a) for a in arms}
base=np.genfromtxt('reference.csv',delimiter=',',names=True,dtype=int)
assert np.array_equal(base['seed'],np.arange(20))
for a in arms[:2]:assert np.array_equal(base[a],results[a]['test'])
for h in ['9','15','20']:
    assert all(np.array_equal(results[a]['positive'+h],results['one']['positive'+h]) for a in arms)
data={a:base[a] for a in base.dtype.names[1:]}
for a in arms[2:]:data[a]=results[a]['test']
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
for suffix in ['','_fixed9','_fixed15','_fixed20']:
    for a,b in [('dense9','supervised'),('roll','dense9'),('roll','dense10'),('rollBlind','oneBlind'),('rollBlind','roll')]:
        pairs.append((a+suffix,b+suffix))
for h in ['9','15','20']:pairs.append(('rollBlind_refit'+h,'oneBlind_refit'+h))
rows=[]
for a,b in pairs:
    d=data[a]-data[b]
    n=(d!=0).sum()
    p=binomtest((d<0).sum(),n).pvalue if n else 1.
    rows.append([a,b,d.mean()/40,*np.quantile(d[ix].mean(1)/40,[.025,.975]),(d<0).sum(),20-n,p])
write('paired.csv','first second difference_pp low high lower tied sign_p',rows)

fig,axes=plt.subplots(1,3,figsize=(7.2,2.55),layout='constrained')
panels=[('A   Terminal supervision',['supervised','one','roll']),('B   Dense supervision',['dense9','dense10','roll']),('C   Touch removed',['oneBlind','rollBlind'])]
style={'one':('One step','#355475','o'),'roll':('Unrolled','#00826b','s'),'supervised':('Terminal','#a54924','^'),'dense9':('Dense 9','#a54924','^'),'dense10':('Dense 10','#8055aa','D')}
for ax,(title,keys) in zip(axes,panels):
    for a in keys:
        name,c,m=style[a.replace('Blind','')]
        x=[9,15,20]
        y=np.array([data[a+'_fixed'+str(h)] for h in x])/40
        lo,hi=np.quantile(y[:,ix].mean(2),[.025,.975],axis=1)
        avg=y.mean(1)
        ax.errorbar(x,avg,yerr=[avg-lo,hi-avg],color=c,marker=m,ms=3,linewidth=1.2,capsize=2,label=name)
    ax.set_title(title,loc='left',size=8,weight='bold')
    ax.set_xticks(x);ax.set_xlim(7.5,21.5);ax.set_ylim(0,ax.get_ylim()[1]*1.35)
    ax.tick_params(labelsize=7)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22);ax.set_xlabel('Horizon (actions)',size=8)
    ax.legend(fontsize=6.5,frameon=False,loc='upper left',borderaxespad=.1)
axes[0].set_ylabel('Contact error (%)',size=8)
fig.savefig('figures/horizons.pdf',metadata={'CreationDate':None})
