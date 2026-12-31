"""Run in extension/ after all jobs finish."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
R=Path('results')
S=Path('../supplement')
def load(p,s):
    row=json.loads(p.read_text())
    assert row['seed']==s,p
    return row
def data(f):
    return [json.loads(x) for x in (S/'data'/f).read_text().splitlines()]
def single(xs):
    [v]=xs
    return v
A=data('c0.jsonl')+data('c1.jsonl')
T=data('touch_ablation.jsonl')
rows=[]
for i in range(20):
    b=load(R/f'b-{i}.json',i)
    p=load((R if i>=5 else S)/f'pca{i}.json',i)
    if i<5:
        small=single([x['mlp'][5] for x in A if (x['seed'],x['reg'],x['lam'],x['d'])==(i,'sig',100,4)])
        for w in (1,10):
            for mask in (True,False):
                b[('off' if mask else 'on')+str(w)]=single([x['error'] for x in T if (x['seed'],x['lam'],x['masked'])==(i,w,mask)])
    else: small=load(R/f'a4-{i}.json',i)['error']
    for k,val in enumerate(b.pop('gap_rms')): b[f'gap{k}']=val
    row=dict(**b,d4=small,d16=p['full'],drop=p['drop'],control=np.mean(p['control']))
    for arm in ['one','clean','clean_stop','roll_stop','roll']:
        c=load((R if i>=5 else S/'lorenz')/f'{arm}-{i}.json',i)
        assert c['arm']==arm and c['H']==(1 if arm=='one' else 10)
        if arm=='one': floor=c['floor']
        assert c['floor']==floor
        for m in ['Dstsp','DH']: row[arm+'_'+m]=c[m]
    rows.append(row)
with open('seeds.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
x={k:np.array([r[k] for r in rows]) for k in rows[0]}
assert all(np.isfinite(v).all() for v in x.values())
D={'A dimension':x['d16']-x['d4'],'A removal':x['drop']-x['control'],
   'B interaction':(x['on10']-x['on1'])-(x['off10']-x['off1']),
   'B rollout':x['actual']-x['iso']}
for label,a,b in [('C feedback','roll_stop','clean_stop'),('C gradient','roll','roll_stop')]:
    for m in ['Dstsp','DH']:D[label+' '+m]=x[a+'_'+m]-x[b+'_'+m]
def sign(d):
    nz=np.count_nonzero(d)
    return binomtest(int((d>0).sum()),nz).pvalue if nz else 1.
def holm(p):
    order=np.argsort(p)
    adj=np.empty_like(p)
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj
with open('effects.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['contrast','cohort','mean','lo','hi','negative','ties','p','holm'])
    for start in (0,5):
        ix=np.random.default_rng(12026).integers(start,20,(100000,20-start))
        ps=np.array([sign(v[start:]) for v in D.values()])
        for (label,v),p,a in zip(D.items(),ps,holm(ps)):
            d=v[start:]
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            w.writerow([label,f'{start}-19',d.mean(),lo,hi,int(sum(d<0)),int(sum(d==0)),p,a])
for k,v in x.items():print(k,round(v.mean(),6))
for reg in ('sig','vic'):
    pix=[load(R/f'pixels-{reg}-{s}.json',s) for s in range(5)]
    print(reg,{k:np.mean([r[k] for r in pix]).item() for k in ['clean','noisy','positive','n']})
