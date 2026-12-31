"""Run with Python >=3.10, numpy >=1.24 and scipy >=1.10 in this folder."""
from pathlib import Path
import itertools,json,math,csv
import numpy as np
from scipy.special import roots_jacobi
from scipy.stats import binomtest
def load(prefix):
    r=[json.loads(l) for p in sorted(Path('data').glob(prefix+'*.jsonl')) for l in p.read_text().splitlines()]
    assert len(r)==(20 if prefix=='touch' else 60)
    return r
A,B,C,T=map(load,['c','b','d','touch'])
def get(rows,func,**kw):
    m=sorted((r['seed'],func(r)) for r in rows if all(r[k]==v for k,v in kw.items()))
    assert [i for i,x in m]==list(range(5))
    return np.array([x for i,x in m])
idx=np.array(list(itertools.product(range(5),repeat=5)))
def delta(name,x):
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975],method='inverted_cdf')
    nz=int(sum(x!=0))
    p=binomtest(int(sum(x>0)),nz).pvalue if nz else 1.
    print(name,*[round(v,6) for v in (x.mean(),lo,hi,p)],x.round(5))
    out.writerow([name,*x,x.mean(),lo,hi,p])
with open('contrasts.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['contrast',*range(5),'mean','lo','hi','sign_p'])
    for lam in [1,10,100]:
        x,y=[get(A,lambda r:r['mlp'][5],reg='sig',lam=lam,d=d) for d in [4,16]]
        delta('A lambda='+str(lam),y-x)
    for mask in [False,True]:
        x,y=[get(T,lambda r:r['error'],masked=mask,lam=l) for l in [1,10]]
        delta('B mask='+str(mask),y-x)
    for d in [4,16]:
        for metric in ['Dstsp','DH']:
            def score(h):
                return np.mean([get(C,lambda r:r[metric],d=d,H=h,reg=r,lam=l) for r,l in [('sig',1),('sig',10),('vic',1)]],axis=0)
            delta('C d='+str(d)+' '+metric,score(10)-score(1))
# Population diagnostic, one symmetric sign and d-1 independent Gaussian coordinates.
# The squared first component of a uniform direction is Beta(1/2,(d-1)/2).
with open('projections.csv','w') as f:
    w=csv.writer(f);w.writerow(['d','nodes','mean','relative_sd_K16','relative_sd_K64','relative_sd_K256'])
    for d in [4,16]:
        u,p=roots_jacobi(128,(d-3)/2,-.5)
        a=(1+u[:,None])/2;p=p/p.sum()
        for n in [10,40,400]:
            t=np.linspace(.25,4,n)
            g=np.exp(-t*t/2)
            y=g*(np.cos(t*np.sqrt(a))*np.exp(-(1-a)*t*t/2)-g)**2
            q=((y[:,1:]+y[:,:-1])*np.diff(t)/2).sum(1)
            mu=p@q
            sd=np.sqrt(p@((q-mu)**2))
            row=[d,n,mu,*[sd/(mu*np.sqrt(k)) for k in (16,64,256)]]
            print(*[round(x,9) for x in row]);w.writerow(row)
