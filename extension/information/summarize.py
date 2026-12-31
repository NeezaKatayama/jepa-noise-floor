import csv,json
from pathlib import Path
import numpy as np
post=list(csv.DictReader(open('posterior.csv')))
old=list(csv.DictReader(open('../seeds.csv')))
rows=[]
for s in range(20):
    r=json.loads(Path(f'control-{s}.json').read_text())
    assert r['seed']==s==int(post[s]['seed'])==int(old[s]['seed'])
    r.update({k:float(v) for k,v in post[s].items() if k!='seed'})
    for k in ['actual','iso']:
        r['archive_'+k]=float(old[s][k])
    rows.append(r)
with open('paired.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
x={k:np.array([r[k] for r in rows]) for k in rows[0]}
for k in x:print(k,x[k].mean(),x[k].std(ddof=1))
ix=np.random.default_rng(912).integers(0,20,size=(100000,20))
for k in ('physics','fine','iso','raw','encoded'):
    d=x['actual']-x[k]
    print('roll minus',k,d.mean(),np.quantile(d[ix].mean(1),[.025,.975]),sum(d>0))
print('archive max deviation',max(abs(x[k]-x['archive_'+k]).max() for k in ('actual','iso')))
