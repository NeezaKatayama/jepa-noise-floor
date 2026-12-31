import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

base=list(csv.DictReader(open('../information/paired.csv')))
assert [int(r['seed']) for r in base]==list(range(20))
data={'one':np.rint([float(r['actual'])*4000 for r in base]).astype(int)}
for arm in ('direct','observed','roll','observedcut','stop'):
    records=[json.loads(Path(f'results/{arm}-{i}.json').read_text()) for i in range(20)]
    assert all(r['seed']==i and r['n']==4000 and r['arm']==arm and np.isfinite(r['loss']) for i,r in enumerate(records))
    data[arm]=np.array([r['errors'] for r in records])
    print(arm,records[0]['params'])
with open('counts.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['seed',*data])
    w.writerows(zip(range(20),*data.values()))
for arm,x in data.items():print(arm,x.sum(),x.mean()/40,x.std(ddof=1)/40)
ix=np.random.default_rng(7100).integers(20,size=(100000,20))
rows=[]
for a,b in [('direct','one'),('roll','one'),('roll','observed'),('stop','observedcut'),('roll','stop'),('roll','direct')]:
    d=data[a]-data[b]
    n=(d!=0).sum()
    p=binomtest((d<0).sum(),n).pvalue if n else 1.
    rows.append([a,b,d.mean()/40,*np.quantile(d[ix].mean(1)/40,[.025,.975]),(d<0).sum(),20-n,p,''])
adj=0
for j,i in enumerate(sorted(range(3),key=lambda i:rows[i][-2])):
    adj=max(adj,min(1,(3-j)*rows[i][-2]))
    rows[i][-1]=adj
with open('differences.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('a b mean_pp low_pp high_pp lower ties p holm'.split())
    w.writerows(rows)
