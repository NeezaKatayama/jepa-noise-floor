import numpy as np,json,csv
from pathlib import Path
def read(path):return json.loads(Path('runs',path+'.json').read_text())
outcomes=np.array(read('contact-outcomes'))
assert outcomes.shape==(200,16)
print('chance and oracle',outcomes.mean(),outcomes.any(1).mean())
by={}
with open('selection.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('mode seed final_contact native_success peak_coverage'.split())
    for a in ['one','observed','roll']:
        rows=[]
        for s in range(5):
            r=read(f'ctrl-{a}-{s}')
            y=outcomes[np.arange(len(outcomes)),r['picks']]
            rows.append(y)
            z=np.array(r['native'])
            if a=='one' and s==0:ref=z[:,0]
            assert np.allclose(ref,z[:,0])
            w.writerow([a,s,y.mean(),z[:,2].mean(),z[:,1].mean()])
        by[a]=np.array(rows).astype(float)*100
        print(a,by[a].mean(),by[a].mean(1))
rng=np.random.default_rng(2100)
for a in ['one','observed']:
    d=by['roll']-by[a]
    boot=[]
    for i in range(100):
        x=rng.integers(5,size=(100,5,1));y=rng.integers(200,size=(100,1,200))
        boot.extend(d[x,y].mean((1,2)))
    print('difference vs',a,d.mean(),np.quantile(boot,[.025,.975]))
