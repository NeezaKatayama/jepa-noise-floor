from pathlib import Path
import json,csv
import numpy as np
def read(key):return json.loads(Path(key+'.json').read_text())
dev,test,sel=map(read,['dev','test','selection'])
N=np.array(test['counts'])
base=np.array(test['baseline'])
assert len(N)==200 and len(dev['counts'])==100
def get(obj,reg,size,w,n,t):
    rows=[r for r in obj['rows'] if (r['method'],r['episodes'],r['weight'],r['updates'],r['tau'])==(reg,size,w,n,t)]
    assert [r['seed'] for r in rows]==list(range(5))
    E=np.array([r['errors_by_episode'] for r in rows])
    assert np.allclose(E.sum(1)/sum(obj['counts']),[r['error'] for r in rows])
    return E,np.array([r['balanced_accuracy'] for r in rows])
def pct(E):return 100*E.sum(1)/sum(N)
def summary(E):
    v=pct(E)
    return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'
# Two-way resampling of seeds and held-out episodes, retaining pairings.
rng=np.random.default_rng(194)
ix=rng.integers(5,size=(20000,5))
ep=rng.integers(200,size=(20000,200))
def interval(d):
    boot=np.take_along_axis(d[ix].mean(1),ep,axis=1).sum(1)/N[ep].sum(1)*100
    return [pct(d).mean(),*np.quantile(boot,[.025,.975])]
print('baseline',sum(base)/sum(N),'test',sum(N),'dev',sum(dev['counts']),'probe',test['probe_n'])
with open('summary.csv','w') as f,open('changes.csv','w') as c:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['method','episodes','updates','weight','clean_error_pct','clean_sd','noisy_error_pct','noisy_sd','noisy_balanced_accuracy_pct'])
    writer=csv.writer(c,lineterminator='\n')
    writer.writerow(['method','noisy_contrast','pp','lo','hi'])
    for reg in ('sig','vic'):
        scores={v:get(dev,reg,560,v,3000,.5)[0].sum()/5/sum(dev['counts']) for v in (.1,1,10)}
        print(reg,scores)
        assert sel[reg]==min(scores,key=scores.get)
        cases=[(140,600,1),(140,3000,1),(560,600,1),(560,3000,1)]
        if sel[reg]!=1:cases.append((560,3000,sel[reg]))
        errors=[]
        for size,n,v in cases:
            clean,_=get(test,reg,size,v,n,0)
            noisy,ba=get(test,reg,size,v,n,.5)
            errors.append(noisy)
            w.writerow([reg,size,n,v,pct(clean).mean(),pct(clean).std(ddof=1),pct(noisy).mean(),pct(noisy).std(ddof=1),100*ba.mean()])
            print(size,n,v,summary(clean),summary(noisy),round(100*ba.mean(),2))
        a,b,d,e=errors[:4]
        for label,delta in [('selected-constant',errors[-1]-base),('selected-short',errors[-1]-a),('duration140',b-a),('duration560',e-d),('size600',d-a),('size3000',e-b),('tuning',errors[-1]-e)]:
            result=interval(delta)
            print(label,np.round(result,3))
            writer.writerow([reg,label,*result])
