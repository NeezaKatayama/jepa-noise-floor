"""Reaggregate the new image and transfer comparisons from per-seed outputs."""
from pathlib import Path
import json,csv
from functools import lru_cache
import numpy as np
def load(path):
    return json.loads(Path(path).read_text())
def write(path,fields,rows):
    with open(path,"w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)
@lru_cache(None)
def w(n,axis):
    return np.random.default_rng(14000+axis).multinomial(n,np.full(n,1/n),size=10000)/n
def stats(d):
    m,n=d.shape
    vals=np.einsum("bi,si->bs",w(n,1),d,optimize=False)
    means=(vals*w(m,0)).sum(1)
    assert np.isfinite(means).all()
    np.testing.assert_allclose(means[:5],[np.sum(d*w(m,0)[j,:,None]*w(n,1)[j,None,:]) for j in range(5)],atol=1e-10)
    return [d.mean(),*np.quantile(means,[.025,.975]),int((d.mean(1)>0).sum())]
def main():
    out=[]
    for treatment in ("original","replaced"):
        subset=[]
        for arm in ("observed","roll"):
            v=[load(f"oned/{arm}-{s}.json") for s in range(4)]
            assert all(t["seed"]==i and t["origin"]==arm and t["n"]==4000 for i,t in enumerate(v))
            data=np.array([[t[treatment]["long"+str(h)] for h in (9,15,20)] for t in v])/40
            subset.append(data)
            out.append([treatment,arm,*data.mean(0),*data[:,2]])
            print(out[-1])
        print("seedwise differences",np.round(subset[0]-subset[1],3))
    write("oned.csv","treatment origin step9_pct step15_pct step20_pct seed0_20 seed1_20 seed2_20 seed3_20",out)
    rows=[];perseed=[]
    data=load("dino/observed-0.json")["actions"]
    assert np.array(data).shape==(3,400)
    y=np.array(data)[2]
    assert y.sum()==1826
    actions=np.array(data)[:2].sum(0)*100/9
    assert np.isclose(actions.mean(),35)
    images={}
    for key in ("fresh","original","endpoint"):
        vals=[]
        for arm in ("observed","roll"):
            z=[]
            for s in range(10):
                r=load(f"dino/{arm}-{s}.json")
                assert r["seed"]==s and r["arm"]==arm
                cm=np.array(r[key])
                assert np.array_equal(cm[2],y)
                z.append(cm[:2].sum(0)*100/9)
                perseed.append([key,arm,s,r['params'],z[-1].mean()])
            vals.append(np.stack(z))
        x,u=vals
        images[key]=x-u
        print(key,"first4",x[:4].mean(),u[:4].mean(),"last6",x[4:].mean(),u[4:].mean())
        for name,first,second in [("observed_minus_roll",x,u),("commands_minus_roll",np.broadcast_to(actions,x.shape),u),("commands_minus_observed",np.broadcast_to(actions,x.shape),x)]:
            if name.startswith("commands") and key=="endpoint":
                continue
            rows.append([key,name,first.mean(),second.mean(),*stats(first-second)])
    rows.append(["extra_gap","fresh_minus_endpoint",images["fresh"].mean(),images["endpoint"].mean(),*stats(images["fresh"]-images["endpoint"])])
    for row in rows:print(*row[:2],np.round(row[2:],4))
    write("dinoseeds.csv","stage origin seed adapter_parameters error_pct",perseed)
    write("dinostats.csv","stage contrast first_pct second_pct gain_pp low_pp high_pp favorable_seeds",rows)
if __name__=="__main__":main()
