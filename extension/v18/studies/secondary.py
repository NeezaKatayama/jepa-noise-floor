"""Balanced Fetch error and paired Push-T planning results. Run in studies/."""
import numpy as np
from outcomes import load, stats, w, write

def fetch():
    records=[[load(f"fetchruns/{arm}-{s}.json") for s in range(10)] for arm in ("observed","roll")]
    pos=np.asarray(records[0][0]["actions"][2])
    assert pos.sum()==119 and pos.shape==(400,)
    neg=9-pos
    we,ws=w(400,1),w(10,0)
    def ratio(a,b):
        den=np.einsum("bi,i->b",we,b)
        assert np.all(den>0)
        return np.einsum("bi,si->bs",we,a)/den[:,None]
    def evaluate(cm):
        fn,fp,y=np.asarray(cm).transpose(1,0,2)
        assert (y==pos).all() and (fn<=pos).all() and (fp<=neg).all()
        scores=50*(fn.sum(1)/pos.sum()+fp.sum(1)/neg.sum())
        samples=50*(ratio(fn,pos)+ratio(fp,neg))
        return scores,(ws*samples).sum(1)
    values=[]
    def report(k,name,p,q):
        delta=p[0]-q[0]
        values.append([k,name,p[0].mean(),q[0].mean(),delta.mean(),*np.quantile(p[1]-q[1],[.025,.975]),int((delta>0).sum())])
    actions=evaluate([records[0][0]["actions"]]*10)
    for key in ("fresh","original","frame8"):
        x,u=[evaluate([r[key] for r in group]) for group in records]
        report(key,"observed_minus_roll",x,u)
        if key!="frame8":
            report(key,"commands_minus_roll",actions,u)
    write("fetchstats.csv","stage contrast first_ber_pct second_ber_pct gain_pp low_pp high_pp favorable_seeds",values)

def planning():
    rows=[]
    for mode in ("coverage","pose"):
        x,y=[np.stack([load(f"planning/{a}-{mode}-{s}.json") for s in range(10)]) for a in ("observed","roll")]
        assert x.shape==y.shape==(10,50,3) and np.allclose(x[:,:,0],y[0,:,0]) and np.allclose(x[:,:,0],y[:,:,0])
        for z in (x,y):
            assert (z[:,:,1]>=z[:,:,0]).all() and ((z[:,:,1]>.95)==z[:,:,2]).all()
        rows.append([mode,x[:,:,0].mean()*100,x[:,:,1].mean()*100,y[:,:,1].mean()*100,int(x[:,:,2].sum()),int(y[:,:,2].sum()),*stats(100*(y[:,:,1]-x[:,:,1]))])
    write("planningstats.csv","score start_pct observed_peak_pct roll_peak_pct observed_hits roll_hits roll_minus_observed_pp low_pp high_pp favorable_seeds",rows)

if __name__=="__main__":
    fetch()
    planning()
