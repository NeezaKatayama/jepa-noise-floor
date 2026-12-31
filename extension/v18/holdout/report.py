"""Paired inference from archived logits. No model dependencies."""
import csv
import numpy as np
d=np.load("scores.npz")
assert np.array_equal(d["seeds"],np.arange(4900000,4900800))
i,t=np.nonzero(np.arange(9)[None,:]+8<=d["length"][:,None])
y=d["hits"][i,t+7].astype(bool)
count=np.bincount(i,minlength=800)
np.testing.assert_array_equal(count,d["counts"])
print("episodes",len(count),"windows",len(i),"positive",y.sum())
def weights(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=10000).astype(float)
ws,we=weights(10,14000)/10,weights(800,14001)
den=np.einsum("bi,i->b",we,count)
def errors(k):
    x=d[k]
    assert x.shape==y.shape and np.isfinite(x).all()
    return np.bincount(i[(x>0)!=y],minlength=800)
def mean(m):
    return m.sum(1).mean()*100/len(y)
def row(name,a,b):
    diff=a-b
    v=np.einsum("bi,si->bs",we,diff)
    draws=(v*ws).sum(1)*100/den
    res=[name,mean(a),mean(b),mean(diff),*np.quantile(draws,[.025,.975]),int((diff.sum(1)>0).sum())]
    print(*res)
    return res
def matrix(arm,key):
    return np.stack([errors(f"{arm}_{s}_{key}") for s in range(10)])
x,r=[matrix(a,"fresh") for a in ("observed","roll")]
u,v=[matrix(a,"endpoint") for a in ("observed","roll")]
cmd=np.broadcast_to(errors("commands"),r.shape)
data=[row("fresh",x,r),row("commands_minus_roll",cmd,r),row("endpoint",u,v),row("fresh_minus_endpoint",x-r,u-v)]
with open("estimates.csv","w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("comparison first second gain_pp low_pp high_pp favorable_pairs".split())
    w.writerows(data)
