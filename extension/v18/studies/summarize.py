"""Summarize restart comparisons, retaining both directions of contact errors."""
from pathlib import Path
import csv
import numpy as np

N = 10000
rng = np.random.default_rng(17001)
w_seed = rng.multinomial(10, np.full(10, 1/10), size=N)/10
w_case = rng.multinomial(200, np.full(200, 1/200), size=N)/200

def stats(v):
    assert v.shape == (10,200)
    ep = np.einsum("bi,si->bs",w_case,v,optimize=False)
    estimates = (ep*w_seed).sum(1)
    assert np.isfinite(estimates).all()
    np.testing.assert_allclose(estimates[:8],[np.sum(v * w_seed[j,:,None] * w_case[j,None,:]) for j in range(8)],atol=1e-10)
    return [v.mean(), *np.quantile(estimates, [.025,.975]), int((v.mean(1)>0).sum())]

def write(path, columns, content):
    with open(path, "w") as f:
        w=csv.writer(f, lineterminator="\n")
        w.writerow(columns.split())
        w.writerows(content)

def metrics(q, y):
    assert q.shape==(10,8,200,9) and y.shape==(200,9)
    error = (q > 0) != y
    m = q.astype(float) * (2*y.astype(float)-1)
    # A lower bound on the smallest signed margin across the eight origins.
    charge = np.maximum(0, np.diff(m,axis=1)).sum(1)
    B = m[:,-1]-charge
    np.testing.assert_allclose(B,(m[:,0]+m[:,-1]-np.abs(np.diff(m,axis=1)).sum(1))/2,atol=1e-10)
    assert np.all(B <= m.min(1)+1e-10)
    assert not np.any((B>0) & error.any(1))
    r0,r7=error[:,0],error[:,-1]
    out=dict(full=r0,last=r7,harm=(r0 & ~r7),benefit=(r7 & ~r0),
             excess=r0.astype(float)-r7,consistent_correct=~error.any(1),positive_bound=B>0)
    assert np.allclose(out['excess'],out['harm'].astype(float)-out['benefit'])
    return {k:v.mean(2)*100 for k,v in out.items()}

if __name__ == "__main__":
    summary, contrasts, seeds = [], [], []
    ref=None
    for view in ("masks","rgb"):
        for head in ("paired","free"):
            results = []
            for origin in ("observed","roll"):
                data=[]
                for s in range(10):
                    with np.load(f"cases/{view}-{origin}-{s}.npz") as d:
                        data.append(d[head])
                        if ref is None:
                            ref=d["labels"]
                        np.testing.assert_array_equal(ref,d["labels"])
                values=metrics(np.stack(data),ref)
                results.append(values)
                print(view,head,origin, *(f"{k}={v.mean():.2f}" for k,v in values.items()))
                summary.append([view,head,origin,*[v.mean() for v in values.values()]])
                for s in range(10):
                    seeds.append([view,head,origin,s,*[v[s].mean() for v in values.values()]])
            for k in values:
                diff = results[0][k]-results[1][k]
                ci=stats(diff)
                contrasts.append([view,head,k,*ci])
                if k in ("full","last","excess"):
                    print(k,np.round(ci,3))
    print("Positive windows in exploratory scoring:",int(ref.sum()),"/",ref.size)
    names="view head origin "
    fields=" ".join(values)
    write("rates.csv",names+fields,summary)
    write("rates_seeds.csv",names+"seed "+fields,seeds)
    write("contrasts.csv","view head metric observed_minus_roll_pp low_pp high_pp positive_seeds",contrasts)
