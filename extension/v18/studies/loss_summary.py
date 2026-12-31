"""Paired readout-only comparisons on identical windows."""
import numpy as np
from summarize import stats, metrics, write

rates, contrasts, by_seed = [],[],[]
ref = np.load("cases/masks-observed-0.npz")["labels"]
for view in ("masks","rgb"):
    for origin in ("observed","roll"):
        scores={}
        for kind in ("mean","worst","bound"):
            logits=[]
            for s in range(10):
                with np.load(f"trial/{view}-{origin}-{s}.npz") as d:
                    np.testing.assert_array_equal(ref,d["labels"])
                    logits.append(d[kind])
            vals=metrics(np.stack(logits),ref)
            scores[kind]=vals
            rates.append([view,origin,kind,*[a.mean() for a in vals.values()]])
            for s in range(10):
                by_seed.append([view,origin,kind,s,*[a[s].mean() for a in vals.values()]])
            print(view,origin,kind,'full err',round(vals["full"].mean(),2),
                  'all correct',round(vals["consistent_correct"].mean(),2))
        for name in ("mean","worst"):
            for k in ("full","last","consistent_correct","positive_bound"):
                # Positive always favors the proposed lower-margin penalty.
                v=(scores[name][k]-scores["bound"][k])*(1 if k in ("full","last") else -1)
                numbers=stats(v)
                contrasts.append([view,origin,name,k,*numbers])
                if k in ("full","consistent_correct"):
                    print("gain vs",name,k,np.round(numbers,3))
fields=" ".join(vals)
write("loss_rates.csv","view origin loss "+fields,rates)
write("loss_seeds.csv","view origin loss seed "+fields,by_seed)
write("loss_differences.csv","view origin comparator metric gain_pp low_pp high_pp favorable_seeds",contrasts)
