"""Can a matched probe read contact from the observed end frame alone?
Use the archived fit/test episodes. Compare against published fresh refits.
"""
from pathlib import Path
import sys, json, argparse, csv
import numpy as np
import torch

p=argparse.ArgumentParser()
for arg in ("repo","frames","ref","geom"):
    p.add_argument(arg,type=Path)
a=p.parse_args()
base=a.repo.resolve()/"extension"
sys.path.insert(0,str(base/"v15"))
from eval15 import load, windows, native_codes, matched15, fit_score, score, mask_restore, encoded, mask_load
torch.set_num_threads(1)
v15=base/"v15/v15runs"
def read(p):
    return json.loads(p.read_text())
def write(name,fields,rows):
    with open(name,"w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)
def summarize(x, controls):
    n=len(x)
    ws,we=controls
    vals=np.einsum("bi,si->bs",we,x,optimize=False)/400
    means=(vals*ws).sum(1)/n
    assert np.isfinite(means).all()
    return [x.mean(), *np.quantile(means,[.025,.975]), int((x.mean(1)>0).sum())]
def frames(view,origin,seed):
    if view=="geometry":
        enc,_=mask_restore(base/"v13/weights",origin,seed)
        enc.requires_grad_(False)
        codes=[encoded(enc,data,side) for data,side in zip(inputs,aux)]
        old=read(base/f"v13/runs/frozen-{seed}.json")[origin+"/observed"]
        assert old["n"]==3600 and old["positive"]==1826
        referr=np.array(old["by_episode"])
    else:
        enc,_=matched15.restore(base/"v15/weights15",view,origin,seed)
        codes=[native_codes(enc,a.frames,view,k) for k in ("fit","test")]
        old=np.array(read(v15/f"new-{view}-{origin}-{seed}.json")["refit"]["ordinary"])
        assert np.array_equal(old[2],pos)
        referr=old[:2].sum(0)
    result={"forecast":referr}
    # Two observations bracket the last control only in the additional diagnostic.
    for key,offsets in [("frame8",[8]),("frames78",[7,8])]:
        xv,xt=[torch.cat([c[w[0],w[1]+j] for j in offsets],1) for w,c in zip((wf,wt),codes)]
        if key=="frame8":
            head=fit_score(xv,wf[3])
            with torch.no_grad():out=head(xt)
            counts=np.array(score(out,wt))
            assert np.array_equal(counts[2],pos)
            result[key]=counts[:2].sum(0)
        # Linear least squares with an intercept, invariant to invertible
        # changes of coordinates under full column rank (no ridge).
        x=xv.double()
        x0=x.mean(0)
        X=x-x0
        assert torch.linalg.matrix_rank(X)==X.shape[1]
        ys=2*wf[3].double()-1
        pred=(xt.double()-x0)@torch.linalg.lstsq(X,ys-ys.mean(),driver="gelsd").solution+ys.mean()
        counts=np.array(score(pred,wt))
        assert np.array_equal(counts[2],pos)
        result["ols_"+key]=counts[:2].sum(0)
    return result
inputs=[load(a.ref,"mix",k) for k in ("fit","test")]
aux=[mask_load(a.geom,k) for k in ("fit","test")]
wf,wt=map(windows,inputs)
assert all(len(w[0])==3600 for w in (wf,wt))
pos=torch.bincount(wt[0][wt[3].bool()],minlength=400).numpy()
assert pos.sum()==1826
summary=[];raw={};perseed=[]
for view,n in [("geometry",5),("masks",10),("rgb",10)]:
    matrix={}
    for arm in ("observed","roll"):
        for s in range(n):
            row=frames(view,arm,s)
            for k,v in row.items():
                assert v.shape==(400,) and np.all((v>=0)&(v<=9))
                raw[f"{view}_{arm}_{s}_{k}"]=v
                perseed.append([view,arm,s,k,v.sum(),v.sum()/36])
                matrix.setdefault((arm,k),[]).append(v)
    controls=[np.random.default_rng(14000+j).multinomial(t,np.full(t,1/t),size=10000)
              for j,t in enumerate([n,400])]
    ds={}
    for key in row:
        x,y=[np.array(matrix[arm,key])*100/9 for arm in ("observed","roll")]
        d=x-y
        ds[key]=d
        summary.append([view,key,n,x.mean(),y.mean(),*summarize(d,controls)])
    summary.append([view,"forecast_minus_frame8",n,"","",*summarize(ds["forecast"]-ds["frame8"],controls)])
    for r in summary[-5:]:
        print(r[0],r[1],[round(float(i),3) if i!="" else i for i in r[2:]],flush=True)
np.savez_compressed("endpoint_cases.npz",positive=pos,**raw)
write("endpoints.csv","view readout seed_pairs observed_error_pct rollout_error_pct reduction_pp low_pp high_pp favorable_pairs",summary)
write("endpoint_seeds.csv","view origin seed readout errors error_pct",perseed)
