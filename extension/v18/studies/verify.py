"""Check reported contrasts from compact records, independently of the simulators."""
from pathlib import Path
import csv
import numpy as np
from outcomes import load, stats


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def check_endpoints():
    saved=np.load("endpoint_cases.npz")
    pos=saved["positive"]
    assert pos.shape==(400,) and pos.sum()==1826
    table={(r["view"],r["readout"]):r for r in rows("endpoints.csv")}
    for view,n in [("geometry",5),("masks",10),("rgb",10)]:
        diffs={}
        for mode in ("forecast","frame8","ols_frame8","ols_frames78"):
            x,y=[np.stack([saved[f"{view}_{a}_{s}_{mode}"] for s in range(n)]) for a in ("observed","roll")]
            row=table[view,mode]
            np.testing.assert_allclose([x.mean()*100/9,y.mean()*100/9],
                [float(row[k]) for k in ("observed_error_pct","rollout_error_pct")])
            diffs[mode]=(x-y)*100/9
        diffs["forecast_minus_frame8"]=diffs["forecast"]-diffs["frame8"]
        for mode,d in diffs.items():
            row=table[view,mode]
            np.testing.assert_allclose(stats(d),[float(row[k]) for k in ("reduction_pp","low_pp","high_pp","favorable_pairs")],atol=1e-9)
    cmd=load("../../v15/v15runs/action-mix.json")["ordinary"]
    assert load("dino/observed-0.json")["actions"]==cmd
    for p in Path("dino").glob("*.json"):
        a=load(p)
        assert a["params"]==68248
        for k in ("fresh","original","endpoint"):
            assert np.array_equal(pos,a[k][2])
            assert (np.array(a[k][0])<=pos).all() and (np.array(a[k][1])<=9-pos).all()


def check_secondary():
    fetch=[np.load(f"fetch/raw-{i}.npz") for i in range(8)]
    assert np.array_equal(np.concatenate([r["i"] for r in fetch]),np.arange(3200))
    expected=fetch[-1]["y"][:,7:].sum(1)
    assert expected.sum()==119
    for p in Path("fetchruns").glob("*.json"):
        for mode in ("fresh","original","frame8"):
            assert np.array_equal(load(p)[mode][2],expected)
    init=np.array(load("../../v13/runs/random.json"))[:,0]
    for p in Path("planning").glob("*.json"):
        np.testing.assert_allclose(np.array(load(p))[:,0],init)
    r=rows("expert_comparison.csv")
    assert len(r)==7
    for col,val in zip(("one_block_balanced_error_pct","three_block_balanced_error_pct"),([18.02,17.36,41.94],[18.39,17.38,47.03])):
        x=np.array([float(row[col]) for row in r])
        np.testing.assert_allclose([x[0],x[1],x[2:].mean()],val,atol=.005)
    for p in Path("trial").glob("*.npz"):
        d=np.load(p)
        for k in ("mean","worst","bound"):
            m=d[k]*(2*d["labels"]-1)
            b=m[-1]-np.maximum(np.diff(m,axis=0),0).sum(0)
            assert np.all(b<=m.min(0)+1e-5)
            assert (m[:,b>0]>0).all()


if __name__=="__main__":
    check_endpoints()
    check_secondary()
    print("Matched outcomes, reference labels, starts, external comparisons and margin checks passed.")
