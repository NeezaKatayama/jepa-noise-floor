"""Independent checks on archived counts and cohort assignments."""
from pathlib import Path
import numpy as np
import csv,json
def rows(f):
    with open(f) as stream:
        return list(csv.DictReader(stream))
def get(p):
    return json.loads(Path(p).read_text())
def run():
    # Reconstruct all original counts against prior records and test seed IDs.
    old=rows("../v18/observed_input_20step.csv")
    short=rows("../v13/counts.csv")
    for s in range(20):
        assert int(old[s]["seed"])==s
        for arm in ("observed","roll"):
            d=get(f"oned/{arm}-{s}.json")
            assert d["origin"]==arm and d["seed"]==s
            assert int(short[s][arm])==d["original"]["short9"]
            for h in ("9","15","20"):
                assert d["original"]["long"+h]==int(old[s][arm+"_fixed"+h])
            if s<4:
                assert d==get(f"../v18/studies/oned/{arm}-{s}.json")
    prev=np.load("../v18/holdout/scores.npz")
    for s in range(10):
        y=prev["hits"][:,7:].astype(bool)
        for a,r in [("obs","observed"),("roll","roll")]:
            v=prev[f"{r}_{s}_fresh"].reshape(y.shape)
            np.testing.assert_array_equal(((v>0)!=y).sum(1),np.load(f"secondary/{a}-{s}.npz")["prior"])
    for k in ("cut","full"):
        a,b=("obs_cut","roll_cut") if k=="cut" else ("obs","roll")
        load=lambda m,i:np.load(f"runs/{m}-{i}.npz")
        for model in ("obs","roll_cut","roll","endpoint","original"):
            pairs=np.array([(load(a,s)[model].sum()-load(b,s)[model].sum())/72 for s in range(10,20)])
            r=next(r for r in rows("results/rgb_contrasts.csv") if r["contrast"]==k and r["fit"]==model)
            np.testing.assert_allclose(pairs.mean(),float(r["gain"]),atol=1e-10)
            assert (pairs>0).sum()==int(r["favorable"])
    print("All original counts, paired comparisons and old model assignments verified.")
if __name__=="__main__":run()
