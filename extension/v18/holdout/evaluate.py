"""Rebuild heads on the original fitting data, check old predictions, then score the new starts."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"v15"))
from eval15 import fit_score,score,load,windows,forecast
from vision import mlp

cache,features,extra=map(Path,sys.argv[1:])
bundle=Path("../studies/dino")
d=np.load(extra)
wf,wt=[windows(load(cache,"mix",k)) for k in ("fit","test")]
x,a,y,n=[torch.from_numpy(d[k]) for k in ("x","a","y","n")]
wn=windows((x,a,y,n,torch.zeros(800,17,8)))
assert np.array_equal(d["seeds"],np.arange(4900000,4900800))
inputs=[torch.from_numpy(np.load(features/f"reduced-{k}.npy",mmap_mode="c")) for k in ("fit","test")]+[x.flatten(0,1)]
out=dict(seeds=d["seeds"],actions=a.numpy(),hits=y.numpy(),length=n.numpy(),counts=torch.bincount(wn[0],minlength=800).numpy())
def classify(name,source,original,new,check):
    h=fit_score(source,wf[3])
    with torch.no_grad():
        assert score(h(original),wt)==check
        logit=h(new)
        assert torch.isfinite(logit).all()
        out[name]=logit.numpy()
def read(p):
    return json.loads(p.read_text())
classify("commands",*[w[2].flatten(1) for w in (wf,wt,wn)],read(bundle/"observed-0.json")["actions"])
for arm in ("observed","roll"):
    for s in range(10):
        p=bundle/f"{arm}-{s}.pt"
        old=read(p.with_suffix(".json"))
        enc=nn.Sequential(nn.Linear(64,8),nn.GELU(),nn.Flatten(),nn.Linear(512,128),nn.GELU(),nn.Linear(128,16))
        f=mlp(18,16)
        sd=torch.load(p,map_location="cpu",weights_only=True)
        enc.load_state_dict(sd[0])
        f.load_state_dict(sd[2])
        enc.requires_grad_(False).eval()
        f.requires_grad_(False).eval()
        codes=[torch.cat([enc(t) for t in z.split(512)]).reshape(-1,17,16) for z in inputs]
        for k in ("fresh","endpoint"):
            data=[forecast(z,f,w) if k=="fresh" else z[w[0],w[1]+8] for z,w in zip(codes,(wf,wt,wn))]
            classify(f"{arm}_{s}_{k}",*data,old[k])
        print(arm,s,flush=True)
np.savez_compressed("scores.npz",**out)
