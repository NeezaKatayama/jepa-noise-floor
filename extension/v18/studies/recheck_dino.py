"""Refit all contact heads from saved weights and regenerated RGB features."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from outcomes import load as record
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/"extension/v15"))
from eval15 import fit_score,score,load,windows,forecast
from vision import mlp
torch.set_num_threads(1)
ref,features=map(Path,sys.argv[1:3])
wf,wt=[windows(load(ref,"mix",k)) for k in ("fit","test")]
tokens=[torch.from_numpy(np.load(features/f"reduced-{k}.npy",mmap_mode="c")) for k in ("fit","test")]
for p in sorted(Path("dino").glob("*.pt")):
    refdata=record(p.with_suffix(".json"))
    adapter=nn.Sequential(nn.Linear(64,8),nn.GELU(),nn.Flatten(),nn.Linear(512,128),nn.GELU(),nn.Linear(128,16))
    old,fresh=mlp(18,16),mlp(18,16)
    for net,sd in zip((adapter,old,fresh),torch.load(p,map_location="cpu",weights_only=True)):
        net.load_state_dict(sd)
        net.requires_grad_(False).eval()
    fit,test=[torch.cat([adapter(v) for v in u.split(512)]).reshape(-1,17,16) for u in tokens]
    for k,net in (("original",old),("fresh",fresh),("endpoint",None)):
        a,b=[forecast(z,net,w) if net is not None else z[w[0],w[1]+8] for z,w in ((fit,wf),(test,wt))]
        h=fit_score(a,wf[3])
        with torch.no_grad():
            assert score(h(b),wt)==refdata[k],(p,k)
    print(p, "three sets of per-episode results reproduced",flush=True)
