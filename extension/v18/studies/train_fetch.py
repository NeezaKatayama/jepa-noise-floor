"""State-input replication with fixed episodes and fresh observed-input transitions."""
import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
base=Path(sys.argv[1]).resolve()/"extension"
sys.path.insert(0,str(base/"v15"))
from eval15 import fit_new,balanced_head,score,forecast,windows
from vision import transition,mlp,sigreg
folder=Path(sys.argv[2])
out=Path(sys.argv[3])
out.mkdir(exist_ok=True,parents=True)
raw=[np.load(folder/f"raw-{j}.npz") for j in range(8)]
x,a,y,i=[torch.from_numpy(np.concatenate([d[k] for d in raw])) for k in ("x","a","y","i")]
assert torch.equal(i,torch.arange(3200)) and torch.isfinite(x).all()
mu,sd=x[:2400].mean((0,1)),x[:2400].std((0,1))
x=(x-mu)/sd.clamp_min(1e-6)
def split(b,e):
    return x[b:e],a[b:e],y[b:e],torch.full((e-b,),16),x[b:e]
train,fit,test=[split(*s) for s in [(0,2400),(2400,2800),(2800,3200)]]
wf,wt=windows(fit),windows(test)
valid=torch.nonzero(torch.arange(13)[None,:]+4<=train[3][:,None])
def measure(v,u):
    h=balanced_head(v,wf[3])
    with torch.no_grad():
        return score(h(u),wt)
def run(arm,s):
    torch.manual_seed(s)
    enc,f=mlp(14,16),mlp(18,16)
    opt=torch.optim.AdamW([*enc.parameters(),*f.parameters()],lr=.001,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=3000)
    g=torch.Generator().manual_seed(999+s)
    proj=torch.Generator().manual_seed(2000+s)
    for _ in range(3000):
        i,t=valid[torch.randint(len(valid),(64,),generator=g)].T
        torch.randint(4,(64,),generator=g)
        z=enc(x[i[:,None],t[:,None]+torch.arange(5)])
        p=z[:,0]
        preds=[]
        for k in range(4):
            p=transition(f,z[:,k] if arm=="observed" else p,a[i,t+k])
            preds.append(p)
        loss=F.mse_loss(torch.stack(preds,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    assert torch.isfinite(loss)
    enc.requires_grad_(False).eval()
    z,v,u=[enc(group[0]) for group in (train,fit,test)]
    fresh=fit_new(z,train,s)
    r={"seed":s,"origin":arm}
    for key,net in (("fresh",fresh),("original",f)):
        r[key]=measure(forecast(v,net,wf),forecast(u,net,wt))
    r["frame8"]=measure(v[wf[0],wf[1]+8],u[wt[0],wt[1]+8])
    if arm=="observed" and s==0:
        r["actions"]=measure(wf[2].flatten(1),wt[2].flatten(1))
    (out/f"{arm}-{s}.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    print(s,arm,flush=True)
for s in map(int,sys.argv[4:]):
    for mode in ("observed","roll"):
        run(mode,s)
