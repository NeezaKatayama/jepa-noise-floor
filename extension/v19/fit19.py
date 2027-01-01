"""Joint fitting and frozen-encoder refits in the four-by-three transfer experiment."""
from pathlib import Path
import sys
import time
import argparse
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v15"))
from eval15 import load, windows, fit_score, forecast
from vision import mlp, sigreg, transition
torch.set_num_threads(1)

ORIGINS=("obs","obs_cut","roll_cut","roll")
MODES=("obs","roll_cut","roll")

def adapter():
    return nn.Sequential(nn.Linear(64,8),nn.GELU(),nn.Flatten(),nn.Linear(512,128),
                         nn.GELU(),nn.Linear(128,16))

def series(x):
    return torch.from_numpy(np.load(x,mmap_mode="c")).reshape(-1,17,64,64)

def optim(parameters):
    o=torch.optim.AdamW(parameters,lr=.001,weight_decay=.0001)
    return o,torch.optim.lr_scheduler.OneCycleLR(o,.002,total_steps=3000)

def window_batches(data,s):
    valid=torch.nonzero(torch.arange(13)[None,:]+4<=data[3][:,None])
    g=torch.Generator().manual_seed(999+s)
    for _ in range(3000):
        i,t=valid[torch.randint(len(valid),(64,),generator=g)].T
        torch.randint(4,(64,),generator=g)
        yield i,t

def inputs(mode,k,z,p):
    u=z[:,k] if mode.startswith("obs") else p
    return u.detach() if k>0 and mode.endswith("_cut") else u

def predictive_loss(mode,z,net,a,i,t):
    p=z[:,0]
    predictions=[]
    for k in range(4):
        p=transition(net,inputs(mode,k,z,p),a[i,t+k])
        predictions.append(p)
    return F.mse_loss(torch.stack(predictions,1),z[:,1:])

def joint(mode,seed,x,data):
    torch.manual_seed(seed)
    enc,f=adapter(),mlp(18,16)
    o,sch=optim([*enc.parameters(),*f.parameters()])
    proj=torch.Generator().manual_seed(2000+seed)
    for i,t in window_batches(data,seed):
        j=t[:,None]+torch.arange(5)
        z=enc(x[i[:,None],j].flatten(0,1)).reshape(64,5,16)
        loss=predictive_loss(mode,z,f,data[1],i,t)+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        o.zero_grad()
        loss.backward()
        o.step()
        sch.step()
    assert torch.isfinite(loss)
    return enc.requires_grad_(False).eval(),f.requires_grad_(False).eval()

def refit(mode,seed,codes,data,initial=None):
    torch.manual_seed(3000+seed)
    f=mlp(18,16) if initial is None else copy.deepcopy(initial).requires_grad_(True)
    o,sch=optim(f.parameters())
    for i,t in window_batches(data,seed):
        z=codes[i[:,None],t[:,None]+torch.arange(5)]
        loss=predictive_loss(mode,z,f,data[1],i,t)
        o.zero_grad()
        loss.backward()
        o.step()
        sch.step()
    assert torch.isfinite(loss)
    return f.requires_grad_(False).eval()

def encode(enc,x):
    with torch.no_grad():
        return torch.cat([enc(t) for t in x.flatten(0,1).split(512)]).reshape(-1,17,16)

def run(cache,features,out,mode,s):
    path=out/f"{mode}-{s}.pt"
    if path.exists():
        return
    tic=time.time()
    data=load(cache,"mix","train")
    x=series(features/"reduced-train.npy")
    enc,f=joint(mode,s,x,data)
    print("joint",mode,s,round(time.time()-tic,1),flush=True)
    initial={k:v.clone() for k,v in enc.state_dict().items()}
    codes=encode(enc,x)
    state={"adapter":initial,"original":f.state_dict()}
    for m in MODES:
        state[m]=refit(m,s,codes,data).state_dict()
        print(m,s,round(time.time()-tic,1),flush=True)
    if mode in ("obs","roll"):
        state["continue_obs"]=refit("obs",s,codes,data,f).state_dict()
        if mode=="roll":
            state["continue_roll"]=refit("roll",s,codes,data,f).state_dict()
    assert all(torch.equal(v,initial[k]) for k,v in enc.state_dict().items())
    torch.save(state,path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print("complete",mode,s,round(time.time()-tic,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("cache","features","out"):
        p.add_argument(field,type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("origin",choices=ORIGINS)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a.cache,a.features,a.out,a.origin,a.seed)
