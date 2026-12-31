"""Matched four-step JEPA after frozen DINOv2 patch extraction.
The learned adapter outputs 16 numbers. The DINOv2 backbone never changes.
"""
import json,sys,argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
parser=argparse.ArgumentParser()
for field in ("root","cache","features","output"):
    parser.add_argument(field,type=Path)
parser.add_argument("arm",choices=["roll","observed"])
parser.add_argument("seed",type=int)
args=parser.parse_args()
torch.set_num_threads(1)
sys.path.insert(0,str(args.root.resolve()/"extension/v15"))
from eval15 import fit_new,load,forecast,windows,evaluate,fit_score,score
from vision import transition,mlp,sigreg


def train(x,actions,valid,arm,seed):
    torch.manual_seed(seed)
    # 8 by 8 grid with 64 fixed standardized principal components per patch.
    enc=nn.Sequential(nn.Linear(64,8),nn.GELU(),nn.Flatten(),nn.Linear(512,128),
                      nn.GELU(),nn.Linear(128,16))
    f=mlp(18,16)
    g=torch.Generator().manual_seed(999+seed)
    proj=torch.Generator().manual_seed(2000+seed)
    opt=torch.optim.AdamW([*enc.parameters(),*f.parameters()],lr=.001,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=3000)
    for k in range(3000):
        i,t=valid[torch.randint(len(valid),(64,),generator=g)].T
        torch.randint(4,(64,),generator=g)
        j=t[:,None]+torch.arange(5)
        z=enc(x[i[:,None],j].flatten(0,1)).reshape(64,5,16)
        p=z[:,0]
        preds=[]
        for h in range(4):
            p=transition(f,z[:,h] if arm=="observed" else p,actions[i,t+h])
            preds.append(p)
        loss=F.mse_loss(torch.stack(preds,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if k%500==0:
            print(k,float(loss.detach()),flush=True)
    assert torch.isfinite(loss)
    return enc.requires_grad_(False).eval(),f.requires_grad_(False).eval()


@torch.no_grad()
def encode(enc,x):
    return torch.cat([enc(b) for b in x.flatten(0,1).split(512)]).reshape(-1,17,16)


def dataset(k):
    return torch.from_numpy(np.load(args.features/f"reduced-{k}.npy",mmap_mode="c")).reshape(-1,17,64,64)


def run(arm,seed):
    train_data,fit,test=[load(args.cache,"mix",k) for k in ("train","fit","test")]
    x,xv,xt=map(dataset,("train","fit","test"))
    valid=torch.nonzero(torch.arange(13)[None,:]+4<=train_data[3][:,None])
    assert len(x)==2400 and len(xv)==len(xt)==400
    adapter,f=train(x,train_data[1],valid,arm,seed)
    z,fitz,testz=[encode(adapter,u) for u in (x,xv,xt)]
    fresh=fit_new(z,train_data,seed)
    filename=args.output/f"{arm}-{seed}"
    torch.save((adapter.state_dict(),f.state_dict(),fresh.state_dict()),filename.with_suffix(".pt"))
    wf,wt=windows(fit),windows(test)
    results={"arm":arm,"seed":seed,"params":sum(p.numel() for p in adapter.parameters())}
    def measure(key,p,q):
        h=fit_score(p,wf[3])
        with torch.no_grad():
            results[key]=score(h(q),wt)
        print(key,np.array(results[key])[:2].sum()/36,flush=True)
    for key,net in [("original",f),("fresh",fresh)]:
        measure(key,forecast(fitz,net,wf),forecast(testz,net,wt))
    measure("endpoint",fitz[wf[0],wf[1]+8],testz[wt[0],wt[1]+8])
    if seed==0 and arm=="observed":
        measure("actions",wf[2].flatten(1),wt[2].flatten(1))
        reference=json.loads((args.root/"extension/v15/v15runs/action-mix.json").read_text())
        assert results["actions"]==reference["ordinary"]
    filename.with_suffix(".json").write_text(json.dumps(results,allow_nan=False)+"\n")


args.output.mkdir(exist_ok=True,parents=True)
run(args.arm,args.seed)
