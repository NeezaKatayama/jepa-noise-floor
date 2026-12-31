"""DINOv2 planners. Paired starts and CEM noise follow the archived Push-T test."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import json, time
from transformers import Dinov2Model
torch.set_num_threads(1)
root,cache,weights,features,nets,out=map(Path,sys.argv[1:7])
device=sys.argv[7]
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root.resolve()/"extension/v15"))
from eval15 import fit_score,load,forecast,windows
from vision import transition,mlp,Task
data=load(cache,"mix","fit")
wf=windows(data)
basis=np.load(features/"basis.npz")
mu,W=[torch.from_numpy(basis[k]).float() for k in ("mu","W")]
backbone=Dinov2Model.from_pretrained(str(weights),local_files_only=True,use_safetensors=True).requires_grad_(False).eval().to(device)
reference=json.loads((root/"extension/v13/runs/random.json").read_text())
feat=torch.from_numpy(np.load(features/"reduced-fit.npy",mmap_mode="c")).reshape(-1,17,64,64)


@torch.no_grad()
def encode(images):
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
    x=F.interpolate(x,(112,112),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    tokens=backbone(pixel_values=x.to(device)).last_hidden_state[:,1:].cpu().half().float()
    return (tokens-mu)@W


def fit_pose(z):
    i,t=wf[:2]
    y=data[4][i,t+8,2:6].clone()
    y[:,:2]=(y[:,:2]-256)/128.
    mean,sd=z.mean(0),z.std(0)+1e-6
    x=(z-mean)/sd
    torch.manual_seed(0)
    h=mlp(16,4,64)
    opt=torch.optim.Adam(h.parameters(),.003)
    for _ in range(500):
        j=torch.randint(len(y),(256,))
        loss=F.mse_loss(h(x[j]),y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    def score(p):
        v=h((p-mean)/sd)
        return -v[:,:2].square().sum(1)-.25*(v[:,2:]-.5**.5).square().sum(1)
    return score


@torch.no_grad()
def run(enc,f,score):
    tasks=[Task(obs_type="pixels") for _ in range(50)]
    images=[env.reset(seed=1500000+j)[0] for j,env in enumerate(tasks)]
    initial=[float(e._get_coverage()) for e in tasks]
    assert max(abs(a-b[0]) for a,b in zip(initial,reference))<1e-8
    peak=initial.copy()
    done=[False]*50
    for k in range(15):
        codes=enc(encode(images))
        for j,env in enumerate(tasks):
            if done[j]:
                continue
            g=torch.Generator().manual_seed(1600000+15*j+k)
            a=torch.rand((64,2,2),generator=g)*472+20
            for it in range(3):
                p=codes[j].expand(64,-1)
                for t in range(8):
                    p=transition(f,p,a[:,t//4]/256-1)
                v=score(p)
                assert torch.isfinite(v).all()
                elite=a[v.topk(8,largest=True).indices]
                target=elite[0,0]
                if it<2:
                    extra=elite.mean(0)+elite.std(0).clamp_min(12)*torch.randn(56,2,2,generator=g)
                    a=torch.cat([elite,extra.clamp(20,492)])
            for _ in range(4):
                env.hit=False
                x,_,d,tr,info=env.step(target.numpy())
                images[j]=x
                peak[j]=max(peak[j],float(info["coverage"]))
                if d or tr:
                    done[j]=True
                    break
    for env in tasks:
        env.close()
    return [[a,b,int(b>.95)] for a,b in zip(initial,peak)]


for s in range(10):
    for origin in ("observed","roll"):
        enc=nn.Sequential(nn.Linear(64,8),nn.GELU(),nn.Flatten(),nn.Linear(512,128),nn.GELU(),nn.Linear(128,16))
        f=mlp(18,16)
        sd=torch.load(nets/f"{origin}-{s}.pt",weights_only=True,map_location="cpu")
        enc.load_state_dict(sd[0])
        f.load_state_dict(sd[1])
        enc.requires_grad_(False).eval()
        f.requires_grad_(False).eval()
        x=torch.cat([enc(t) for t in feat.flatten(0,1).split(128)]).reshape(-1,17,16)
        z=forecast(x,f,wf)
        for mode in ("coverage","pose"):
            path=out/f"{origin}-{mode}-{s}.json"
            if path.exists():
                continue
            tic=time.monotonic()
            score=fit_score(z,wf[4],True) if mode=="coverage" else fit_pose(z)
            trials=run(enc,f,score)
            path.write_text(json.dumps(trials,allow_nan=False)+"\n")
            print(origin,mode,s,np.mean(trials,0),round(time.monotonic()-tic,1),flush=True)
