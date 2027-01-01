"""New starts using the original mixed policy and fixed DINOv2 transform."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model
torch.set_num_threads(1)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v15"))
from frames15 import Task, commands
vit,output=map(Path,sys.argv[1:3])
device=sys.argv[3]
basis=np.load("../v18/studies/dino/basis.npz")
mu,W=[torch.from_numpy(basis[k]).float() for k in ("mu","W")]
backbone=Dinov2Model.from_pretrained(str(vit),local_files_only=True,use_safetensors=True).requires_grad_(False).eval().to(device)

@torch.no_grad()
def extract(frames):
    x=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
    x=F.interpolate(x,(112,112),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    p=backbone(pixel_values=x.to(device)).last_hidden_state[:,1:].cpu().half().float()
    assert p.shape[1:]==(64,384)
    return ((p-mu)@W).numpy()

env=Task(obs_type="pixels")
seeds=np.arange(7920000,7920800)
a=np.zeros((800,16,2),np.float32)
y=np.zeros((800,16),np.float32)
n=np.zeros(800,np.int64)
frames=[]
features=[]
for i,seed in enumerate(seeds):
    rng=np.random.default_rng(int(seed))
    obs,info=env.reset(seed=int(seed))
    frames.append(obs.copy())
    for t in range(16):
        if t%4==0:
            u=commands(info,rng)
        env.hit=False
        obs,_,done,trunc,info=env.step(u)
        a[i,t]=np.asarray(u,dtype=np.float32)/256-1
        y[i,t]=env.hit
        frames.append(obs.copy())
        if done or trunc:
            break
    n[i]=t+1
    frames.extend([frames[-1]]*(15-t))
    while len(frames)>=64:
        features.append(extract(frames[:64]))
        del frames[:64]
    if (i+1)%100==0:
        print(i+1,flush=True)
env.close()
if frames:
    features.append(extract(frames))
x=np.concatenate(features).reshape(800,17,64,64)
assert np.isfinite(x).all()
np.savez(output,x=x,a=a,y=y,n=n,seeds=seeds)
