"""Extract DINOv2-S/14 patch tokens without cropping the 96-pixel Push-T frames."""
from pathlib import Path
import time, sys, json, hashlib
import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2Model
torch.set_num_threads(1)
root = Path(sys.argv[1])
folder = Path(sys.argv[2])
weights = Path(sys.argv[3])
out = Path(sys.argv[4])
device = sys.argv[5]
sys.path.insert(0,str(root.resolve() / "extension/v15"))
from frames15 import source
out.mkdir(parents=True,exist_ok=True)
expected='ed25f3a31f01632728cabb09d1542f84ab7b0056'
if (weights/"model.json").exists():
    meta=json.loads((weights/"model.json").read_text())
    assert meta["sha"]==expected
    sha=next(r["lfs"]["sha256"] for r in meta["siblings"] if r["rfilename"]=="model.safetensors")
    assert hashlib.sha256((weights/"model.safetensors").read_bytes()).hexdigest()==sha
model,info=Dinov2Model.from_pretrained(str(weights),local_files_only=True,use_safetensors=True,output_loading_info=True)
print("loading",info,flush=True)
assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
model.requires_grad_(False).eval()
mean=torch.tensor([.485,.456,.406])[None,:,None,None]
sd=torch.tensor([.229,.224,.225])[None,:,None,None]


def image(x):
    rgb=x.reshape(-1,16,16,6,6,3).permute(0,5,1,3,2,4).reshape(-1,3,96,96)
    t=F.interpolate(rgb.float()/255,(112,112),mode="bicubic",align_corners=False,antialias=True)
    return (t.clamp(0,1)-mean)/sd


@torch.no_grad()
def extract(x):
    z=model(pixel_values=x).last_hidden_state[:,1:]
    assert z.shape[1:]==(64,384)
    return z.float().cpu()


with torch.no_grad():
    probe=image(source(folder,"rgb","train").flatten(0,1)[:3])
    cpu=extract(probe)
    model.to(device)
    early=extract(probe.to(device))
    cosine=F.cosine_similarity(cpu,early,dim=-1)
    print("min cosine with CPU",float(cosine.min()),flush=True)
    assert cosine.min()>.999
    for k in ("train","fit","test"):
        x=source(folder,"rgb",k).flatten(0,1)
        path=out/f"tokens-{k}.npy"
        start=time.monotonic()
        z=np.lib.format.open_memmap(path,dtype=np.float16,mode="w+",shape=(len(x),64,384))
        for i in range(0,len(x),64):
            v=extract(image(x[i:i+64]).to(device))
            z[i:i+len(v)]=v.numpy()
            if i%4096==0 or i==384:
                print(k,i,len(x),round(time.monotonic()-start,3),flush=True)
        z.flush()
        print(k,len(x),round(time.monotonic()-start,3),flush=True)
