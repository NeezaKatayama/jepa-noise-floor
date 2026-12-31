"""Collect full-resolution images and all matched inputs from the same episodes."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
# Reuse the prior simulator and readout code without duplicating the implementation.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v14'))
from pixels14 import SPLITS, Task, load, commands


def prepare(x,mode):
    # NHWC bytes. 6x6 patches are rearranged, not averaged. All pixels are retained.
    if mode=='masks':
        r,g,b = x.to(torch.int16).unbind(-1)
        x = torch.stack([b-r>85,(b-r>=26)&(b-r<=48)&(g>r)&(b>g)&(r<190),
                         (g-r>20)&(g-b>20)],-1).to(torch.uint8)*255
    elif mode=='blur':
        # Same native input shape, each non-overlapping 3x3 cell has its mean color.
        y = x.float().reshape(-1,32,3,32,3,3).mean((2,4))
        x = y.round().to(torch.uint8).repeat_interleave(3,1).repeat_interleave(3,2)
    else:
        assert mode=='rgb'
    return x.reshape(-1,16,6,16,6,3).permute(0,1,3,2,4,5).reshape(-1,256,108)


def collect(folder,reference,split):
    start,n = SPLITS[split]
    x,a,h,lengths,_ = load(reference,'mix',split)
    assert (lengths==16).all()
    env = Task(obs_type='pixels')
    out = {k:np.lib.format.open_memmap(folder/f'{k}-{split}.npy',mode='w+',dtype='uint8',
                                      shape=(n,17,256,108)) for k in ('rgb','masks','blur')}
    for j in range(n):
        seed = start+j
        obs,info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        frames = [obs.copy()]
        for t in range(16):
            if t%4==0:
                u = commands(info,rng)
            assert torch.equal(torch.tensor(u,dtype=torch.float32)/256-1,a[j,t])
            env.hit = False
            obs,_,_,_,info = env.step(u)
            assert bool(h[j,t])==env.hit
            frames.append(obs.copy())
        rgb = torch.from_numpy(np.stack(frames))
        assert rgb.shape==(17,96,96,3)
        assert torch.equal(F.avg_pool2d(rgb.permute(0,3,1,2).float()/255,3),x[j])
        for k,buf in out.items():
            buf[j] = prepare(rgb,k).numpy()
    for buf in out.values():
        buf.flush()
    env.close()
    print(split,n,'episodes checked against images, commands and labels',flush=True)


def source(folder,mode,split):
    return torch.from_numpy(np.load(folder/f'{mode}-{split}.npy',mmap_mode='c'))


if __name__=='__main__':
    collect(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
