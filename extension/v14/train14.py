"""RGB Push-T with no simulator or probe labels in the training objective."""
import sys
import time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from pixels14 import load, POLICIES
from vision import sigreg, mlp, transition

ORIGINS = ('observed','roll')


def networks():
    enc = nn.Sequential(
        nn.Conv2d(3,8,3,2,1),nn.GELU(),
        nn.Conv2d(8,12,3,2,1),nn.GELU(),
        nn.Conv2d(12,16,3,2,1),nn.GELU(),nn.Flatten(),
        nn.Linear(256,96),nn.GELU(),nn.Linear(96,16))
    return enc,mlp(18,16)


def restore(folder,policy,origin,seed):
    checkpoint = torch.load(folder/f'cnn-{policy}-{origin}-{seed}.pt',weights_only=True)
    net = networks()
    for component,state in zip(net,checkpoint):
        component.load_state_dict(state)
        component.eval().requires_grad_(False)
    return net


def train(x,a,n,origin,seed):
    torch.manual_seed(seed)
    enc,f = networks()
    opt = torch.optim.AdamW([*enc.parameters(),*f.parameters()],lr=.001,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=3000)
    g = torch.Generator().manual_seed(999+seed)
    proj = torch.Generator().manual_seed(2000+seed)
    valid = torch.nonzero(torch.arange(13)[None,:]+4 <= n[:,None])
    for step in range(3000):
        i,t = valid[torch.randint(len(valid),(64,),generator=g)].T
        torch.randint(4,(64,),generator=g)  # match mask run sampling
        j = t[:,None]+torch.arange(5)
        z = enc(x[i[:,None],j].flatten(0,1)).reshape(64,5,16)
        p = z[:,0]
        out = []
        for k in range(4):
            p = transition(f,z[:,k] if origin=='observed' else p,a[i,t+k])
            out.append(p)
        loss = F.mse_loss(torch.stack(out,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    assert torch.isfinite(loss)
    return [enc.state_dict(),f.state_dict()]


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    for seed in map(int,sys.argv[2:]):
        for policy in POLICIES:
            x,a,_,n,_ = load(folder,policy,'train')
            for origin in ORIGINS:
                output = folder/f'cnn-{policy}-{origin}-{seed}.pt'
                if output.exists():
                    continue
                start = time.time()
                state = train(x,a,n,origin,seed)
                torch.save(state,output.with_suffix('.tmp'))
                output.with_suffix('.tmp').replace(output)
                print(seed,policy,origin,round(time.time()-start,2),flush=True)
