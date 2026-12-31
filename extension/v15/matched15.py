"""Matched fully learned patch CNN. RGB, masks and block-averaged RGB use identical weights at initialization."""
import sys,time
from pathlib import Path
from frames15 import source,load,torch,F
from torch import nn
from vision import mlp,transition,sigreg

VIEWS = ('rgb','blur','masks')
ARMS = ('observed','roll')


class Merge(nn.Module):
    def forward(self,x):
        n,h,w,c = x.shape
        return x.reshape(n,h//2,2,w//2,2,c).permute(0,1,3,2,4,5).reshape(n,h//2,w//2,4*c)


def networks():
    # Linear maps shared across non-overlapping patches implement strided convolutions.
    enc = nn.Sequential(nn.Unflatten(1,(16,16)),nn.Linear(108,16),nn.GELU(),
        Merge(),nn.Linear(64,24),nn.GELU(),Merge(),nn.Linear(96,32),nn.GELU(),
        nn.Flatten(),nn.Linear(512,128),nn.GELU(),nn.Linear(128,16))
    return enc,mlp(18,16)


def restore(folder,view,arm,s):
    states = torch.load(folder/f'new-{view}-{arm}-{s}.pt',weights_only=True,map_location='cpu')
    net = networks()
    for m,st in zip(net,states):
        m.load_state_dict(st)
        m.requires_grad_(False).eval()
    return net


def train(x,a,valid,arm,s,steps=3000,batch=64):
    torch.manual_seed(s)
    enc,f = networks()
    opt = torch.optim.AdamW([*enc.parameters(),*f.parameters()],lr=.001,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=steps)
    g = torch.Generator().manual_seed(999+s)
    proj = torch.Generator().manual_seed(2000+s)
    for step in range(steps):
        i,t = valid[torch.randint(len(valid),(batch,),generator=g)].T
        torch.randint(4,(batch,),generator=g)
        j = t[:,None]+torch.arange(5)
        pixels = x[i[:,None],j].flatten(0,1).float().div_(255)
        z = enc(pixels).reshape(batch,5,16)
        p = z[:,0]
        out = []
        for k in range(4):
            p = transition(f,z[:,k] if arm=='observed' else p,a[i,t+k])
            out.append(p)
        loss = F.mse_loss(torch.stack(out,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    assert torch.isfinite(loss)
    return [enc.state_dict(),f.state_dict()]


if __name__=='__main__':
    folder,reference = map(Path,sys.argv[1:3])
    _,a,_,n,_ = load(reference,'mix','train')
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=n[:,None])
    for seed in map(int,sys.argv[3:]):
        for view in VIEWS:
            x = source(folder,view,'train')
            for arm in ARMS:
                file = folder/f'new-{view}-{arm}-{seed}.pt'
                if file.exists():
                    continue
                start = time.time()
                state = train(x,a,valid,arm,seed)
                torch.save(state,file.with_suffix('.tmp'))
                file.with_suffix('.tmp').replace(file)
                print(seed,view,arm,round(time.time()-start,2),flush=True)
