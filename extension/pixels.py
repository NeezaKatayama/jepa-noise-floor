"""Exploratory PushT benchmark. RGB only, episode-level splits."""
import os,sys,json
from pathlib import Path
os.environ['SDL_VIDEODRIVER']='dummy'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gym_pusht.envs.pusht import PushTEnv
import torch, numpy as np
from torch import nn
from train import mlp,sigreg,vc
from run import probe

class Task(PushTEnv):
    def _handle_collision(self,arbiter,space,data):
        super()._handle_collision(arbiter,space,data)
        if {s.body for s in arbiter.shapes}=={self.agent,self.block}:
            self.hit=True

def collect():
    env=Task(obs_type='pixels')
    frames=[]; actions=[]; contacts=[]; ids=[]
    for j in range(240):
        rng=np.random.default_rng(40000+j)
        x,info=env.reset(seed=40000+j)
        assert x.shape==(96,96,3)
        for k in range(16):
            if k%4==0:
                a=(info['block_pose'][:2]+rng.normal(0,50,2) if rng.random()<.7 else rng.uniform(25,487,2)).clip(20,492)
            env.hit=False
            y,_,done,trunc,info=env.step(a)
            frames.append(np.stack([x,y]))
            ids.append(j);actions.append(a);contacts.append(env.hit)
            x=y
            if done or trunc:break
    env.close()
    return (torch.from_numpy(np.stack(frames)).permute(0,1,4,2,3),
            torch.tensor(np.array(actions),dtype=torch.float32)/256-1,
            torch.tensor(contacts,dtype=torch.float32),torch.tensor(ids))

def run(seed,reg):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+999)
    enc=nn.Sequential(nn.Conv2d(3,12,6,4,1),nn.GELU(),nn.Conv2d(12,24,4,2,1),nn.GELU(),
        nn.Conv2d(24,32,4,2,1),nn.GELU(),nn.Flatten(),nn.Linear(32*6*6,32))
    pred=mlp(34,32)
    opt=torch.optim.AdamW([*enc.parameters(),*pred.parameters()],lr=.001)
    for i in range(600):
        idx=torch.randint(0,int((ids<140).sum()),(64,),generator=g)
        z=enc(X[idx].flatten(0,1).float()/255).reshape(-1,2,32)
        p=z[:,0]+pred(torch.cat([z[:,0],A[idx]],1))
        zz=z.flatten(0,1)
        loss=(p-z[:,1]).square().mean()+(sigreg(zz,g) if reg=='sig' else vc(zz))
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        z=torch.cat([enc(x.float()/255) for x in X[ids>=140,1].split(128)])
    a=ids[ids>=140]<190
    y=C[ids>=140]
    scale=z[a].var(0).mean().sqrt()
    r=dict(seed=seed,reg=reg,positive=y[~a].mean().item(),n=int((~a).sum()),scale=scale.item())
    for key,t in [('clean',0),('noisy',.5)]:
        x=z+t*scale*torch.randn(z.shape,generator=torch.Generator().manual_seed(900+seed))
        r[key]=probe(x[a],y[a],x[~a],y[~a])
    Path(f'pixels-{reg}-{seed}.json').write_text(json.dumps(r,allow_nan=False))
    print(r,flush=True)

if __name__=='__main__':
    X,A,C,ids=collect()
    for s in range(5):
        for method in ('sig','vic'):
            run(s,method)
