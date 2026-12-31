"""Two Push-T collection policies. Training receives only pooled RGB and actions."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from vision import commands, Task

SPLITS = {'train':(1100000,2400),'fit':(1200000,400),'test':(1300000,400)}
POLICIES = ('mix','open')


def pixels(images):
    rgb = torch.from_numpy(np.stack(images)).permute(0,3,1,2)
    return F.avg_pool2d(rgb.float()/255,3).contiguous()


def physical(env):
    p = env.agent.position
    b = env.block
    gap = min(piece.point_query(p).distance for piece in b.shapes)-15.
    return [p.x,p.y,b.position.x,b.position.y,np.sin(b.angle),
            np.cos(b.angle),max(gap,0.),float(env._get_coverage())]


def collect(folder,policy,split):
    assert policy in POLICIES
    start,n = SPLITS[split]
    env = Task(obs_type='pixels')
    x = torch.empty(n,17,3,32,32)
    labels = torch.zeros(n,17,8)
    actions = torch.zeros(n,16,2)
    hit = torch.zeros(n,16)
    lengths = torch.zeros(n,dtype=torch.long)
    for i in range(n):
        seed = start+i
        # For open-loop collection no draw depends on a frame, a control outcome or simulator state.
        targets = np.random.default_rng(5000000+seed).uniform(20,492,(4,2))
        rng = np.random.default_rng(seed)
        obs,info = env.reset(seed=seed)
        images = [obs.copy()]
        labels[i,0] = torch.tensor(physical(env))
        for t in range(16):
            if t%4==0:
                u = targets[t//4] if policy=='open' else commands(info,rng)
            env.hit = False
            obs,_,done,trunc,info = env.step(u)
            images.append(obs.copy())
            labels[i,t+1] = torch.tensor(physical(env))
            actions[i,t] = torch.tensor(u,dtype=torch.float32)/256-1
            hit[i,t] = float(env.hit)
            if done or trunc:
                break
        lengths[i] = t+1
        x[i] = pixels(images+[images[-1]]*(15-t))
    env.close()
    assert torch.isfinite(x).all() and lengths.min()>0
    print(policy,split,n,'short episodes',int((lengths!=16).sum()),flush=True)
    torch.save((x,actions,hit,lengths,labels),folder/f'{policy}-{split}.pt')


def load(folder,policy,split):
    return torch.load(folder/f'{policy}-{split}.pt',weights_only=True,mmap=True)


if __name__ == '__main__':
    collect(Path(sys.argv[1]),*sys.argv[2:])
