"""Exploratory PushT benchmark. RGB only, episode-level splits."""
import os,sys,json
from pathlib import Path
os.environ['SDL_VIDEODRIVER']='dummy'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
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
    for j in range(1060):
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


if __name__=='__main__':
    X,A,C,ids=collect()
    for name,mask in [('train',(ids<140)|((ids>=240)&(ids<660))),('dev',(ids>=660)&(ids<860)),('test',ids>=860)]:
        torch.save((X[mask] if name=='train' else X[mask,1], A[mask], C[mask], ids[mask]),name+'.pt')
