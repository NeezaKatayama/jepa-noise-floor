"""Supplementary open-loop control with the original mask architecture."""
from pathlib import Path
import sys
import numpy as np
import torch
import json
from torch.nn import functional as F
from pixels14 import load,SPLITS,Task
from vision import frames,train,load as tensors
from evaluate14 import (ORIGINS,encoded,whitener,state_probe,windows,refit,
                        score,fit_score,forecast,write)
from planning import restore


def collect(folder,split):
    _,a,y,n,_ = load(folder,'open',split)
    start,size = SPLITS[split]
    env = Task(obs_type='pixels')
    xs,ds = [],[]
    for j in range(size):
        seed = start+j
        u = np.random.default_rng(5000000+seed).uniform(20,492,(4,2))
        x,_ = env.reset(seed=seed)
        images = [x.copy()]
        for k in range(int(n[j])):
            cmd = u[k//4]
            assert torch.equal(torch.tensor(cmd,dtype=torch.float32)/256-1,a[j,k])
            env.hit = False
            x,_,_,_,_ = env.step(cmd)
            assert bool(y[j,k])==env.hit
            images.append(x.copy())
        mask,d = frames(images+[images[-1]]*(16-int(n[j])))
        xs.append(mask)
        ds.append(d)
    env.close()
    torch.save((torch.stack(xs),torch.stack(ds),a,y,n),folder/f'masks-{split}.pt')


def evaluate(folder,seed):
    splits = ['train','fit','test']
    data = [load(folder,'open',k) for k in splits]
    aux = [tensors(folder,'masks-'+k) for k in splits]
    wf,wt = windows(data[1]),windows(data[2])
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=data[0][3][:,None])
    for arm in ORIGINS:
        file = folder/f'maskopen-{arm}-{seed}.pt'
        if not file.exists():
            net = train(aux[0],arm,seed)
            torch.save([module.state_dict() for module in net],file)
        enc,old = restore(folder,'maskopen-'+arm,seed)
        z,x,u = [encoded(enc,d,h) for d,h in zip(data,aux)]
        whiten,spec = whitener(z,data[0])
        row = dict(arm=arm,policy='maskopen',seed=seed,spectrum=spec,physical=state_probe(x,u,*data[1:]))
        for key in ['original','refit','white']:
            apply = whiten if key=='white' else lambda v:v
            f = old if key=='original' else refit((apply(z),data[0][1],valid),'observed',seed)
            h = fit_score(forecast(apply(x),f,wf),wf[3])
            row[key] = score(h(forecast(apply(u),f,wt)),wt)
        write(f'forecast-maskopen-{arm}-{seed}',row)
        print(arm,seed,[sum(map(sum,row[k][:2])) for k in ('original','refit','white')],flush=True)


if __name__=='__main__':
    cache = Path(sys.argv[1])
    for key in sys.argv[2:]:
        if key in SPLITS:
            collect(cache,key)
        else:
            evaluate(cache,int(key))
