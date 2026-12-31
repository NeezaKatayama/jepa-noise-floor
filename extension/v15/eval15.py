"""Frozen native-input encoders, matched classifiers and confusion counts."""
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F
import frames15
import matched15
from evaluate14 import (load, windows, forecast, whitener, fit_score, score, refit,
                        encoded, mask_restore, mask_load, restore)
from decisions import readout

SPLITS = ('train','fit','test')
OUT = Path('v15runs')
OLD = Path('../v14')


def write(name,row):
    p = OUT/(name+'.json')
    p.with_suffix('.part').write_text(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    p.with_suffix('.part').replace(p)
    print(name,flush=True)


def balanced_head(z,y):
    rate = y.float().mean()
    assert 0 < rate < 1
    def objective(logit,b):
        w = torch.where(b.bool(),.5/rate,.5/(1-rate))
        return F.binary_cross_entropy_with_logits(logit,b,weight=w)
    mu,sd = z.mean(0),z.std(0)+1e-6
    h = readout((z-mu)/sd,y,objective)
    return lambda p:h((p-mu)/sd).squeeze(-1)


def evaluate(p,q,wf,wt,equal=True):
    h = fit_score(p,wf[3])
    row = dict(ordinary=score(h(q),wt))
    if equal:
        row['equal'] = score(balanced_head(p,wf[3])(q),wt)
    return row


def effective(spec):
    p = torch.tensor(spec['raw'],dtype=torch.double).clamp_min(0)
    p = p/p.sum()
    return float((-torch.special.xlogy(p,p).sum()).exp())


def fit_new(z,train,seed):
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=train[3][:,None])
    return refit((z,train[1],valid),'observed',seed)


@torch.no_grad()
def native_codes(net,folder,view,k):
    b = frames15.source(folder,view,k)
    return torch.cat([net(chunk.float()/255) for chunk in b.flatten(0,1).split(256)]).reshape(-1,17,16)


def run(folder,reference,view,arm,s):
    train,fit,test = [load(reference,'mix',k) for k in SPLITS]
    wf,wt = windows(fit),windows(test)
    net,original = matched15.restore(folder,view,arm,s)
    z,x,u = [native_codes(net,folder,view,k) for k in SPLITS]
    white,spec = whitener(z,train)
    row = dict(view=view,arm=arm,seed=s,rank=effective(spec),spectrum=spec,
               fitting_positives=int(wf[3].sum()))
    for key in ('original','refit','white'):
        a,b,c = (white(z),white(x),white(u)) if key=='white' else (z,x,u)
        f = original if key=='original' else fit_new(a,train,s)
        p,q = forecast(b,f,wf),forecast(c,f,wt)
        row[key] = evaluate(p,q,wf,wt,key=='refit')
    write(f'new-{view}-{arm}-{s}',row)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]))
