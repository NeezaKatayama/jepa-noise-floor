"""Push-T image checks, observed-input refits, train-only whitening, physical probes."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from pixels14 import load, pixels, Task, POLICIES
from train14 import restore, ORIGINS
from freeze import refit
from vision import transition, load as mask_load
from planning import restore as mask_restore
from decisions import readout


def write(name,data):
    Path('pixel',name+'.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


@torch.no_grad()
def encoded(net, data, mask=None, swap=False):
    x, a, y, n, state = data
    if mask is not None:
        maps, d, u, v, length = mask
        assert torch.equal(a,u) and torch.equal(y,v) and torch.equal(n,length)
        assert not swap
        z = torch.cat([net(b,c) for b,c in zip(maps.flatten(0,1).split(512),
                                              d.flatten(0,1).split(512))])
    else:
        z = torch.cat([net(b[:,[2,1,0]] if swap else b)
                       for b in x.flatten(0,1).split(512)])
    assert torch.isfinite(z).all()
    return z.reshape(len(n),17,16)


def allframes(z,data):
    n = data[3]
    return z[torch.arange(17)[None,:] <= n[:,None]].double()


def whitener(train_z,train):
    v = allframes(train_z,train)
    mu = v.mean(0)
    cov = torch.cov(v.T)
    w,q = torch.linalg.eigh(cov)
    floor = 1e-6*w.max()
    assert w.max()>0.
    W = (q*w.clamp_min(floor).rsqrt()) @ q.T
    def apply(z):
        return ((z.double()-mu)@W).float()
    eig = torch.linalg.eigvalsh(torch.cov(apply(v).double().T))
    return apply,dict(raw=w.tolist(),white=eig.tolist(),clipped=int((w<floor).sum()))


def state_probe(fit_z,test_z,fit,test):
    # Ordinary least squares with intercept. Targets are never used by JEPA.
    x = allframes(fit_z,fit)
    y = allframes(fit[4],fit)[:,:7]
    mu = x.mean(0)
    b = y.mean(0)
    coeff = torch.linalg.pinv(x-mu,rtol=1e-10)@(y-b)
    assert bool((test[3]==16).all())
    pred = (test_z.double()-mu)@coeff+b
    target = test[4].double()[:,:,:7]
    sse = (pred-target).square().sum(1)
    sst = (target-target.mean((0,1))).square().sum(1)
    groups = [(0,2),(2,4),(4,6),(6,7)]
    # Episode-level sums retain pairing. Denominators use the full test mean.
    return {k:[v[:,i:j].sum(1).tolist() for i,j in groups] for k,v in [('sse',sse),('sst',sst)]}


def windows(data):
    a,y,n,state = data[1:]
    i,t = torch.nonzero(torch.arange(9)[None,:]+8<=n[:,None]).T
    u = a[i[:,None],t[:,None]+torch.arange(8)]
    return i,t,u,y[i,t+7],state[i,t+8,7]


@torch.no_grad()
def forecast(z,f,w,shuffle=False):
    i,t,u,_,_ = w
    if shuffle:
        i = (i+1)%len(z)
    p = z[i,t]
    for k in range(8):
        p = transition(f,p,u[:,k])
    assert torch.isfinite(p).all()
    return p


def fit_score(z,labels,coverage=False):
    mu,sd = z.mean(0),z.std(0)+1e-6
    head = readout((z-mu)/sd,labels,F.mse_loss if coverage else F.binary_cross_entropy_with_logits)
    return lambda p:head((p-mu)/sd).squeeze(-1)


@torch.no_grad()
def score(logits,w):
    i,_,_,y,_ = w
    assert len(y)==3600 and torch.isfinite(logits).all()
    pred = logits>0
    true = y.bool()
    # False negatives, false positives and positives by whole episode.
    return [torch.bincount(i[flag],minlength=400).tolist() for flag in
            (true & ~pred,~true & pred,true)]


def run(folder,policy,seed,mask_folder=None):
    mask = policy=='mask'
    splits = ['train','fit','test']
    train,fit,test = data = [load(folder,'mix' if mask else policy,k) for k in splits]
    aux = [mask_load(mask_folder,k) for k in splits] if mask else [None]*3
    wf,wt = windows(fit),windows(test)
    assert bool((test[3]==16).all())
    if not mask and seed==0:
        head = fit_score(wf[2].flatten(1),wf[3])
        write('action-'+policy,score(head(wt[2].flatten(1)),wt))
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=train[3][:,None])
    for arm in ORIGINS:
        if mask:
            enc,old = mask_restore(Path('weights'),arm,seed)
            enc.requires_grad_(False)
        else:
            enc,old = restore(folder,policy,arm,seed)
        z,x,u = [encoded(enc,d,h) for d,h in zip(data,aux)]
        whiten,spectrum = whitener(z,train)
        row = dict(arm=arm,policy=policy,seed=seed,spectrum=spectrum,physical=state_probe(x,u,fit,test))
        if not mask:
            swapped = encoded(enc,test,swap=True)
        for key in ['original','refit','white']:
            if key=='original':
                f = old
                transform = lambda p:p
            else:
                transform = whiten if key=='white' else lambda p:p
                f = refit((transform(z),train[1],valid),'observed',seed)
            # All three cases fit a new head on forecasts from the fitting episodes only.
            h = fit_score(forecast(transform(x),f,wf),wf[3])
            row[key] = score(h(forecast(transform(u),f,wt)),wt)
            if key=='refit' and not mask:
                row['swap'] = score(h(forecast(swapped,f,wt)),wt)
                row['shuffle'] = score(h(forecast(u,f,wt,shuffle=True)),wt)
            if key=='refit' and mask:
                r = json.loads(Path(f'runs/frozen-{seed}.json').read_text())[arm+'/observed']
                assert np.array_equal(np.sum(row[key][:2],axis=0),r['by_episode'])
        write(f'forecast-{policy}-{arm}-{seed}',row)
        print(policy,arm,seed,{k:sum(map(sum,row[k][:2])) for k in ['original','refit','white']},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(sys.argv[4]) if len(sys.argv)>4 else None)
