"""Evaluate predicted and actual codes with a fresh head per condition.
Diagnostics are computed before applying the readout, without using labels.
"""
from fit19 import (Path,torch,F,sys,np,windows,load,fit_score,series,mlp,transition,
                   adapter,encode,ORIGINS,MODES,optim,time)
import argparse

def sample(cache,features,testfile):
    data=load(cache,"mix","fit")
    d=np.load(testfile)
    assert np.array_equal(d["seeds"],np.arange(7920000,7920800))
    x,a,y,n=[torch.from_numpy(d[k]) for k in ("x","a","y","n")]
    wf=windows(data)
    wt=windows((x,a,y,n,torch.zeros(800,17,8)))
    assert len(wf[0])==3600 and (wt[1]==0).any()
    return series(features/"reduced-fit.npy"),x,wf,wt

@torch.no_grad()
def labels(wt):
    i,t,u,y,_=wt
    return dict(count=torch.bincount(i,minlength=800).numpy(),
                positive=torch.bincount(i[y.bool()],minlength=800).numpy())

@torch.no_grad()
def score(logits,wt):
    i,t,u,y,_=wt
    assert logits.shape==y.shape and torch.isfinite(logits).all()
    return torch.bincount(i[(logits>0)!=y.bool()],minlength=800).numpy()

@torch.no_grad()
def geometry(z,training):
    keep=torch.arange(17)[None,:]<=training[3][:,None]
    real=z[keep].double()
    C=torch.cov(real.T)
    ev,Q=torch.linalg.eigh(C)
    assert ev.min()>0
    p=ev/ev.sum()
    rank=(-torch.xlogy(p,p).sum()).exp()
    # Symmetric whitening, training frames only. No fitting on the evaluation episodes.
    W=(Q*ev.rsqrt())@Q.T
    R=(Q*ev.sqrt())@Q.T
    torch.testing.assert_close(W@C@W,torch.eye(16,dtype=torch.double),rtol=1e-5,atol=1e-7)
    return dict(rank=float(rank),eig=ev.numpy(),trace=float(ev.sum())), W,R

@torch.no_grad()
def jacobian(f,z,a,W,R):
    # The residual transition is pointwise. The gradient of each summed output
    # coordinate therefore returns one row per window, with the action fixed.
    with torch.enable_grad():
        v=z.detach().requires_grad_()
        p=transition(f,v,a)
        J=torch.stack([torch.autograd.grad(y,v,retain_graph=True)[0] for y in p.sum(0)],1).double()
    assert J.shape==(len(z),16,16)
    return torch.linalg.svdvals(J)[:,0],torch.linalg.svdvals(W@J@R)[:,0]

@torch.no_grad()
def predict(f,codes,w,metric=None):
    i,t,u,_,_=w
    p=codes[i,t]
    out={}
    if metric is not None:
        trace,W,R=metric
        j=jacobian(f,p[t==0],u[t==0,0],W,R)
        out.update(jac=j[0].numpy(),wjac=j[1].numpy())
    for h in range(1,9):
        p=transition(f,p,u[:,h-1])
        if metric is not None and h in (1,4,8):
            d=p.double()-codes[i,t+h].double()
            out["e"+str(h)]=float(d.square().sum(1).mean()/trace)
            out["we"+str(h)]=float((d@W).square().mean())
    assert torch.isfinite(p).all()
    return p,out

def readout(p,q,wf,wt):
    h=fit_score(p,wf[3])
    with torch.no_grad():
        return score(h(q),wt)

def evaluate(path,train,x,fitting,test,wf,wt,out):
    s=torch.load(path,weights_only=True,map_location='cpu')
    enc=adapter()
    enc.load_state_dict(s.pop("adapter"))
    enc.requires_grad_(False).eval()
    summaries,W,R=geometry(encode(enc,x),train)
    a,b=encode(enc,fitting),encode(enc,test)
    summaries.update(labels(wt))
    summaries["endpoint"]=readout(a[wf[0],wf[1]+8],b[wt[0],wt[1]+8],wf,wt)
    for m,sd in s.items():
        f=mlp(18,16)
        f.load_state_dict(sd)
        f.requires_grad_(False).eval()
        p,_=predict(f,a,wf)
        q,metrics=predict(f,b,wt,(summaries["trace"],W,R))
        summaries[m]=readout(p,q,wf,wt)
        summaries.update({m+"_"+k:v for k,v in metrics.items()})
    assert all(np.isfinite(a).all() for a in summaries.values())
    np.savez_compressed(out/(path.stem+".npz"),**summaries)

def direct(seed,data,x,test,wt):
    # All initial patches only. The classifier sees no intermediate image or contact bit.
    torch.manual_seed(seed)
    enc,head=adapter(),mlp(32,1)
    o,sch=optim([*enc.parameters(),*head.parameters()])
    g=torch.Generator().manual_seed(999+seed)
    i,t,u,y,_=windows(data)
    for k in range(3000):
        j=torch.randint(len(i),(64,),generator=g)
        z=enc(x[i[j],t[j]])
        logit=head(torch.cat([z,u[j].flatten(1)],1))[:,0]
        loss=F.binary_cross_entropy_with_logits(logit,y[j])
        o.zero_grad()
        loss.backward()
        o.step()
        sch.step()
    assert torch.isfinite(loss)
    with torch.no_grad():
        i,t,u,_,_=wt
        z=torch.cat([enc(test[ii,tt]) for ii,tt in zip(i.split(256),t.split(256))])
        return score(head(torch.cat([z,u.flatten(1)],1))[:,0],wt),len(y)

def main():
    p=argparse.ArgumentParser()
    for k in ("cache","features","testfile","nets","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--direct",action="store_true")
    p.add_argument("--watch",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    train=load(a.cache,"mix","train")
    x=series(a.features/"reduced-train.npy")
    fitting,test,wf,wt=sample(a.cache,a.features,a.testfile)
    if a.direct:
        fit=load(a.cache,"mix","fit")
        cmd=readout(wf[2].flatten(1),wt[2].flatten(1),wf,wt)
        for seed in range(10,20):
            dest=a.out/f"direct-{seed}.npz"
            if dest.exists():continue
            low,nlo=direct(seed,fit,fitting,test,wt)
            high,nhi=direct(seed,train,x,test,wt)
            np.savez_compressed(dest,**labels(wt),commands=cmd,fit=low,train=high,nfit=nlo,ntrain=nhi)
            print(dest,flush=True)
        return
    while True:
        pending=0
        for seed in range(10,20):
            for mode in ORIGINS:
                path=a.nets/f"{mode}-{seed}.pt"
                if (a.out/(path.stem+".npz")).exists():
                    continue
                if not path.is_file():
                    pending+=1
                    continue
                evaluate(path,train,x,fitting,test,wf,wt,a.out)
                print(path,flush=True)
        if not a.watch or not pending:
            break
        time.sleep(6)

if __name__=="__main__":
    main()
