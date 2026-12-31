"""Prior-policy controls and train-only removal of gap-associated subspaces."""
from eval15 import (Path, sys, torch, json, F, OLD, SPLITS, OUT, load, windows, forecast,
                    encoded, mask_restore, mask_load, restore, evaluate, whitener,
                    fit_new, effective, write)
from evaluate14 import allframes
from decisions import readout


def probe(x,u,fit,test):
    a = allframes(x,fit)
    y = allframes(fit[4],fit)[:,6]
    b = allframes(u,test)
    target = allframes(test[4],test)[:,6]
    m = a.mean(0)
    # The removed axes are null up to float32 roundoff.
    coeff = torch.linalg.pinv(a-m,rtol=1e-5)@(y-y.mean())
    linear = (b-m)@coeff+y.mean()
    h = readout(a.float(),((y-y.mean())/y.std()).float(),F.mse_loss)
    with torch.no_grad():
        nonlinear = h(b.float())[:,0].double()*y.std()+y.mean()
    return {key:(value-target).square().reshape(-1,17).sum(1).tolist()
            for key,value in [('linear',linear),('nonlinear',nonlinear)]}


def ablate(data,codes,s,arm):
    train,fit,test = data
    z,x,u = codes
    whiten,spec = whitener(z,train)
    w = allframes(whiten(z),train)
    gap = allframes(train[4],train)[:,6]
    basis = torch.stack([gap,(-gap/10).exp(),(-gap/50).exp(),(gap<=1e-4).double()],1)
    coeff = torch.linalg.pinv(w-w.mean(0),rtol=1e-10)@(basis-basis.mean(0))
    assert torch.linalg.matrix_rank(coeff)==4
    v = torch.linalg.qr(coeff)[0]
    dirs = dict(white=v[:,:0],gap=v[:,:1],four=v)
    rnd = torch.Generator().manual_seed(140000+s)
    for i,r in enumerate(torch.randn(3,16,dtype=torch.float64,generator=rnd)):
        dirs[f'rand{i}'] = (r/r.norm())[:,None]
    rnd = torch.Generator().manual_seed(150000+s)
    for i in range(3):
        dirs[f'fourrand{i}'] = torch.linalg.qr(torch.randn(16,4,dtype=torch.double,generator=rnd))[0]
    wf,wt = windows(fit),windows(test)
    y = allframes(test[4],test)[:,6]
    old = json.loads((OLD/f'pixel/direction-mask-{arm}-{s}.json').read_text())
    old['white'] = json.loads((OLD/f'pixel/forecast-mask-{arm}-{s}.json').read_text())['white']
    row = dict(seed=s,arm=arm,rank=effective(spec),sst=(y-y.mean()).square().reshape(-1,17).sum(1).tolist())
    for key,d in dirs.items():
        proj = torch.eye(16,dtype=torch.double)-d@d.T
        assert torch.linalg.matrix_norm(proj@d)<1e-10
        a,b,c = [(whiten(t).double()@proj).float() for t in codes]
        diag = probe(b,c,fit,test)
        if key in old:
            diag['forecast'] = old[key]
        else:
            f = fit_new(a,train,s)
            diag['forecast'] = evaluate(forecast(b,f,wf),forecast(c,f,wt),wf,wt,False)['ordinary']
        row[key] = diag
    write(f'gap-{arm}-{s}',row)


def run(folder,mask_folder,view,s):
    policy = 'mix' if view in ('mix','mask') else 'open'
    train,fit,test = data = [load(folder,policy,k) for k in SPLITS]
    wf,wt = windows(fit),windows(test)
    if view==policy and s==0:
        act = evaluate(wf[2].flatten(1),wt[2].flatten(1),wf,wt)
        assert act['ordinary']==json.loads((OLD/f'pixel/action-{policy}.json').read_text())
        write('action-'+policy,act)
    aux = [None]*3
    if view=='mask':
        aux = [mask_load(mask_folder,k) for k in SPLITS]
    elif view=='maskopen':
        aux = [mask_load(folder,'masks-'+k) for k in SPLITS]
    for arm in ('observed','roll'):
        if view=='mask':
            enc,_ = mask_restore(OLD/'weights',arm,s)
        elif view=='maskopen':
            enc,_ = mask_restore(OLD/'checkpoints14','maskopen-'+arm,s)
        else:
            enc,_ = restore(OLD/'checkpoints14',view,arm,s)
        z,x,u = [encoded(enc,d,h) for d,h in zip(data,aux)]
        name = f'prior-{view}-{arm}-{s}'
        if not (OUT/(name+'.json')).exists():
            f = fit_new(z,train,s)
            res = evaluate(forecast(x,f,wf),forecast(u,f,wt),wf,wt)
            old = json.loads((OLD/f'pixel/forecast-{view}-{arm}-{s}.json').read_text())
            assert res['ordinary']==old['refit']
            res.update(view=view,seed=s,arm=arm,rank=effective(old['spectrum']),
                       fitting_positives=int(wf[3].sum()))
            write(name,res)
        if view=='mask' and not (OUT/f'gap-{arm}-{s}.json').exists():
            ablate(data,(z,x,u),s,arm)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
