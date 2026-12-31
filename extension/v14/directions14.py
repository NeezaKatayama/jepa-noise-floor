"""Additional diagnostics after the initial mask whitening and probe analysis."""
from evaluate14 import (Path,sys,torch,mask_load,mask_restore,restore,load,encoded,
                       allframes,whitener,refit,forecast,score,fit_score,windows,write,ORIGINS)


def run(folder,policy,seed,mask_folder=None):
    mask = policy=='mask'
    splits = ['train','fit','test']
    train,fit,test = data = [load(folder,'mix' if mask else policy,k) for k in splits]
    aux = [mask_load(mask_folder,k) for k in splits] if mask else [None]*3
    wf,wt = windows(fit),windows(test)
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=train[3][:,None])
    for arm in ORIGINS:
        if mask:
            enc,_ = mask_restore(Path('weights'),arm,seed)
            enc.requires_grad_(False)
        else:
            enc,_ = restore(folder,policy,arm,seed)
        z,x,u = [encoded(enc,d,h) for d,h in zip(data,aux)]
        def measure(transform):
            f = refit((transform(z),train[1],valid),'observed',seed)
            head = fit_score(forecast(transform(x),f,wf),wf[3])
            return score(head(forecast(transform(u),f,wt)),wt)
        v = allframes(z,train)
        mu,sd = v.mean(0),v.std(0)
        assert sd.min()>0
        row = dict(standard=measure(lambda b:((b.double()-mu)/sd).float()))
        if mask:
            whiten,_ = whitener(z,train)
            w = allframes(whiten(z),train)
            gap = allframes(train[4],train)[:,6]
            coef = torch.linalg.pinv(w-w.mean(0),rtol=1e-10)@(gap-gap.mean())
            g = torch.Generator().manual_seed(140000+seed)
            vs = [coef,*torch.randn(3,16,dtype=torch.float64,generator=g)]
            for name,d in zip(('gap','rand0','rand1','rand2'),vs):
                d = d/d.norm()
                proj = torch.eye(16,dtype=torch.float64)-torch.outer(d,d)
                assert (proj@d).abs().max()<1e-10
                row[name] = measure(lambda b:(whiten(b).double()@proj).float())
        write(f'direction-{policy}-{arm}-{seed}',row)
        print(policy,arm,seed,{k:sum(map(sum,a[:2])) for k,a in row.items()},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(sys.argv[4]) if len(sys.argv)>4 else None)
