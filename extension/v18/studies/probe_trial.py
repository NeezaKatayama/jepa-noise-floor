"""Exploratory readout ablation. Like reset_pilot.py, uses only train and fit.
The encoder and the fresh transition are fixed. No adaptation at evaluation time.
"""
from reset_pilot import (opt, torch, np, base, load, windows, fit_new,
                         native_codes, matched15, restarted)
from decisions import mlp


def train_head(x, y, condition):
    # Same 500 batches of windows, model and seed. All eight starts are present.
    torch.manual_seed(0)
    head = mlp(16,1,64)
    optim = torch.optim.Adam(head.parameters(), lr=.003)
    g = torch.Generator().manual_seed(17017)
    F = torch.nn.functional
    for _ in range(500):
        batch = torch.randint(len(y),(256,),generator=g)
        scores = head(x[:,batch]).squeeze(-1)
        margin = scores * (2*y[batch]-1)
        ce = F.softplus(-margin).mean()
        if condition == "mean":
            loss = ce
        elif condition == "worst":
            loss = ce + 0.25 * F.relu(1 - margin.min(0).values).mean()
        elif condition == "bound":
            lo = margin[-1]-F.relu(margin[1:]-margin[:-1]).sum(0)
            loss = ce + 0.25 * F.relu(1-lo).mean()
        else:
            raise ValueError(condition)
        optim.zero_grad()
        loss.backward()
        optim.step()
    assert torch.isfinite(loss)
    return head.eval()


def trial(view,origin,s):
    enc,_=matched15.restore(base / "weights15",view,origin,s)
    z=native_codes(enc,opt.frames15,view,"train")
    codes=native_codes(enc,opt.frames15,view,"fit")
    f=fit_new(z,train,s)
    X=restarted(codes,f,wf)
    train_ix=wf[0]<200
    y=wf[3][train_ix]
    mu,sd=X[:,train_ix].mean((0,1)),X[:,train_ix].std((0,1))+1e-6
    X=(X-mu)/sd
    out={}
    for k in ("mean","worst","bound"):
        h=train_head(X[:,train_ix],y,k)
        with torch.no_grad():
            logs=h(X[:,~train_ix]).reshape(8,200,9)
            assert torch.isfinite(logs).all()
            out[k]=logs.numpy()
    np.savez_compressed(opt.out / f"{view}-{origin}-{s}.npz",labels=wf[3][~train_ix].reshape(200,9).numpy(),**out)
    print(view,origin,s,flush=True)


if __name__=='__main__':
    assert opt.out.name!="cases", "Specify --out trial"
    train,fit=[load(opt.cache14,"mix",k) for k in ("train","fit")]
    wf=windows(fit)
    for seed in opt.seeds:
        for view in ("masks","rgb"):
            for origin in ("observed","roll"):
                trial(view,origin,seed)
