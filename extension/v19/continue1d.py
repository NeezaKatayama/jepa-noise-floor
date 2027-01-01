"""Optimization check on the four observed-input models that motivated the concern.
Continue the original transition instead of initializing a fresh one. All other
parts of the replacement procedure follow the twenty-seed comparison.
"""
from pathlib import Path
import argparse,sys, json, csv, time
p=argparse.ArgumentParser()
p.add_argument("repo",type=Path)
p.set_defaults(arm="observed")
p.add_argument("seed",type=int)
p.add_argument("--out",type=Path,default=Path("continuation"))
args=p.parse_args()
root=args.repo.resolve()
sys.path.insert(0,str(root/"extension/v18"))
from observed_input_20step import fit_observed
from experiment import torch,F,JEPA,mlp,fit,rollout,readout,errors,contact

def count(net,seed):
    row={}
    for n,offset in [(9,90000),(20,190000)]:
        states,actions,obs=rollout(12000,n,seed+offset)
        with torch.no_grad():
            z=net.enc(obs[:,0])
        for j in range(n):
            with torch.no_grad():
                z=net.f(z,actions[:,j])
            h=j+1
            if h in (9,15,20):
                y=contact(states[:,h])
                if n==9:
                    classifier=readout(z,y)
                    row["short9"]=errors(classifier,z,y)
                else:
                    row["long"+str(h)]=errors(classifier,z,y)
    return row

def continue_fit(net,s):
    net.requires_grad_(False)
    initial=[p.detach().clone() for p in net.enc.parameters()]
    _,a,o=rollout(20000,12,s+10)
    with torch.no_grad():
        codes=torch.cat([net.enc(b) for b in o.flatten(0,1).split(4096)]).reshape(20000,13,16)
    torch.manual_seed(3000+s)
    net.pred.requires_grad_(True)
    net.pred.train()
    opt=torch.optim.AdamW(net.pred.parameters(),.001,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=3000)
    g=torch.Generator().manual_seed(999+s)
    for _ in range(3000):
        ix=torch.randint(20000,(512,),generator=g)
        t=torch.randint(3,(512,),generator=g)
        tt=t[:,None]+torch.arange(10)
        z=codes[ix[:,None],tt]
        pred=net.f(z,a[ix[:,None],tt])
        loss=F.mse_loss(pred,codes[ix[:,None],tt+1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    assert torch.isfinite(loss)
    assert all(torch.equal(v,w) for v,w in zip(initial,net.enc.parameters()))
    return net.eval()

if __name__=="__main__":
    s=args.seed
    assert 0<=s<4
    prior=args.out/f"observed-{s}.json"
    if prior.exists():
        r=json.loads(prior.read_text())
        if r["seed"]==s and r["origin"]=="observed" and "continued" in r:
            print("Existing",prior)
            sys.exit(0)
    start=time.time()
    net=fit_observed(s)[0] if args.arm=="observed" else fit("roll",s)[0]
    before=count(net,s)
    src=list(csv.DictReader((root/"extension/v18/observed_input_20step.csv").open()))[s]
    base=list(csv.DictReader((root/"extension/v13/counts.csv").open()))[s]
    assert int(base[args.arm])==before['short9'],before
    for h in (9,15,20):
        assert int(src[args.arm+"_fixed"+str(h)])==before["long"+str(h)],before
    print("Verified",s,args.arm,before,round(time.time()-start),flush=True)
    after=count(continue_fit(net,s),s)
    out=dict(seed=s,origin=args.arm,n=4000,original=before,continued=after)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/f"{args.arm}-{s}.json").write_text(json.dumps(out,allow_nan=False)+"\n")
    print(out,round(time.time()-start),flush=True)
