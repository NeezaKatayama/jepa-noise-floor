from train import *
from floor import floor
TAUS=[0,.05,.1,.2,.3,.5,1.]
def probe(X,y,Xt,yt,seed=0,steps=500):
    torch.manual_seed(seed); mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; Xt=(Xt-mu)/sd
    m=mlp(X.shape[1],1,64); o=torch.optim.Adam(m.parameters(),3e-3)
    for i in range(steps):
        j=torch.randint(0,len(X),(1024,)); l=F.binary_cross_entropy_with_logits(m(X[j])[:,0],y[j]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): return ((m(Xt)[:,0]>0).float()!=yt).float().mean().item()
def hist_bayes(s,y,st,yt,nb=80):                    # best decision per bin, fitted on one half, scored on the other
    q=torch.quantile(s[:100000],torch.linspace(0,1,nb+1)[1:-1]); b=torch.bucketize(s,q); bt=torch.bucketize(st,q)
    n1=torch.bincount(b,y,minlength=nb); n=torch.bincount(b,minlength=nb); d=(n1>n/2).float()
    return (d[bt]!=yt).float().mean().item()
def tv1(s):                                          # plug-in TV between standardized projection and N(0,1), 60 bins
    e=torch.linspace(-4,4,61); h=torch.histc(s.clamp(-3.999,3.999),60,-4,4)/len(s)
    c=.5*(1+torch.erf(e/2**.5)); p=c[1:]-c[:-1]; p[0]+=c[0]; p[-1]+=1-c[-1]
    return .5*(h-p).abs().sum().item()
@torch.no_grad()
def plan(n,seed,N=200,H=8,K=256,it=5,rounds=3):
    g=torch.Generator().manual_seed(seed)
    x=torch.rand(N,generator=g)*.6-.9; y=x+.1+.3*torch.rand(N,generator=g); s=torch.stack([x,y],-1)
    ys=y+.3+.3*torch.rand(N,generator=g); goal=torch.stack([ys,ys],-1)     # goal: block moved, pusher touching it
    zg=n.enc(render(goal,g))
    for r in range(rounds):
        z0=n.enc(render(s,g)); mu=torch.zeros(N,H); sd=torch.ones(N,H)*.7
        for _ in range(it):
            a=(mu[:,None]+sd[:,None]*torch.randn(N,K,H,generator=g)).clamp(-1,1); z=z0[:,None].expand(-1,K,-1)
            for h in range(H): z=n.f(z,a[...,h])
            i=((z-zg[:,None])**2).sum(-1).topk(25,1,largest=False).indices
            el=torch.gather(a,1,i[...,None].expand(-1,-1,H)); mu=el.mean(1); sd=el.std(1)+.02
        for h in range(H//2 if r<rounds-1 else H): s=step(s,mu[:,h])
    e=(s[:,1]-ys).abs(); return (e<.1).float().mean().item(),e.mean().item()
def evaluate(n,seed):
    S,A,O=rollout(8000,9,50000+seed); C=contact(S); g=torch.Generator().manual_seed(seed)
    with torch.no_grad(): Z=n.enc(O)
    tr=slice(0,4000); te=slice(4000,8000); d=n.d
    z,c=Z[tr].reshape(-1,d),C[tr].reshape(-1); zt,ct=Z[te].reshape(-1,d),C[te].reshape(-1)
    R={"p":ct.mean().item(),"rms":z.var(0).mean().sqrt().item()}
    ev=torch.linalg.eigvalsh(torch.cov(z.T)).clamp(min=0); q=ev/ev.sum(); R["part"]=(1/(q**2).sum()).item()
    W=sum((c==k).float().mean()*torch.cov(z[c==k].T) for k in(0,1))+1e-4*torch.eye(d)
    R["lin"]=[];R["mlp"]=[];R["floor"]=[floor(R["p"],t) if t else 0. for t in TAUS]
    rng=lambda x:torch.randn(x.shape,generator=g)
    for t in TAUS:
        # LDA direction that accounts for the injected noise
        u=torch.linalg.solve(W+(t*R["rms"])**2*torch.eye(d),z[c==1].mean(0)-z[c==0].mean(0)); u/=u.norm()
        m,sd=(z@u).mean(),(z@u).std(); s1,s2=(z@u-m)/sd,(zt@u-m)/sd
        if t==0: R["tv"]=tv1(s2); R["hist"]=[torch.histc(s2[ct==k],60,-4,4).tolist() for k in(0,1)]
        R["lin"].append(hist_bayes(s1+t*rng(s1),c,s2+t*rng(s2),ct))
        R["mlp"].append(probe(z+t*R["rms"]*rng(z),c,zt+t*R["rms"]*rng(zt),ct))
    # random projections: what the regularizer sees
    R["tv_rand"]=float(np.mean([tv1((lambda s:(s-s.mean())/s.std())(zt@F.normalize(torch.randn(d,generator=g),dim=0))) for _ in range(20)]))
    R["ro_err"]=[];R["ro_tau"]=[];zh=Z[:,0]
    for k in range(1,10):
        with torch.no_grad(): zh=n.f(zh,A[:,k-1])
        if k in(1,2,4,6,9):
            R["ro_err"].append(probe(zh[tr],C[tr,k],zh[te],C[te,k])); R["ro_tau"].append((((zh[te]-Z[te,k])**2).mean().sqrt()/R["rms"]).item())
    R["succ"],R["dist"]=plan(n,seed); return R
if __name__=="__main__":
    w=int(sys.argv[1]); jobs=[(r,l,d,s) for s in range(5) for d in(4,16) for r,l in(("sig",.1),("sig",1.),("sig",10.),("vic",1.),("mode",.1),("mode",1.))]
    for j,(r,l,d,s) in enumerate(jobs):
        if j%2!=w: continue
        t=time.time(); n,lp,rg=train(r,l,d,s); R=evaluate(n,s); R.update(reg=r,lam=l,d=d,seed=s,lp=lp,rg=rg)
        open(f"b{w}.jsonl","a").write(json.dumps(R)+"\n")
        print(r,l,d,s,f"p={R['p']:.2f} tv={R['tv']:.2f} tvr={R['tv_rand']:.2f} part={R['part']:.1f}","lin",np.round(R["lin"],3),"mlp",np.round(R["mlp"],3),"fl",np.round(R["floor"],3),"ro",np.round(R["ro_err"],3),np.round(R["ro_tau"],2),"succ",R["succ"],round(time.time()-t),flush=True)
