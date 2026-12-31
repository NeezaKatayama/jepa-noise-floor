"""Exp C: a world whose state fills R^4 (so a Gaussian latent is reachable) vs surplus latent dimensions."""
import run; from run import *
DS=4;SG=1/3
torch.manual_seed(1234); W1=torch.randn(DS,64)*1.0; b1=torch.randn(64)*.5; W2=torch.randn(64,64)/8
def obs(s,g): return torch.tanh(s@W1*.6+b1)@W2+.01*torch.randn(*s.shape[:-1],64,generator=g)
def data(n,T,seed):
    g=torch.Generator().manual_seed(seed); r=lambda *k:torch.randn(*k,generator=g)
    m=(torch.rand(n,generator=g)<.5).float()*2-1; u=r(n); o=r(n,DS-1); S=[];A=[];C=[]
    for t in range(T+1):
        S.append(torch.cat([(m+SG*u)[:,None],o],-1)); C.append((m>0).float())
        a=torch.where(torch.rand(n,generator=g)<.2,-1.,1.); A.append(a)          # a=-1 flips the mode
        m=m*a; u=.95*u+(1-.95**2)**.5*r(n); o=.95*o+(1-.95**2)**.5*r(n,DS-1)
    S=torch.stack(S,1); return S,torch.stack(A[:-1],1),torch.stack(C,1),obs(S,g)
def train_c(reg,lam,d,seed,steps=3000,bs=512):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed+999); S,A,C,O=data(20000,6,seed+10)
    n=JEPA(d); n.enc=mlp(64,d); opt=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    for i in range(steps):
        e=torch.randint(0,20000,(bs,),generator=g); t=torch.randint(0,6,(bs,),generator=g)
        z=n.enc(O[e,t]);z1=n.enc(O[e,t+1]); lp=F.mse_loss(n.f(z,A[e,t]),z1); Z=torch.cat([z,z1]); c=torch.cat([C[e,t],C[e,t+1]])
        r=sigreg(Z,g) if reg=="sig" else vc(Z) if reg=="vic" else modesig(Z,c,g)
        opt.zero_grad(); (lp+lam*r).backward(); opt.step(); sch.step()
    return n.eval(),lp.item()
if __name__=="__main__":
    w=int(sys.argv[1]); jobs=[(r,l,d,s) for s in range(5) for d in(4,16) for r,l in(("sig",.1),("sig",1.),("sig",10.),("sig",100.),("vic",1.),("mode",1.))]
    for j,(r,l,d,s) in enumerate(jobs):
        if j%2!=w: continue
        n,lp=train_c(r,l,d,s); S,A,C,O=data(16000,1,70000+s); g=torch.Generator().manual_seed(s)
        with torch.no_grad(): Z=n.enc(O[:,0])
        c=C[:,0]; rms=Z.var(0).mean().sqrt(); a,b=slice(0,8000),slice(8000,None); R=dict(reg=r,lam=l,d=d,seed=s,lp=lp,rms=rms.item(),mlp=[],floor=[floor(.5,t) if t else 0. for t in TAUS])
        for t in TAUS:
            N=t*rms*torch.randn(Z.shape,generator=g); R["mlp"].append(probe(Z[a]+N[a],c[a],Z[b]+N[b],c[b],steps=800))
        R["tv_rand"]=float(np.mean([tv1((lambda q:(q-q.mean())/q.std())(Z@F.normalize(torch.randn(d,generator=g),dim=0))) for _ in range(40)]))
        ev=torch.linalg.eigvalsh(torch.cov(Z.T)).clamp(min=0); q=ev/ev.sum(); R["part"]=(1/(q**2).sum()).item()
        open(f"c{w}.jsonl","a").write(json.dumps(R)+"\n"); print(r,l,d,s,"tvr",round(R["tv_rand"],3),"part",round(R["part"],1),np.round(R["mlp"],3),np.round(R["floor"],3),flush=True)
