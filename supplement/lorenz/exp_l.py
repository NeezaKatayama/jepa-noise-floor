"""World C: Lorenz-63 seen through a nonlinear map. Mode = lobe (sign of x). DSR-style long-term evaluation."""
from run import *
DT=.05
def lor(v): x,y,z=v[...,0],v[...,1],v[...,2]; return torch.stack([10*(y-x),x*(28-z)-y,x*y-8/3*z],-1)
def flow(v,n=10):
    h=DT/n
    for _ in range(n):
        a=lor(v);b=lor(v+h/2*a);c=lor(v+h/2*b);d=lor(v+h*c); v=v+h/6*(a+2*b+2*c+d)
    return v
MU=torch.tensor([0.,0.,23.55]);SD=torch.tensor([7.92,9.01,8.62])
def traj(n,T,seed):
    g=torch.Generator().manual_seed(seed); v=torch.randn(n,3,generator=g)*8+MU
    for _ in range(200): v=flow(v)
    out=[v]
    for _ in range(T): v=flow(v); out.append(v)
    return (torch.stack(out,1)-MU)/SD
torch.manual_seed(4321); W1=torch.randn(3,64)*.6; b1=torch.randn(64)*.5; W2=torch.randn(64,64)/8
def obs(s,g): return torch.tanh(s@W1+b1)@W2+.01*torch.randn(*s.shape[:-1],64,generator=g)
class Net(nn.Module):
    def __init__(s,d): super().__init__(); s.enc=mlp(64,d); s.pred=mlp(d,d)
    def f(s,z): return z+s.pred(z)
def fit(reg,lam,d,H,seed,S,steps=3000,bs=256):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed+999); n=Net(d); O=obs(S,g); T=S.shape[1]
    opt=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    for i in range(steps):
        e=torch.randint(0,len(S),(bs,),generator=g); t=torch.randint(0,T-H,(bs,),generator=g)
        Z=n.enc(O[e[:,None],t[:,None]+torch.arange(H+1)]); z=Z[:,0]; l=0
        for k in range(H): z=n.f(z); l=l+F.mse_loss(z,Z[:,k+1])/H
        zz=Z[:,[0,-1]].reshape(-1,d); r=sigreg(zz,g) if reg=="sig" else vc(zz)
        opt.zero_grad(); (l+lam*r).backward(); nn.utils.clip_grad_norm_(n.parameters(),5.); opt.step(); sch.step()
    return n.eval()
def dstsp(a,b,m=20):                       # KL(true||model) on a 20^3 grid over [-3.5,3.5]^3, Laplace smoothing
    def h(x):
        i=((x.reshape(-1,3).clamp(-3.499,3.499)+3.5)/7*m).long(); c=torch.bincount(i[:,0]*m*m+i[:,1]*m+i[:,2],minlength=m**3).double()+1e-2
        return c/c.sum()
    p,q=h(a),h(b); return (p*(p/q).log()).sum().item()
def dh(a,b):                               # mean Hellinger distance between smoothed power spectra
    def s(x):
        x=x-x.mean(1,keepdim=True); P=(torch.fft.rfft(x,dim=1).abs()**2).mean(0); P=F.avg_pool1d(P.T[None],21,1,10)[0]; return P/(P.sum(-1,keepdim=True)+1e-12)
    p,q=s(a),s(b); return (1-(p*q).sqrt().sum(-1)).clamp(min=0).sqrt().mean().item()
def sw(x): m=x[...,0]>0; return (m[:,1:]!=m[:,:-1]).float().mean().item()
if __name__=="__main__":
    w=int(sys.argv[1]); S=traj(2000,100,1); L1=traj(20,5000,2); L2=traj(20,5000,3)
    if w==0: print("reference true-vs-true Dstsp",dstsp(L1,L2),"DH",dh(L1,L2),"switch rate",sw(L1),sw(L2),"std",S.reshape(-1,3).std(0),flush=True)
    jobs=[(r,l,d,H,s) for s in range(5) for H in(1,10) for d in(4,16) for r,l in(("vic",1.),("sig",1.),("sig",10.))]
    for j,(r,l,d,H,s) in enumerate(jobs):
        if j%2!=w: continue
        t0=time.time(); n=fit(r,l,d,H,s,S); g=torch.Generator().manual_seed(s); X=traj(600,20,900+s); O=obs(X,g); R=dict(reg=r,lam=l,d=d,H=H,seed=s)
        with torch.no_grad(): Z=n.enc(O)
        rms=Z.reshape(-1,d).var(0).mean().sqrt(); a,b=Z[:300].reshape(-1,d),Z[300:].reshape(-1,d); c=(X[...,0]>0).float(); ca,cb=c[:300].reshape(-1),c[300:].reshape(-1); p=cb.mean().item()
        R["floor"]=[floor(p,t) if t else 0. for t in TAUS]; R["mlp"]=[probe(a+t*rms*torch.randn(a.shape,generator=g),ca,b+t*rms*torch.randn(b.shape,generator=g),cb) for t in TAUS]
        with torch.no_grad(): R["one"]=(((n.f(Z[:,:-1])-Z[:,1:])**2).mean().sqrt()/rms).item()
        dec=mlp(d,3); o=torch.optim.Adam(dec.parameters(),2e-3); Zt=n.enc(obs(S[:,::4],g)).detach().reshape(-1,d); St=S[:,::4].reshape(-1,3)
        for i in range(1500): j2=torch.randint(0,len(Zt),(1024,)); q=F.mse_loss(dec(Zt[j2]),St[j2]); o.zero_grad(); q.backward(); o.step()
        R["dec"]=q.item()**.5
        with torch.no_grad():
            z=n.enc(obs(L1[:,0],g)); out=[]
            for k in range(5001): out.append(dec(z)); z=n.f(z).clamp(-50,50)
        Y=torch.nan_to_num(torch.stack(out,1),nan=99.); R["Dstsp"]=dstsp(L1,Y); R["DH"]=dh(L1,Y); R["sw"]=sw(Y[:,500:]); R["amp"]=(Y[:,-500:].std(1).mean()).item(); R["alive"]=(Y[:,-1000:].std(1).mean(-1)>.3).float().mean().item()
        open(f"d{w}.jsonl","a").write(json.dumps(R)+"\n")
        print(r,l,d,"H",H,s,"one %.3f dec %.3f Dstsp %.2f DH %.3f sw %.4f alive %.2f"%(R["one"],R["dec"],R["Dstsp"],R["DH"],R["sw"],R["alive"]),np.round(R["mlp"],3),np.round(R["floor"][5],3),round(time.time()-t0),flush=True)
