from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run import torch,nn,F,JEPA,rollout,contact,probe,sigreg,train,mlp

def fit(arm,s):
    if arm=='one':return train('sig',10.,16,s)[0],None
    torch.manual_seed(s)
    g=torch.Generator().manual_seed(s+999)
    S,A,O=rollout(20000,12,s+10)
    if arm.endswith('Blind'):O[...,64]=0
    y=contact(S)
    net=JEPA(16)
    head=nn.Linear(16,1) if arm in ('supervised','dense9','dense10') else None
    params=list(net.parameters())+([] if head is None else list(head.parameters()))
    opt=torch.optim.AdamW(params,1e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=3000)
    for _ in range(3000):
        e=torch.randint(0,20000,(512,),generator=g)
        if head is not None:
            H=10 if arm=='dense10' else 9
            t=torch.randint(0,3,(512,),generator=g) if H==10 else torch.zeros_like(e)
            p=net.enc(O[e,t]);logits=[]
            for k in range(H):
                p=net.f(p,A[e,t+k])
                logits.append(head(p)[:,0])
            if arm=='supervised':
                loss=F.binary_cross_entropy_with_logits(logits[-1],y[e,9])
            else:
                labels=y[e[:,None],t[:,None]+torch.arange(1,H+1)]
                loss=F.binary_cross_entropy_with_logits(torch.stack(logits,1),labels)
        elif arm=='oneBlind':
            t=torch.randint(0,12,(512,),generator=g)
            z=net.enc(O[e,t]);z1=net.enc(O[e,t+1])
            loss=F.mse_loss(net.f(z,A[e,t]),z1)+10*sigreg(torch.cat([z,z1]),g)
        else:
            t=torch.randint(0,3,(512,),generator=g)
            ix=t[:,None]+torch.arange(11)
            z=net.enc(O[e[:,None],ix])
            a=A[e[:,None],ix[:,:10]]
            preds=[];p=z[:,0]
            for k in range(10):
                p=net.f(p,a[:,k]);preds.append(p)
            loss=F.mse_loss(torch.stack(preds,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),g)
        opt.zero_grad();loss.backward();opt.step();sch.step()
    assert torch.isfinite(loss)
    return net.eval(),head

def readout(x,y):
    torch.manual_seed(0)
    x,y=x[4000:8000],y[4000:8000]
    mu,sd=x.mean(0),x.std(0)+1e-6
    x=(x-mu)/sd
    m=mlp(16,1,64);o=torch.optim.Adam(m.parameters(),3e-3)
    for _ in range(500):
        j=torch.randint(0,4000,(1024,))
        l=F.binary_cross_entropy_with_logits(m(x[j])[:,0],y[j])
        o.zero_grad();l.backward();o.step()
    return lambda p:m((p-mu)/sd)
@torch.no_grad()
def errors(f,x,y):
    out=f(x[8000:])[:,0]
    assert torch.isfinite(out).all()
    return int(((out>0)!=y[8000:]).sum())

def run(arm,s):
    net,head=fit(arm,s)
    r=dict(seed=s,arm=arm)
    for T,seed in [(9,90000+s),(20,190000+s)]:
        S,A,O=rollout(12000,T,seed)
        if arm.endswith('Blind'):O[...,64]=0
        with torch.no_grad():p=net.enc(O[:,0])
        for k in range(T):
            with torch.no_grad():p=net.f(p,A[:,k])
            h=k+1
            if h not in (9,15,20):continue
            y=contact(S[:,h])
            if T==9:
                f=head if head is not None else readout(p,y)
                r['test']=errors(f,p,y)
                if head is None:
                    with torch.no_grad():z=net.enc(O[:,9])
                    rms=(p[:4000]-z[:4000]).square().mean().sqrt()
                    u=z+rms*torch.randn(z.shape,generator=torch.Generator().manual_seed(80000+s))
                    r.update(iso=errors(readout(u,y),u,y),clean=errors(readout(z,y),z,y),rms=float(rms))
            else:
                r['fixed'+str(h)]=errors(f,p,y)
                r['positive'+str(h)]=int(y[8000:].sum())
                if head is None:r['refit'+str(h)]=errors(readout(p,y),p,y)
    return r
if __name__=='__main__':
    arm,s=sys.argv[1],int(sys.argv[2])
    assert arm in ('one','roll','supervised','dense9','dense10','oneBlind','rollBlind') and 0<=s<20
    path=Path('results')/f'{arm}-{s}.json'
    if not path.exists():
        start=time.time();r=run(arm,s)
        path.write_text(json.dumps(r,allow_nan=False)+'\n')
        print(arm,s,r['test'],round(time.time()-start),flush=True)
