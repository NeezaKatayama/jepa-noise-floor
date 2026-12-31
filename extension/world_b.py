"""Run from results/. Each process handles one seed at a time."""
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch, env, touch_ablation as touch
from run import probe
from train import train

def errors(n,s):
    S,A,O=env.rollout(12000,9,90000+s)
    with torch.no_grad():
        Z=n.enc(O)
        pred=Z[:,0]
        for k in range(9):
            pred=n.f(pred,A[:,k])
    z=Z[:,9]
    e=pred-z
    y=env.contact(S)
    # independent calibration / probe fitting / test trajectories
    cal=e[:4000]
    g=torch.Generator().manual_seed(80000+s)
    noise=torch.randn(e.shape,generator=g)
    V=torch.cov(cal.T)
    eig,U=torch.linalg.eigh(V)
    delta=z[:4000][y[:4000,9]==1].mean(0)-z[:4000][y[:4000,9]==0].mean(0)
    u=delta/delta.norm()
    gap=S[:,9,1]-S[:,9,0]
    groups=torch.bucketize(gap,torch.tensor([1e-6,.05,.2]))
    scale=torch.stack([cal[groups[:4000]==i].square().mean().sqrt() for i in range(4)])
    # Match overall calibration RMS in expectation. No test labels used to fit scales.
    draws=dict(actual=e,iso=noise*cal.square().mean().sqrt(),
        aniso=(noise*eig.clamp_min(0).sqrt())@U.T+cal.mean(0),
        state=noise*scale[groups,None],
        sampled=cal[torch.randint(4000,(len(e),),generator=g)],zero=e*0)
    a,b=slice(4000,8000),slice(8000,None)
    r={}
    for name,d in draws.items():
        X=z+d
        r[name]=probe(X[a],y[a,9],X[b],y[b,9])
        r[name+'_rms']=d[b].square().mean().sqrt().item()
    eb=e[b]
    def rms(x): return x.square().mean().sqrt().item()
    def share(x): return (torch.linalg.eigvalsh(torch.cov(x.T))[-1]/x.var(0).sum()).item()
    q=eb@u
    return dict(seed=s,**r,top=share(eb),axis_share=(q.square().mean()/eb.square().sum(1).mean()).item(),
        excess=(((q-q.mean())/q.std(unbiased=False))**4).mean().item()-3,
        gap_rms=[rms(eb[groups[b]==i]) for i in range(4)],
        changed=rms(eb[y[b,8]!=y[b,9]]),stable=rms(eb[y[b,8]==y[b,9]]))
for s in map(int,sys.argv[1:]):
    path=Path(f'b-{s}.json')
    if path.exists(): continue
    env.render=touch.original_render
    n,_,_=train('sig',10.,16,s)
    r=errors(n,s)
    if s>=5:
        # reuse the fitted unmasked model
        original=touch.train
        touch.train=lambda *args:(n,None,None)
        r['on10']=touch.measure(s,10.,False)
        touch.train=original
        for w,mask,key in [(1.,False,'on1'),(1.,True,'off1'),(10.,True,'off10')]:
            r[key]=touch.measure(s,w,mask)
    path.write_text(json.dumps(r,allow_nan=False))
    print(s,r['actual'],r['iso'],flush=True)
