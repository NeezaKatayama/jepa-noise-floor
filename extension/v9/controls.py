from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run import torch,nn,F,JEPA,rollout,contact,probe,sigreg
def run(arm,s):
    torch.manual_seed(s)
    g=torch.Generator().manual_seed(s+999)
    S,A,O=rollout(20000,12,s+10)
    Sv,Av,Ov=rollout(12000,9,90000+s)
    yv=contact(Sv)[:,9]
    if arm=='direct':
        net=nn.Sequential(nn.Linear(74,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,1))
        x=torch.cat((O[:,0],A[:,:9]),1); y=contact(S)[:,9]
        mu=x.mean(0);sd=x.std(0)+1e-6;x=(x-mu)/sd
    else:net=JEPA(16)
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=3000)
    for step in range(3000):
        e=torch.randint(0,20000,(512,),generator=g)
        if arm=='direct':
            loss=F.binary_cross_entropy_with_logits(net(x[e])[:,0],y[e])
        else:
            t=torch.randint(0,3,(512,),generator=g)
            ix=t[:,None]+torch.arange(11)
            z=net.enc(O[e[:,None],ix])
            a=A[e[:,None],ix[:,:10]]
            if arm.startswith('observed'):
                inputs=z[:,:10] if arm=='observed' else torch.cat([z[:,:1],z[:,1:10].detach()],1)
                pred=net.f(inputs,a)
            else:
                preds=[];p=z[:,0]
                for k in range(10):
                    if k and arm=="stop":p=p.detach()
                    p=net.f(p,a[:,k]);preds.append(p)
                pred=torch.stack(preds,1)
            loss=F.mse_loss(pred,z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),g)
        opt.zero_grad();loss.backward();opt.step();sch.step()
    net.eval()
    assert torch.isfinite(loss)
    with torch.no_grad():
        if arm=='direct':
            pred=net((torch.cat([Ov[:,0],Av],1)-mu)/sd)[:,0]
            err=((pred[8000:]>0)!=yv[8000:]).double().mean().item()
        else:
            pred=net.enc(Ov[:,0])
            for k in range(9):pred=net.f(pred,Av[:,k])
    if arm!='direct':err=probe(pred[4000:8000],yv[4000:8000],pred[8000:],yv[8000:])
    return dict(seed=s,arm=arm,errors=round(err*4000),n=4000,loss=loss.item(),params=sum(p.numel() for p in net.parameters()))
if __name__=='__main__':
    for job in sys.argv[1:]:
        arm,seed=job.split('-')
        assert arm in ['direct','roll','observed','stop','observedcut']
        path=Path('results')/(job+'.json')
        if path.exists():continue
        start=time.time();r=run(arm,int(seed))
        path.write_text(json.dumps(r,allow_nan=False))
        print(job,r['errors'],round(time.time()-start),flush=True)
