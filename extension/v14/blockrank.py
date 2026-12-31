"""Post hoc block-only goal score using the same RGB mask features, without the goal pusher."""
from planning import *
def block(d):return d[:,[1,3,4,5,6,7,8,9,10]]
def predict(net,fit,bank):
    _,d,_,_,n=fit
    i,t=torch.nonzero(torch.arange(9)[None,:]+8<=n[:,None]).T
    x=features(net,fit,8)[0]
    y=block(d[i,t+8])
    mu,sd=x.mean(0),x.std(0)+1e-6
    m,s=y.mean(0),y.std(0)+1e-6
    x=(x-mu)/sd;y=(y-m)/s
    torch.manual_seed(0)
    head=mlp(16,9,64)
    opt=torch.optim.Adam(head.parameters(),.003)
    for _ in range(500):
        j=torch.randint(len(x),(256,))
        loss=F.mse_loss(head(x[j]),y[j])
        opt.zero_grad();loss.backward();opt.step()
    enc,f=net
    with torch.no_grad():
        x,d,_,b,a,j,idx,init,cov=bank
        z=enc(x,d)[:,None].expand(-1,16,-1)
        for k in range(8):z=transition(f,z,a[:,:,k//4])
        score=(head((z-mu)/sd)-((block(b)-m)/s)[:,None]).square().mean(2)
        assert torch.isfinite(score).all()
        choice=score.argmin(1)
        return [[int(j[k]),int(idx[k]),int(p),float(cov[k,p])] for k,p in enumerate(choice)]
if __name__=='__main__':
    folder=Path(sys.argv[1]);arm=sys.argv[2]
    bank,fit=[load(folder,k) for k in ['bank','fit']]
    for s in range(5):
        v=predict(restore(folder,arm,s),fit,bank)
        Path(f'runs/block-{arm}-{s}.json').write_text(json.dumps(v)+'\n')
        print(arm,s,sum(q[-1]>.95 for q in v),flush=True)
