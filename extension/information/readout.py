import sys,csv,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import mlp,F
D=np.load('transfer.npz')
Z,P,A,Y=[torch.from_numpy(D[k]) for k in ('Z','P','A','Y')]
assert len(np.unique(D['I']))==2000
tr,te=slice(400,1200),slice(1200,None)
def predict(x,y,ridge):
    m=x[tr].mean(0);s=x[tr].std(0)+1e-6
    x=(x-m)/s
    if ridge:
        x=torch.cat([x.double(),torch.ones(len(x),1)],1)
        w=torch.where(y[tr]>0,.5/y[tr].sum(),.5/(1-y[tr]).sum()).double()
        mat=x[tr].T*w
        reg=.1*torch.eye(x.shape[1]);reg[-1,-1]=0
        return ((x[te]@torch.linalg.solve(mat@x[tr]+reg,mat@(2*y[tr]-1).double()))>0).numpy()
    torch.manual_seed(0)
    net=mlp(x.shape[1],1,64)
    opt=torch.optim.Adam(net.parameters(),3e-3)
    for _ in range(500):
        j=torch.randint(0,800,(1024,))
        loss=F.binary_cross_entropy_with_logits(net(x[tr][j])[:,0],y[tr][j])
        opt.zero_grad();loss.backward();opt.step()
    return (net(x[te])[:,0]>0).numpy()
if __name__=='__main__':
    with open('lewm.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['horizon','probe','channel','test_positive','rms','error','balanced_error','roll_minus_channel','lo','hi'])
        for k,h in enumerate([1,3]):
            z=Z[:,k+3];p=P[:,k];y=Y[:,k]
            rms=(p[:400]-z[:400]).square().mean().sqrt()
            g=torch.Generator().manual_seed(31000+h)
            u=z+rms*torch.randn(z.shape,generator=g)
            act=A[:,:h+2].flatten(1)
            channels=dict(roll=p,iso=u,clean=z,history=torch.cat([Z[:,:3].flatten(1),act],1),actions=act)
            label=y[te].numpy()
            print('horizon',h,'labels',y[:400].mean(),y[tr].mean(),y[te].mean())
            for kind in ('ridge','mlp'):
                ix=[np.flatnonzero(label==v) for v in (0,1)]
                rng=np.random.default_rng(5000+h)
                samples=[rng.choice(i,(10000,len(i))) for i in ix]
                for key,x in channels.items():
                    err=(predict(x,y,kind=='ridge')!=label).astype(float)
                    if key=='roll':ref=err
                    b=np.mean([err[i].mean() for i in ix])
                    delta=ref-err
                    boot=sum(delta[j].mean(1) for j in samples)/2
                    vals=[label.mean(),float((x[te]-z[te]).square().mean().sqrt()) if key in ['roll','iso','clean'] else 0,err.mean(),b,np.mean([delta[i].mean() for i in ix]),*np.quantile(boot,[.025,.975])]
                    w.writerow([h,kind,key,*vals])
                    print(kind,key,np.round(vals,4))
