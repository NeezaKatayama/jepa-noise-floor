"""Use the v6 readouts, refitting on the expert split and resampling initial states."""
import numpy as np,torch,csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import mlp,F
D=np.load('expert.npz')
Z,P,A,Y=[torch.from_numpy(D[k]) for k in ('Z','P','A','Y')]
cal,tr,te=[np.flatnonzero(D['S']==k) for k in range(3)]
assert len(np.unique(D['I']))==len(Z)
assert sum(len(np.unique(D['G'][j])) for j in (cal,tr,te))==len(np.unique(D['G']))
print('sizes',len(cal),len(tr),len(te),'valid',D['valid'],D['mean'],D['sd'],'max',D['D'].max(0))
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
        j=torch.randint(0,len(tr),(1024,))
        loss=F.binary_cross_entropy_with_logits(net(x[tr][j])[:,0],y[tr][j])
        opt.zero_grad();loss.backward();opt.step()
    return (net(x[te])[:,0]>0).numpy()

def evaluate(output='expert.csv'):
    groups,index=np.unique(D['G'][te],return_inverse=True)
    with open(output,'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('horizon probe channel test_positive cal_rms rms error balanced_error roll_minus_channel lo hi'.split())
        for k,h in enumerate([1,3]):
            z,p,y=Z[:,k+3],P[:,k],Y[:,k]
            rms=(p[cal]-z[cal]).square().mean().sqrt()
            u=z+rms*torch.randn(z.shape,generator=torch.Generator().manual_seed(31000+h))
            act=A[:,:h+2].flatten(1)
            channels=dict(roll=p,iso=u,clean=z,history=torch.cat([Z[:,:3].flatten(1),act],1),actions=act)
            label=y[te].numpy()
            rng=np.random.default_rng(5000+h)
            counts=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),10000)
            def totals(x):
                return np.stack([np.bincount(index,weights=x*(label==v),minlength=len(groups)) for v in (0,1)],1).astype(np.int64)
            n=totals(np.ones(len(label)))
            assert (counts@n>0).all()
            for kind in ('ridge','mlp'):
                for key,x in channels.items():
                    err=(predict(x,y,kind=='ridge')!=label).astype(float)
                    if key=='roll':ref=err
                    b=(totals(err).sum(0)/n.sum(0)).mean()
                    delta=totals(ref-err)
                    boot=((counts@delta)/(counts@n)).mean(1)
                    test=float((x[te]-z[te]).square().mean().sqrt()) if key in ('roll','iso','clean') else ''
                    vals=[label.mean(),float(rms),test,err.mean(),b,(delta.sum(0)/n.sum(0)).mean(),*np.quantile(boot,[.025,.975])]
                    w.writerow([h,kind,key,*vals])
                    if key in ('roll','iso'):print(h,kind,key,np.round(vals,5),flush=True)
if __name__=='__main__':evaluate()
