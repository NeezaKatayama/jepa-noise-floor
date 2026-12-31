from exp_c import train_c,data
from run import probe,TAUS
import torch,numpy as np,sys,json
from pathlib import Path
s=int(sys.argv[1])
model,lp=train_c('sig',100.,16,s)
_,_,C,O=data(16000,1,70000+s)
with torch.no_grad(): z=model.enc(O[:,0])
y=C[:,0]
rms=z.var(0).mean().sqrt()
g=torch.Generator().manual_seed(s)
for t in TAUS[:6]: noisy=z+t*rms*torch.randn(z.shape,generator=g)
def err(x):
    return probe(x[:8000],y[:8000],x[8000:],y[8000:],steps=800)
full=err(noisy)
x=z[:8000].double()
labels=y[:8000]
v,U=torch.linalg.eigh(torch.cov(x.T))
U=U.flip(1)
delta=x[labels==1].mean(0)-x[labels==0].mean(0)
u=delta/delta.norm()
mass=(U.T@u)**2
def remove(a):
    a=a.float()
    return err(noisy-(noisy@a)[:,None]*a)
controls=[remove(a) for a in torch.nn.functional.normalize(torch.randn(8,16,generator=g),dim=1)]
r=dict(seed=s,lp=lp,full=full,energy=mass.tolist(),eigenvalues=v.flip(0).tolist(),drop=remove(u),control=controls,axis=err((noisy@u.float())[:,None]))
for key,basis in [('top',U[:,:3]),('bottom',U[:,-3:])]:
    q=basis.float()
    r[key+'_only']=err(noisy@q)
    r['drop_'+key]=err(noisy-(noisy@q)@q.T)
Path(f'pca{s}.json').write_text(json.dumps(r))
print(s,full,r['drop'],np.mean(controls),r['axis'])
