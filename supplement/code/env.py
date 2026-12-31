"""1-D pusher/block world with unilateral contact. State (x,y): pusher tip, block face; x<=y."""
import torch
STEP=.12
def step(s,a):
    x=(s[...,0]+STEP*a).clamp(-1,1); y=torch.maximum(s[...,1],x)      # block moves only if pushed
    return torch.stack([x,y],-1)
def contact(s): return (s[...,1]-s[...,0]<1e-6).float()
GRID=torch.linspace(-1.2,1.2,32)
def render(s,g,noise=.02):
    b=lambda c,w:torch.exp(-(c[...,None]-GRID)**2/(2*w*w))
    img=torch.cat([b(s[...,0],.12),b(s[...,1],.12)],-1)
    o=torch.cat([img,contact(s)[...,None]],-1)                        # + binary touch channel
    return o+noise*torch.randn(o.shape,generator=g)
def rollout(n,T,seed):
    g=torch.Generator().manual_seed(seed)
    s=torch.rand(n,2,generator=g)*1.6-.8; s=torch.sort(s,-1).values
    snap=torch.rand(n,generator=g)<.35; s[snap,0]=s[snap,1]           # start some episodes in contact
    push=torch.rand(n,1,generator=g)<.5                              # half the episodes tend to push
    drift=torch.where(push,.2+.6*torch.rand(n,1,generator=g),(torch.rand(n,1,generator=g)*2-1)*.6)
    S=[s];A=[]
    for _ in range(T):
        a=(drift[:,0]+.7*torch.randn(n,generator=g)).clamp(-1,1); A.append(a); s=step(s,a); S.append(s)
    S=torch.stack(S,1);A=torch.stack(A,1)
    return S,A,render(S,g)
if __name__=="__main__":
    S,A,O=rollout(20000,12,0); c=contact(S); print("p(contact) by t",c.mean(0)); print("switch rate",(c[:,1:]!=c[:,:-1]).float().mean(), "block at wall",(S[...,1]>.999).float().mean())
