from estimate import *
# Midpoint grids aligned across the two coordinates. The positive touch
# component approximates the narrow contact strip as snapped.
def integrate(o,a,h,r):
    touch=o[:,64]>.5
    cx,cy=locate(o[:,:32]),locate(o[:,32:64])
    mid=(cx+cy)/2
    def density(obs,c):
        idx=torch.floor((c.double()+.8)/h)[:,None]+torch.arange(-r,r+1)
        pos=-.8+(idx+.5)*h
        mu=torch.exp(-.5*((pos[:,:,None]-env.GRID.double())/.12)**2)
        log=-.5*((mu-obs[:,None,:].double())/.02).square().sum(-1)
        log[pos.abs()>.8]=-torch.inf
        return pos,log
    x,lx=density(o[:,:32],torch.where(touch,mid,cx))
    y,ly=density(o[:,32:64],torch.where(touch,mid,cy))
    # For every initial x, final contact needs x9 to reach both y0 and all earlier x.
    z=x.float();peak=z
    for u in a.T:
        z=(z+.12*u[:,None]).clamp(-1,1);peak=torch.maximum(peak,z)
    ok=(peak-z<1e-6)
    diag=torch.softmax(lx+ly+(x+.8).clamp_min(1e-16).log(),1)
    qdiag=(diag*ok).sum(1)
    # joint prior constant on ordered triangle. Integrate y conditional on x.
    wx,wy=lx.softmax(1),ly.softmax(1)
    tail=wy.flip(1).cumsum(1).flip(1)
    tail=torch.cat([tail,torch.zeros(len(o),1)],1)
    def above(b):
        j=torch.searchsorted(y,b.contiguous(),right=True)
        return tail.gather(1,j)
    lower=above(x)
    mass=lower-above(z.double()+1e-6)
    den=(wx*lower).sum(1)
    p=(wx*ok*mass.clamp_min(0)).sum(1)/den.clamp_min(1e-300)
    q=torch.where(touch,qdiag,p)
    assert (den[~touch]>0).all() and torch.isfinite(q).all()
    return q.clamp(0,1)
with open('posterior.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['seed','physics','coarse','fine','decision_disagreements','coarse_risk','fine_risk'])
    for i in range(20):
        S,A,O=env.rollout(12000,9,90000+i)
        o,a=O[8000:,0],A[8000:]
        y=env.contact(S[8000:,9])
        def score(x):return ((x>.5)!=y).double().mean().item()
        def risk(q):return torch.minimum(q,1-q).mean().item()
        def grid(h,r):return torch.cat([integrate(v,u,h,r) for v,u in zip(o.split(250),a.split(250))])
        q=grid(.0005,50);p=grid(.00025,100)
        w.writerow([i,score(classify(o,a)),score(q),score(p),int(((p>.5)!=(q>.5)).sum()),risk(q),risk(p)])
        f.flush()
