"""Paired World B ablation. Run beside run.py using the original dependencies."""
import sys, json, time
import torch
import env
from train import train
from run import probe, TAUS

original_render = env.render
def masked_render(s, g, noise=.02):
    obs = original_render(s, g, noise)
    obs[..., -1] = 0
    return obs

def measure(seed, lam, mask):
    env.render = masked_render if mask else original_render
    model, _, _ = train("sig", lam, 16, seed)
    S, _, O = env.rollout(8000, 9, 50000+seed)
    with torch.no_grad():
        Z = model.enc(O).reshape(-1,16)
    z, zt = Z.chunk(2)
    c, ct = env.contact(S).reshape(-1).chunk(2)
    scale = z.var(0).mean().sqrt().item()
    g = torch.Generator().manual_seed(seed)
    # Match the projection and latent noise draws in run.evaluate through tau=.5.
    for tau in TAUS:
        for sample in (c,ct):
            torch.randn(sample.shape, generator=g)
        x = z + tau*scale*torch.randn(z.shape,generator=g)
        xt = zt + tau*scale*torch.randn(zt.shape,generator=g)
        if tau == .5:
            return probe(x,c,xt,ct)
if __name__ == '__main__':
    for seed in range(5):
        for lam in (1.,10.):
            for mask in (True,False):
                if len(sys.argv)>1 and (seed*2+int(lam==10))%int(sys.argv[2])!=int(sys.argv[1]): continue
                t=time.time()
                err=measure(seed,lam,mask)
                print(json.dumps(dict(seed=seed,lam=lam,masked=mask,error=err,seconds=round(time.time()-t,2))),flush=True)
