"""Sanity tests for forward values, intermediate gradients, scaling and Jacobians."""
import torch
from fit19 import inputs,mlp,transition,ORIGINS
from evaluate19 import jacobian
torch.manual_seed(91)
kinds={}
for mode in ORIGINS:
    z=torch.tensor([[.25,.50,.75,1.,1.25]],dtype=torch.double,requires_grad=True)
    p=z[:,0]
    traj=[]
    for k in range(4):
        # An affine toy transition has an exact factor of two on every connected arc.
        u=inputs(mode,k,z,p)
        p=2*u+.125
        traj.append(p)
    g=torch.autograd.grad(torch.stack(traj).sum(),z,retain_graph=True)[0][0]
    # All targets still have nonzero gradients when they are used as targets.
    target=torch.autograd.grad(z[:,1:].sum(),z)[0][0]
    assert target.tolist()==[0,1,1,1,1]
    kinds[mode]=(torch.stack(traj).detach().flatten().tolist(),g.tolist())
for mode,expected in {"obs":[2,2,2,2,0],"obs_cut":[2,0,0,0,0],
                      "roll_cut":[2,0,0,0,0],"roll":[30,0,0,0,0]}.items():
    assert kinds[mode][1]==expected
assert kinds["obs"][0]==kinds["obs_cut"][0]
assert kinds["roll"][0]==kinds["roll_cut"][0]
assert kinds["obs_cut"][0]!=kinds["roll_cut"][0]
f=mlp(18,16).double().eval()
v=torch.randn(4,16,dtype=torch.double)
a=torch.randn(4,2,dtype=torch.double)
W=torch.diag(torch.linspace(.2,4.,16,dtype=torch.double))
R=torch.linalg.inv(W)
raw,white=jacobian(f,v,a,W,R)
for j,(p,u) in enumerate(zip(v,a)):
    eye=torch.eye(16,dtype=torch.double)
    def value(x):
        return transition(f,x,u.expand(16,-1))
    eps=1e-5
    jac=((value(p+eps*eye)-value(p-eps*eye))/(2*eps)).T
    for M,d in ((jac,raw[j]),(W@jac@R,white[j])):
        torch.testing.assert_close(d,torch.linalg.matrix_norm(M,ord=2),atol=1e-8,rtol=1e-8)
print("Input gradient paths and raw/whitened local singular values verified.")
