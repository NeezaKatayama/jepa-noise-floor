"""Sanity check the forward paths and gradients of the actual training loop."""
import experiment as m
import torch
from unittest.mock import patch
torch.manual_seed(166)
S=torch.randn(16,21,3)
def check(arm,h):
    m.arm=arm
    outs=[];ins=[]
    call=m.Net.f
    def capture(net,z):
        ins.append(z.requires_grad)
        w=call(net,z)
        outs.append(w.detach().clone())
        return w
    with patch.object(m.Net,'f',capture):
        net=m.fit('sig',1,16,h,0,S,steps=1,bs=12)
    return torch.stack(outs),torch.cat([p.grad.flatten() for p in net.pred.parameters()]),ins
for a,b in [('roll','roll_stop'),('clean','clean_stop')]:
    for h in [1,10]:
        x,g,ins=check(a,h);y,k,inp=check(b,h)
        assert torch.equal(x,y)
        assert ins==[True]*h and inp==[True]+[False]*(h-1)
        if h==1: assert torch.equal(g,k)
        if h==10 and a=='roll':assert not torch.equal(g,k)
        print(a,b,h,'identical forward outputs',float((g-k).norm()))
x=check('clean_stop',10)[0];y=check('roll_stop',10)[0]
assert torch.equal(x[0],y[0]) and not torch.equal(x[1],y[1])
print('Input intervention verified')
