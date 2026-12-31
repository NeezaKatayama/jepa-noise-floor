"""Independently reconstruct the action draws and check all three sampling paths."""
import csv,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from env import torch,rollout,step,contact
torch.set_num_threads(1)
def reconstruct(n,T,seed,width):
    g=torch.Generator().manual_seed(seed)
    torch.rand(n,2,generator=g)
    torch.rand(n,generator=g)
    branch=torch.rand(n,1,generator=g)<.5
    positive=.2+.6*torch.rand(n,1,generator=g)
    centered=(2*torch.rand(n,1,generator=g)-1)*width
    mu=torch.where(branch,positive,centered)
    return torch.stack([(mu[:,0]+.7*torch.randn(n,generator=g)).clamp(-1,1) for _ in range(T)],1)
with open('audit.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('split seed episodes horizon n positive positive_if_width_03 action_sha256'.split())
    for split,n,T,offset in [('train',20000,12,10),('original',12000,9,90000),('long',12000,20,190000)]:
        for s in range(20):
            states,a,_=rollout(n,T,offset+s)
            assert torch.equal(a,reconstruct(n,T,offset+s,.6))
            alt=reconstruct(n,T,offset+s,.3)
            assert not torch.equal(a,alt)
            st=states[:,0]
            idx=slice(0,None) if split=='train' else slice(8000,None)
            for h in range(1,T+1):
                st=step(st,alt[:,h-1])
                if h in [9,15,20] or h==T:
                    w.writerow([split,s,n,h,len(st[idx]),int(contact(states[idx,h]).sum()),int(contact(st[idx]).sum()),hashlib.sha256(a.numpy().tobytes()).hexdigest()])
