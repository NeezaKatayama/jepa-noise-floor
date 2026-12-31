"""Post hoc diagnostic. Rank using only the pusher location visible in the goal."""
import torch,csv,sys
from pathlib import Path
x,d,g,b,a,j,idx,init,cov=torch.load(Path(sys.argv[1])/'bank.pt',weights_only=True)
p=(a[:,:,1]-b[:,None,[0,2]]).square().sum(-1).argmin(1)
arr=cov[torch.arange(len(j)),p]
print(len(j),(arr>.95).float().mean().item(),(p==idx).float().mean().item(),arr.mean().item())
with open('shortcut.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['start','target','choice','coverage'])
    w.writerows(zip(j.tolist(),idx.tolist(),p.tolist(),arr.tolist()))
