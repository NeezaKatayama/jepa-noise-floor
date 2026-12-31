import sys,time,torch
from torch import nn
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import mlp,sigreg,vc

def encoder():
    return nn.Sequential(nn.Conv2d(3,12,6,4,1),nn.GELU(),nn.Conv2d(12,24,4,2,1),nn.GELU(),
        nn.Conv2d(24,32,4,2,1),nn.GELU(),nn.Flatten(),nn.Linear(32*6*6,32))

def tag(reg,seed,size,w,n):
    return f'{reg}-{seed}-{size}-{w:g}-{n}'

def run(seed,reg,size,w):
    path=lambda n:Path('weights')/(tag(reg,seed,size,w,n)+'.pt')
    if path(3000).exists():return
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+999)
    projections=torch.Generator().manual_seed(seed+2000)
    enc=encoder()
    pred=mlp(34,32)
    opt=torch.optim.AdamW([*enc.parameters(),*pred.parameters()],lr=.001)
    N=int((ids<140).sum()) if size==140 else len(ids)
    start=time.time()
    for step in range(1,3001):
        idx=torch.randint(0,N,(64,),generator=g)
        z=enc(X[idx].flatten(0,1).float()/255).reshape(-1,2,32)
        p=z[:,0]+pred(torch.cat([z[:,0],A[idx]],1))
        zz=z.flatten(0,1)
        loss=(p-z[:,1]).square().mean()+w*(sigreg(zz,projections) if reg=='sig' else vc(zz))
        opt.zero_grad();loss.backward();opt.step()
        if step in (600,3000) and (w==1 or step==3000):
            assert torch.isfinite(loss)
            torch.save(enc.state_dict(),path(step))
        if step in (100,600,1500,3000):
            print(tag(reg,seed,size,w,step),loss.item(),round(time.time()-start,2),flush=True)
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    X,A,_,ids=torch.load('train.pt',mmap=True,weights_only=True)
    for size,w in [(560,1),(140,1),(560,.1),(560,10)]:
        run(int(sys.argv[1]),sys.argv[2],size,w)
