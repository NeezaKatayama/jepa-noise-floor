"""RGB observations only. Fixed palette cues plus a trainable spatial encoder."""
from rgbdata import torch,nn,np,Task,sys,Path,mlp,sigreg
import json,time
F=nn.functional
def describe(rgb):
    r,g,b=rgb.float().unbind(1)
    agent=(b-r>85).float()
    block=((b-r>=26)&(b-r<=48)&(g>r)&(b>g)&(r<190)).float()
    masks=torch.stack([agent,block],1)
    maps=F.avg_pool2d(masks,6)
    c=torch.linspace(-1,1,96)
    mass=masks.sum((2,3)).clamp_min(1)
    x=(masks.sum(2)*c).sum(-1)/mass
    y=(masks.sum(3)*c).sum(-1)/mass
    u=(c[None,None,:]-x[:,1,None,None])*6
    v=(c[None,:,None]-y[:,1,None,None])*6
    moments=[(z*block).sum((1,2))/mass[:,1] for z in (u*u,u*v,v*v,u**3,u*u*v,u*v*v,v**3)]
    return maps,torch.cat([x,y,torch.stack(moments,1)],1)
def frames(x):
    return describe(torch.from_numpy(np.stack(x)).permute(0,3,1,2))
def commands(info,rng):
    a=info['block_pose'][:2]+rng.normal(0,50,2) if rng.random()<.7 else rng.uniform(25,487,2)
    return a.clip(20,492)
def collect(folder,split):
    env=Task(obs_type='pixels')
    start,n={'train':(1100000,2400),'fit':(1200000,400),'test':(1300000,400)}[split]
    buf=[]
    for j in range(n):
        seed=start+j
        obs,info=env.reset(seed=seed)
        rng=np.random.default_rng(seed)
        xs=[obs];acts=[];hits=[]
        for k in range(16):
            if k%4==0:a=commands(info,rng)
            env.hit=False
            obs,_,done,trunc,info=env.step(a)
            xs.append(obs);acts.append(a);hits.append(env.hit)
            if done or trunc:break
        length=len(acts)
        m,d=frames(xs+[xs[-1]]*(16-length))
        u=torch.tensor(np.array(acts+[acts[-1]]*(16-length)),dtype=torch.float32)/256-1
        buf.append((m,d,u,torch.tensor(hits+[False]*(16-length)).float(),torch.tensor(length)))
    env.close()
    torch.save(tuple(torch.stack(z) for z in zip(*buf)),folder/(split+'.pt'))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(2,8,3,2,1),nn.GELU(),nn.Conv2d(8,12,3,2,1),nn.GELU(),nn.Flatten(),nn.Linear(192,32),nn.GELU())
        self.out=mlp(43,16,96)
    def forward(self,x,d):return self.out(torch.cat([self.conv(x),d],1))
def transition(f,z,a):return z+f(torch.cat([z,a],-1))
def train(data,mode,s):
    x,d,a,_,n=data
    torch.manual_seed(s)
    enc=Encoder();pred=mlp(18,16)
    opt=torch.optim.AdamW([*enc.parameters(),*pred.parameters()],lr=.001,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=3000)
    g=torch.Generator().manual_seed(999+s)
    proj=torch.Generator().manual_seed(2000+s)
    ok=torch.nonzero(torch.arange(13)[None,:]+4<=n[:,None])
    h=1 if mode=='one' else 4
    for _ in range(3000):
        i,t=ok[torch.randint(len(ok),(64,),generator=g)].T
        shift=torch.randint(4,(64,),generator=g)
        if h==1:t=t+shift
        j=t[:,None]+torch.arange(h+1)
        z=enc(x[i[:,None],j].flatten(0,1),d[i[:,None],j].flatten(0,1)).reshape(64,h+1,16)
        out=[];p=z[:,0]
        for k in range(h):
            p=transition(pred,z[:,k] if mode=='observed' else p,a[i,t+k])
            out.append(p)
        loss=F.mse_loss(torch.stack(out,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),proj)
        opt.zero_grad();loss.backward();opt.step();sch.step()
    assert torch.isfinite(loss)
    return enc.eval(),pred.eval()
def load(folder,split):return torch.load(folder/(split+'.pt'),mmap=True,weights_only=True)
if __name__=='__main__':
    folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True)
    if sys.argv[2]=='data':collect(folder,sys.argv[3])
    else:
        mode=sys.argv[2]
        for s in range(5):
            t=time.time()
            net=train(load(folder,'train'),mode,s)
            torch.save([m.state_dict() for m in net],folder/f'{mode}-{s}.pt')
            print(mode,s,round(time.time()-t),flush=True)
