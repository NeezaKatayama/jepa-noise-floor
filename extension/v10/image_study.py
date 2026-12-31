"""Small RGB Push-T pilot. Run rgbdata.py first or pass the tensor directory."""
from rgbdata import Task,torch,nn,np,mlp,sigreg,Path,sys
import json,time
F=nn.functional
def pixels(x):
    return F.avg_pool2d(x.float()/255,3)
def load(name,folder):
    x,a,y,ids=torch.load(Path(folder)/(name+'.pt'),weights_only=True,mmap=True)
    if name=='train':x=x[:,0]
    x=torch.cat([pixels(q) for q in x.split(128)])
    return x,a,y,ids
def fit(data,mode,seed):
    x,a,_,ids=data
    torch.manual_seed(seed)
    enc=nn.Sequential(nn.Conv2d(3,16,4,2,1),nn.GELU(),nn.Conv2d(16,24,4,2,1),nn.GELU(),
        nn.Conv2d(24,32,4,2,1),nn.GELU(),nn.Flatten(),nn.Linear(512,32))
    pred=mlp(34,32)
    opt=torch.optim.AdamW([*enc.parameters(),*pred.parameters()],lr=.001)
    g=torch.Generator().manual_seed(999+seed)
    dirs=torch.Generator().manual_seed(2000+seed)
    h=1 if mode=='one' else 4
    ok=torch.where(ids[:-4]==ids[4:])[0]
    for step in range(2000):
        i=ok[torch.randint(0,len(ok),(32,),generator=g)]
        shift=torch.randint(0,4,(32,),generator=g)
        if h==1:i=i+shift
        j=i[:,None]+torch.arange(h+1)
        z=enc(x[j].flatten(0,1)).reshape(-1,h+1,32)
        p=z[:,0];out=[]
        for k in range(h):
            if mode=='observed':p=z[:,k]
            p=p+pred(torch.cat([p,a[j[:,k]]],1))
            out.append(p)
        loss=F.mse_loss(torch.stack(out,1),z[:,1:])+10*sigreg(torch.cat([z[:,0],z[:,-1]]),dirs)
        opt.zero_grad();loss.backward();opt.step()
    assert torch.isfinite(loss)
    return enc.eval(),pred.eval()

@torch.no_grad()
def features(net,data):
    enc,pred=net
    x,a,y,ids=data
    # dev and test contain post-action images, so the next command has index i+1.
    i=torch.where(ids[:-4]==ids[4:])[0]
    p=torch.cat([enc(v) for v in x[i].split(128)])
    for k in range(1,5):p=p+pred(torch.cat([p,a[i+k]],1))
    return p,y[i+4]
def evaluate(net,dev,test):
    x,y=features(net,dev);u,v=features(net,test)
    mu=x.mean(0);sd=x.std(0)+1e-6
    x=(x-mu)/sd;u=(u-mu)/sd
    torch.manual_seed(0)
    m=mlp(32,1,64);o=torch.optim.Adam(m.parameters(),.003)
    for _ in range(500):
        j=torch.randint(0,len(y),(256,))
        l=F.binary_cross_entropy_with_logits(m(x[j])[:,0],y[j])
        o.zero_grad();l.backward();o.step()
    with torch.no_grad():
        logits=m(u)[:,0]
        assert torch.isfinite(logits).all()
        e=((logits>0)!=v).float()
    return dict(n=len(v),positive=int(v.sum()),error=float(e.mean()),balanced=float((e[v==1].mean()+e[v==0].mean())/2))
@torch.no_grad()
def plan(net):
    enc,pred=net
    env=Task(obs_type='pixels')
    def code(x):return enc(pixels(torch.from_numpy(np.stack(x)).permute(0,3,1,2)))
    goals=[]
    for x,y in ((60,60),(60,452),(452,60),(452,452)):
        obs,_=env.reset(seed=111,options={'reset_to_state':[x,y,256,256,np.pi/4]})
        # Set position after rotation to account for the block center of mass.
        env.block.angle=env.goal_pose[2]
        env.block.position=tuple(env.goal_pose[:2])
        obs=env.get_obs()
        assert env._get_coverage()>.95
        goals.append(obs)
    goal=code(goals)
    trials=[]
    for j in range(50):
        obs,_=env.reset(seed=870000+j)
        g=torch.Generator().manual_seed(970000+j)
        best=initial=float(env._get_coverage())
        for k in range(15):
            actions=20+472*torch.rand((64,2),generator=g)
            p=code([obs]).expand(64,-1)
            for _ in range(4):p=p+pred(torch.cat([p,actions/256-1],1))
            cost=(p[:,None]-goal).square().mean(-1).amin(1)
            assert torch.isfinite(cost).all()
            a=actions[cost.argmin()].numpy()
            for _ in range(4):
                env.hit=False
                obs,_,done,trunc,info=env.step(a)
                best=max(best,float(info['coverage']))
                if done or trunc:break
            if done or trunc:break
        trials.append([initial,best,int(info['is_success'])])
    env.close()
    return trials
if __name__=='__main__':
    folder=sys.argv[1] if len(sys.argv)>1 else '.'
    train,dev,test=[load(k,folder) for k in ('train','dev','test')]
    Path('rgb').mkdir(exist_ok=True)
    for s in range(5):
        for mode in ['one','roll','observed']:
            path=Path(f'rgb/{mode}-{s}.json')
            if path.exists():continue
            start=time.time()
            net=fit(train,mode,s)
            r=evaluate(net,dev,test)
            r.update(trials=plan(net),mode=mode,seed=s)
            path.write_text(json.dumps(r,allow_nan=False)+'\n')
            print(mode,s,r['error'],sum(x[2] for x in r['trials']),round(time.time()-start),flush=True)
