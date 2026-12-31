"""Native control and an independent bank of reachable image goals."""
from vision import *
def pose(e):return np.r_[e.block.position,e.block.angle]
def build(folder):
    e=Task(obs_type='pixels')
    bank=[]
    for j in range(200):
        seed=1400000+j
        rng=np.random.default_rng(seed)
        x,info=e.reset(seed=seed)
        initial=pose(e)
        # All candidate targets are sampled before control, using the initial pose only.
        a=np.stack([commands(info,rng) for i in range(32)]).reshape(16,2,2)
        imgs=[];poses=[]
        for pair in a:
            e.reset(seed=seed)
            for u in pair.repeat(4,0):
                e.hit=False
                y,_,done,_,_=e.step(u)
                # Fixed-length counterfactuals here ignore native termination.
            imgs.append(y);poses.append(pose(e))
        e.reset(seed=seed)
        cov=[]
        for target in poses:
            e.goal_pose=target
            cov.append(e._get_coverage())
        opts=np.where(np.array(cov)<.5)[0]
        if len(opts)==0:continue
        idx=int(rng.choice(opts))
        e.goal_pose=poses[idx]
        overlaps=[]
        for state in poses:
            e.block.angle=float(state[2])
            e.block.position=tuple(state[:2])
            overlaps.append(e._get_coverage())
        assert overlaps[idx]>.999
        bank.append((j,x,imgs[idx],idx,a,cov[idx],overlaps))
    e.close()
    j,x,y,idx,a,cov,overlap=zip(*bank)
    torch.save((*frames(x),*frames(y),torch.tensor(np.array(a),dtype=torch.float32)/256-1,
                torch.tensor(j),torch.tensor(idx),torch.tensor(cov),torch.tensor(overlap)),folder/'bank.pt')
    print('eligible',len(bank),flush=True)
def restore(folder,mode,s):
    enc=Encoder();pred=mlp(18,16)
    weights=torch.load(folder/f'{mode}-{s}.pt',weights_only=True)
    enc.load_state_dict(weights[0]);pred.load_state_dict(weights[1])
    return enc.eval(),pred.eval()
@torch.no_grad()
def rank(net,bank):
    enc,f=net
    x,d,g,b,a,j,idx,init,cov=bank
    z=enc(x,d)[:,None].expand(-1,16,-1)
    for t in range(8):z=transition(f,z,a[:,:,t//4])
    dist=(z-enc(g,b)[:,None]).square().mean(2)
    assert torch.isfinite(dist).all()
    pick=dist.argmin(1)
    return [[int(j[i]),int(idx[i]),int(k),float(init[i]),float(cov[i,k]),float((cov[i]>.95).float().mean())] for i,k in enumerate(pick)]
@torch.no_grad()
def native(net):
    env=Task(obs_type='pixels')
    if net:
        enc,f=net
        goals=[]
        for x,y in ((60,60),(60,452),(452,60),(452,452)):
            env.reset(seed=111,options={'reset_to_state':[x,y,256,256,np.pi/4]})
            env.block.angle=env.goal_pose[2]
            env.block.position=tuple(env.goal_pose[:2])
            assert env._get_coverage()>.95
            goals.append(env.get_obs())
        goal=enc(*frames(goals))
    trials=[]
    for j in range(50):
        x,_=env.reset(seed=1500000+j)
        best=initial=float(env._get_coverage())
        for k in range(15):
            g=torch.Generator().manual_seed(1600000+15*j+k)
            a=torch.rand((64,2,2),generator=g)*472+20
            target=a[0,0]
            if net:
                start=enc(*frames([x])).expand(64,-1)
                for it in range(3):
                    z=start
                    for t in range(8):z=transition(f,z,a[:,t//4]/256-1)
                    dist=(z[:,None]-goal).square().mean(2).amin(1)
                    assert torch.isfinite(dist).all()
                    elite=a[dist.topk(8,largest=False).indices]
                    target=elite[0,0]
                    if it<2:
                        more=elite.mean(0)+elite.std(0).clamp_min(12)*torch.randn(56,2,2,generator=g)
                        a=torch.cat([elite,more.clamp(20,492)])
            for _ in range(4):
                env.hit=False
                x,_,done,trunc,info=env.step(target.numpy())
                best=max(best,float(info['coverage']))
                if done or trunc:break
            if done or trunc:break
        trials.append([initial,best,int(info['is_success'])])
    env.close()
    return trials
@torch.no_grad()
def features(net,data,h):
    enc,f=net
    x,d,a,y,n=data
    i,t=torch.nonzero(torch.arange(17-h)[None,:]+h<=n[:,None]).T
    z=torch.cat([enc(x[j,u],d[j,u]) for j,u in zip(i.split(256),t.split(256))])
    for k in range(h):z=transition(f,z,a[i,t+k])
    return z,y[i,t+h-1],i
def contact_score(net,fit,test,h):
    x,y,_=features(net,fit,h);u,v,ids=features(net,test,h)
    mu=x.mean(0);sd=x.std(0)+1e-6
    x=(x-mu)/sd;u=(u-mu)/sd
    torch.manual_seed(0)
    m=mlp(16,1,64);o=torch.optim.Adam(m.parameters(),.003)
    for _ in range(500):
        j=torch.randint(0,len(y),(256,))
        l=F.binary_cross_entropy_with_logits(m(x[j])[:,0],y[j])
        o.zero_grad();l.backward();o.step()
    with torch.no_grad():
        logits=m(u)[:,0]
        assert torch.isfinite(logits).all()
        e=((logits>0)!=v).float()
    return dict(n=len(v),positive=int(v.sum()),errors=int(e.sum()),balanced=float((e[v==1].mean()+e[v==0].mean())/2),
                by_episode=torch.bincount(ids,weights=e,minlength=400).int().tolist())
if __name__=='__main__':
    folder=Path(sys.argv[1]);mode=sys.argv[2]
    Path('runs').mkdir(exist_ok=True)
    if mode=='bank':
        build(folder)
        Path('runs/random.json').write_text(json.dumps(native(None))+'\n')
    else:
        bank,fit,test=[load(folder,k) for k in ['bank','fit','test']]
        for s in range(5):
            out=Path(f'runs/{mode}-{s}.json')
            if out.exists():continue
            net=restore(folder,mode,s)
            scores={str(h):contact_score(net,fit,test,h) for h in [4,8]}
            scores.update(rank=rank(net,bank),native=native(net),mode=mode,seed=s)
            out.write_text(json.dumps(scores,allow_nan=False)+'\n')
            print(mode,s,scores['8']['errors'],sum(r[2] for r in scores['native']),flush=True)
