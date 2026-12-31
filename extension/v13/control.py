"""Post hoc contact selection and a planning score insensitive to goal pusher position."""
from blockrank import block
from planning import *
def fitheads(net,fit):
    _,d,_,_,n=fit
    i,t=torch.nonzero(torch.arange(9)[None,:]+8<=n[:,None]).T
    x,y,_=features(net,fit,8)
    mu,sd=x.mean(0),x.std(0)+1e-6
    q=block(d[i,t+8])
    m,s=q.mean(0),q.std(0)+1e-6
    x=(x-mu)/sd
    def train(target,loss):
        torch.manual_seed(0)
        model=mlp(16,target.shape[1],64)
        opt=torch.optim.Adam(model.parameters(),.003)
        for _ in range(500):
            j=torch.randint(len(x),(256,))
            err=loss(model(x[j]),target[j])
            opt.zero_grad();err.backward();opt.step()
        return model.eval()
    shape=train((q-m)/s,F.mse_loss)
    head=train(y[:,None],F.binary_cross_entropy_with_logits)
    return lambda z:head((z-mu)/sd).squeeze(-1),lambda z:shape((z-mu)/sd),lambda b:(block(b)-m)/s

def bank(folder):
    e=Task(obs_type='pixels')
    xs=[];hits=[]
    actions=20+472*torch.rand(200,16,2,2,generator=torch.Generator().manual_seed(2111000))
    for j in range(200):
        row=[]
        for k,pair in enumerate(actions[j].numpy()):
            x,_=e.reset(seed=2100000+j)
            if k==0:xs.append(x)
            for a in pair.repeat(4,0):
                e.hit=False
                e.step(a)
            row.append(e.hit)
        hits.append(row)
    e.close()
    torch.save((*frames(xs),actions/256-1,torch.tensor(hits)),folder/'contact.pt')
    Path('runs/contact-outcomes.json').write_text(json.dumps(hits)+'\n')
@torch.no_grad()
def test(net,heads,data):
    enc,f=net;contact,shape,scale=heads
    x,d,a,_=data
    z=enc(x,d)[:,None].expand(-1,16,-1)
    for h in range(8):z=transition(f,z,a[:,:,h//4])
    score=contact(z)
    assert torch.isfinite(score).all()
    picks=score.argmax(1).tolist()
    env=Task(obs_type='pixels')
    env.reset(seed=111,options={'reset_to_state':[60,60,256,256,np.pi/4]})
    env.block.angle=env.goal_pose[2];env.block.position=tuple(env.goal_pose[:2])
    assert env._get_coverage()>.95
    goal=scale(frames([env.get_obs()])[1])
    trials=[]
    for j in range(50):
        obs,_=env.reset(seed=2200000+j)
        best=initial=float(env._get_coverage())
        for k in range(15):
            g=torch.Generator().manual_seed(2300000+15*j+k)
            u=torch.rand((64,2,2),generator=g)*472+20
            start=enc(*frames([obs])).expand(64,-1)
            for it in range(3):
                z=start
                for h in range(8):z=transition(f,z,u[:,h//4]/256-1)
                cost=(shape(z)-goal).square().mean(1)-.5*contact(z).sigmoid()
                assert torch.isfinite(cost).all()
                elite=u[cost.topk(8,largest=False).indices]
                target=elite[0,0]
                if it<2:
                    more=elite.mean(0)+elite.std(0).clamp_min(12)*torch.randn(56,2,2,generator=g)
                    u=torch.cat([elite,more.clamp(20,492)])
            for _ in range(4):
                env.hit=False
                obs,_,done,trunc,info=env.step(target.numpy())
                best=max(best,float(info['coverage']))
                if done or trunc:break
            if done or trunc:break
        trials.append([initial,best,int(info['is_success'])])
    env.close()
    return dict(picks=picks,native=trials)
if __name__=='__main__':
    folder=Path(sys.argv[1]);mode=sys.argv[2]
    if mode=='bank':bank(folder)
    else:
        data=load(folder,'contact');fit=load(folder,'fit')
        for s in range(5):
            net=restore(folder,mode,s)
            r=test(net,fitheads(net,fit),data)
            Path(f'runs/ctrl-{mode}-{s}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
            print(mode,s,sum(t[2] for t in r['native']),flush=True)
