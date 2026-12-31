"""Test-only channel exchange before mask extraction. No fitting on altered frames."""
from evaluate14 import (Path,sys,np,torch,Task,pixels,ORIGINS,load,mask_load,mask_restore,
                        encoded,refit,score,fit_score,forecast,windows,write)
from vision import commands,frames


def prepare(folder,group,masks):
    policy = 'mix' if group=='mask' else 'open'
    x,a,y,n,_ = load(folder,policy,'test')
    m,d,_,_,_ = mask_load(masks,'test' if policy=='mix' else 'masks-test')
    env = Task(obs_type='pixels')
    mm,dd = [],[]
    for j in range(400):
        seed = 1300000+j
        rng = np.random.default_rng(seed)
        u = np.random.default_rng(5000000+seed).uniform(20,492,(4,2))
        image,info = env.reset(seed=seed)
        seq = [image.copy()]
        for t in range(16):
            if t%4==0:
                action = commands(info,rng) if policy=='mix' else u[t//4]
            env.hit = False
            image,_,_,_,info = env.step(action)
            assert bool(y[j,t])==env.hit
            seq.append(image.copy())
        v,b = frames(seq)
        assert torch.equal(pixels(seq),x[j]) and torch.equal(v,m[j]) and torch.equal(b,d[j])
        v,b = frames([q[:,:,[2,1,0]] for q in seq])
        mm.append(v)
        dd.append(b)
    env.close()
    changed = torch.stack(mm)
    torch.save((changed,torch.stack(dd),a,y,n),folder/f'{group}-swap.pt')
    # The nine forecast origins per test episode are the only frames used at test time.
    def empty(q):
        return (q[:,:9].sum((-1,-2))==0).sum((0,1)).tolist()
    write('empty-'+group,dict(normal=empty(m),swapped=empty(changed)))


def run(folder,group,masks,seed):
    policy = 'mix' if group=='mask' else 'open'
    data = [load(folder,policy,k) for k in ['train','fit','test']]
    aux = [mask_load(masks,k if policy=='mix' else 'masks-'+k) for k in ['train','fit','test']]
    altered = mask_load(folder,group+'-swap')
    wf,wt = windows(data[1]),windows(data[2])
    valid = torch.nonzero(torch.arange(13)[None,:]+4<=data[0][3][:,None])
    for arm in ORIGINS:
        enc,_ = mask_restore(Path('weights'),arm,seed) if policy=='mix' else mask_restore(folder,'maskopen-'+arm,seed)
        z,x,u = [encoded(enc,d,h) for d,h in zip(data,aux)]
        f = refit((z,data[0][1],valid),'observed',seed)
        head = fit_score(forecast(x,f,wf),wf[3])
        observed = score(head(forecast(u,f,wt)),wt)
        import json
        ref = json.loads(Path(f'pixel/forecast-{group}-{arm}-{seed}.json').read_text())
        assert observed==ref['refit']
        v = encoded(enc,data[2],altered)
        write(f'swap-{group}-{arm}-{seed}',score(head(forecast(v,f,wt)),wt))
        print(group,arm,seed,'matched',flush=True)


if __name__=='__main__':
    folder,group,masks = Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    for part in sys.argv[4:]:
        if part=='prepare':
            prepare(folder,group,masks)
        else:
            run(folder,group,masks,int(part))
