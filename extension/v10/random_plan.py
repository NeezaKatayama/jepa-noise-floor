"""Post hoc reference for goal coverage using the first proposal without scoring."""
from rgbdata import Task,torch,json,Path
def run():
    env=Task(obs_type='pixels')
    trials=[]
    for j in range(50):
        env.reset(seed=870000+j)
        g=torch.Generator().manual_seed(970000+j)
        best=initial=float(env._get_coverage())
        for k in range(15):
            a=(20+472*torch.rand((64,2),generator=g))[0].numpy()
            for _ in range(4):
                env.hit=False
                _,_,done,trunc,info=env.step(a)
                best=max(best,float(info['coverage']))
                if done or trunc:break
            if done or trunc:break
        trials.append([initial,best,int(info['is_success'])])
    env.close()
    Path('rgb/random.json').write_text(json.dumps(trials)+'\n')
if __name__=='__main__':run()
