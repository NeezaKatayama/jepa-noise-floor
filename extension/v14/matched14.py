"""Privileged score substitution under the RGB coverage planner's search protocol."""
import json
import sys
from pathlib import Path
import torch
from privileged14 import Task, snapshot, objective


def solve(index):
    env = Task(obs_type='pixels')
    env.reset(seed=1500000+index)
    coverage = [float(env._get_coverage())]
    actions = []
    for k in range(15):
        g = torch.Generator().manual_seed(1600000+15*index+k)
        a = torch.rand((64,2,2),generator=g)*472+20
        state = snapshot(env)
        for it in range(3):
            dist = -torch.tensor([objective(state,pair) for pair in a.tolist()])
            assert torch.isfinite(dist).all()
            elite = a[dist.topk(8,largest=False).indices]
            target = elite[0,0]
            if it<2:
                more = elite.mean(0)+elite.std(0).clamp_min(12)*torch.randn(56,2,2,generator=g)
                a = torch.cat([elite,more.clamp(20,492)])
        for _ in range(4):
            _,_,done,trunc,info = env.step(target.numpy())
            actions.append(target.tolist())
            coverage.append(float(info['coverage']))
            if done or trunc:
                break
        if done or trunc:
            break
    env.close()
    return dict(index=index,coverage=coverage,actions=actions,success=bool(info['is_success']))


if __name__=='__main__':
    for index in map(int,sys.argv[1:]):
        result = solve(index)
        print(index,round(max(result['coverage']),4),result['success'],flush=True)
        Path(f'pixel/matched-{index}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
