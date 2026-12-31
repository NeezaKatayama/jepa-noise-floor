"""Replay executed reference actions in a fresh gym environment, including termination."""
import json
from pathlib import Path
import numpy as np
from rgbdata import Task


def replay(kind):
    random = json.loads(Path('runs/random.json').read_text())
    env = Task(obs_type='pixels')
    successes, peaks = [], []
    for j in range(50):
        trace = json.loads(Path(f'pixel/{kind}-{j}.json').read_text())
        assert trace['index']==j
        env.reset(seed=1500000+j)
        values = [float(env._get_coverage())]
        assert abs(values[0]-random[j][0])<1e-10
        assert 1<=len(trace['actions'])<=60
        done = False
        for k,target in enumerate(trace['actions']):
            assert not done and np.all((20<=np.array(target)) & (np.array(target)<=492))
            if k%4: assert target==trace['actions'][k-1]
            _,_,done,trunc,info = env.step(np.asarray(target,dtype=np.float32 if kind=='matched' else np.float64))
            assert not trunc
            values.append(float(info['coverage']))
        assert np.allclose(values,trace['coverage'],rtol=0,atol=1e-10)
        assert bool(done)==trace['success']==(max(values[1:])>.95)
        assert done or len(values)==61
        peaks.append(max(values))
        successes.append(int(done))
    env.close()
    print(kind,'Replayed all starts. Successes',sum(successes),'mean peak',float(np.mean(peaks)))


if __name__=='__main__':
    replay('reference')
    replay('matched')
