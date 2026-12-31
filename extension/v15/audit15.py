"""Verify input preparation, replay bank samples, check weights and paired logs."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from frames15 import prepare
from matched15 import networks, restore, VIEWS, ARMS
from near15 import Task, design, reset
from eval15 import OUT, OLD, effective


def read(key):
    return json.loads((OUT/(key+'.json')).read_text())


def equivalent():
    torch.manual_seed(20)
    enc,f = networks()
    assert [sum(t.numel() for t in m.parameters()) for m in [enc,f]]==[74136,21008]
    images = torch.randint(256,(3,96,96,3),dtype=torch.uint8)
    for view in VIEWS:
        patches = prepare(images,view)
        full = patches.reshape(-1,16,16,6,6,3).permute(0,1,3,2,4,5).reshape(-1,96,96,3)
        if view=='rgb':
            assert torch.equal(full,images)
        elif view=='masks':
            assert ((full==0)|(full==255)).all()
        else:
            pooled = F.avg_pool2d(images.permute(0,3,1,2).float(),3).round()
            assert torch.equal(full[:,::3,::3],pooled.permute(0,2,3,1))
        y = full.permute(0,3,1,2).float()/255
        for idx,size in [(1,6),(4,2),(7,2)]:
            m = enc[idx]
            kernel = m.weight.reshape(m.out_features,size,size,-1).permute(0,3,1,2)
            y = F.gelu(F.conv2d(y,kernel,m.bias,stride=size))
        ref = enc[9:](y.permute(0,2,3,1))
        torch.testing.assert_close(enc(patches.float()/255),ref,atol=1e-6,rtol=1e-5)
    print('Verified patches and convolution equivalence',flush=True)


def replay(full=False):
    env = Task(obs_type='pixels')
    for name,n,seed in [('starts',200,7100000),('extra',225,7200000)]:
        record = read(name)
        assert record['base']==seed and len(record['states'])==n
        for i in range(n):
            state,actions = design(seed+i)
            assert np.array_equal(state,record['states'][i])
            assert np.array_equal(actions,record['commands'][i])
            if not full and i not in (0,n//2,n-1):
                continue
            for j,pair in enumerate(actions):
                _,initial = reset(env,seed+i,state)
                values = [initial]
                for u in pair.repeat(4,0):
                    _,_,done,_,info = env.step(u)
                    values.append(info['coverage'])
                    assert done==(values[-1]>.95)
                np.testing.assert_allclose(values,record['traces'][i][j],atol=1e-10,rtol=0.)
    env.close()
    print('Verified both designs and replayed',425 if full else 6,'starts',flush=True)


def validate(folder):
    for view in VIEWS:
        for arm in ARMS:
            for seed in range(10):
                enc,f = restore(folder,view,arm,seed)
                assert all(torch.isfinite(p).all() for net in [enc,f] for p in net.parameters())
                record = read(f'new-{view}-{arm}-{seed}')
                assert record['view']==view and record['fitting_positives']==1895
                assert abs(record['rank']-effective(record['spectrum']))<1e-8
    for group in ['mask','maskopen','mix','open']:
        for arm in ARMS:
            for seed in range(5 if group.startswith('mask') else 10):
                suffix = f'{group}-{arm}-{seed}'
                r = read('prior-'+suffix)
                old = json.loads((OLD/'pixel'/('forecast-'+suffix+'.json')).read_text())
                assert r['ordinary']==old['refit']
                assert r['fitting_positives']==(583 if group.endswith('open') else 1895)
                if group=='mask':
                    gap = read(f'gap-{arm}-{seed}')
                    assert gap['white']['forecast']==old['white']
                    one = json.loads((OLD/'pixel'/('direction-'+suffix+'.json')).read_text())
                    for key in ['gap','rand0','rand1','rand2']:
                        assert gap[key]['forecast']==one[key]
    print('Verified all weights, unweighted errors and prior interventions',flush=True)


if __name__=='__main__':
    equivalent()
    replay('--full' in sys.argv)
    if '--replay-only' not in sys.argv:
        validate(Path('weights15'))
