"""A short feasibility and ranking diagnostic from deliberately aligned near-goal poses."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from frames15 import prepare
from matched15 import restore, VIEWS, ARMS
from eval15 import (OUT, OLD, write, load, windows, forecast, fit_score, native_codes,
                    encoded, mask_load, mask_restore)
from vision import Task, frames, transition

ANGLE = np.pi/4
ROT = np.array([[np.cos(ANGLE),-np.sin(ANGLE)],[np.sin(ANGLE),np.cos(ANGLE)]])
GOAL = np.array([256.,256.])


def design(seed):
    g = np.random.default_rng(seed)
    offset = g.uniform([-1.,6.],[1.,12.])
    block = GOAL-ROT@offset
    angle = ANGLE+g.uniform(-.01,.01)
    agent = block+ROT@g.uniform([-3.,-21.],[3.,-18.])
    local = g.uniform([-25.,1.],[25.,50.],(16,2))
    u = np.stack([local,local-[0.,20.]],1)@ROT.T+agent
    return np.r_[agent,block,angle],np.concatenate([u,np.broadcast_to(agent,(1,2,2))])


def reset(env,seed,state):
    env.reset(seed=seed,options={'reset_to_state':[150.,150.,256.,256.,0.]})
    env.block.angle = float(state[4])
    env.block.position = tuple(state[2:4])
    env.agent.position = tuple(state[:2])
    for body in (env.block,env.agent):
        body.velocity = (0.,0.)
        body.angular_velocity = 0.
        env.space.reindex_shapes_for_body(body)
    assert min(s.point_query(env.agent.position).distance for s in env.block.shapes)>15
    return env.get_obs().copy(),float(env._get_coverage())


def collect(folder,n=200,base=7100000,pilot=False,name="starts"):
    env = Task(obs_type='pixels')
    images,states,actions,overlaps = [],[],[],[]
    for i in range(n):
        state,u = design(base+i)
        traces = []
        for j,pair in enumerate(u):
            obs,initial = reset(env,base+i,state)
            assert 0<initial<.95
            if j==0:
                images.append(obs)
            else:
                assert np.array_equal(obs,images[-1])
            values = [initial]
            for command in pair.repeat(4,0):
                _,_,success,_,info = env.step(command)
                values.append(float(info['coverage']))
                assert success==(values[-1]>.95)==info['is_success']
            traces.append(values)
        assert np.max(np.abs(np.array(traces[-1])-initial))<1e-7
        states.append(state.tolist())
        actions.append(u.tolist())
        overlaps.append(traces)
    env.close()
    v = np.array(overlaps)
    best = v[:,:16].max(2)
    print('initial',v[:,0,0].min(),v[:,0,0].mean(),v[:,0,0].max(),'peak',best.mean(),
          'random',(best>.95).mean(),'feasible',(best.max(1)>.95).mean(),
          'endpoint',(v[:,:16,-1]>.95).mean(),flush=True)
    if pilot:
        return
    torch.save(torch.tensor(np.stack(images)),folder/(name+'.pt'))
    write(name,dict(base=base,states=states,commands=actions,traces=overlaps))


def rank(folder,reference,mask_folder,view,arm,s):
    fit = load(reference,'mix','fit')
    wf = windows(fit)
    # Only the initial image and candidate commands enter the decision.
    initial = torch.load(folder/'starts.pt',weights_only=True)
    bank = json.loads((OUT/'starts.json').read_text())
    u = torch.tensor(bank['commands'],dtype=torch.float32)[:,:16]/256-1
    if view=='actions':
        p = wf[2].flatten(1)
        q = u.repeat_interleave(4,2).flatten(2)
    else:
        if view=='mask':
            net,f = mask_restore(OLD/'weights',arm,s)
            x = encoded(net,fit,mask_load(mask_folder,'fit'))
            with torch.no_grad():
                z = net(*frames(initial.numpy()))
        else:
            net,f = restore(folder,view,arm,s)
            x = native_codes(net,folder,view,'fit')
            with torch.no_grad():
                z = net(prepare(initial,view).float()/255)
        p = forecast(x,f,wf)
        with torch.no_grad():
            q = z[:,None].expand(-1,16,-1)
            for k in range(8):
                q = transition(f,q,u[:,:,k//4])
    row = dict(view=view,arm=arm,seed=s)
    for key,t in [('coverage',4),('contact',3)]:
        head = fit_score(p,wf[t],coverage=(t==4))
        with torch.no_grad():
            values = head(q)
        assert torch.isfinite(values).all() and values.shape==(200,16)
        row[key] = values.argmax(1).tolist()
        row[key+'_scores'] = values.tolist()
    write(f'near-{view}-{arm}-{s}',row)


if __name__=='__main__':
    folder,reference,mask_folder = map(Path,sys.argv[1:4])
    if sys.argv[4]=='collect':
        collect(folder,200)
    elif sys.argv[4]=='extra':
        collect(folder,225,7200000,name='extra')
    elif sys.argv[4]=='actions':
        rank(folder,reference,mask_folder,'actions','fixed',0)
    else:
        for seed in map(int,sys.argv[5:]):
            for arm in ARMS:
                if not (OUT/f'near-{sys.argv[4]}-{arm}-{seed}.json').exists():
                    rank(folder,reference,mask_folder,sys.argv[4],arm,seed)
