"""Diagnostic planner with access to simulator state and dynamics, never a JEPA."""
from pathlib import Path
import json
import sys
import math
import numpy as np
from rgbdata import Task


def center(b):
    return np.array(b.local_to_world((0.,45.)))


def snapshot(e):
    return (tuple(e.agent.position),tuple(e.agent.velocity),tuple(e.block.position),
            tuple(e.block.velocity),e.block.angle,e.block.angular_velocity)


def objective(s,targets,goal=None):
    # Rebuild a simulator from the observed kinematic state, not from future trials.
    # Rebuilding does not preserve cached collision impulses.
    sim = Task(obs_type='state')
    sim._setup()
    a,b = sim.agent,sim.block
    a.position,a.velocity = s[:2]
    b.angle = s[4]
    b.position,b.velocity,b.angular_velocity = s[2],s[3],s[5]
    # Same PD law and ten substeps as PushTEnv.step. Omit rendering, reward and observation.
    for x,y in targets:
        for _ in range(40):
            px,py = a.position
            vx,vy = a.velocity
            a.velocity = (.8*vx+x-px,.8*vy+y-py)
            sim.space.step(.01)
    if goal is None:
        value = float(sim._get_coverage())
        sim.close()
        return value
    x,y = b.local_to_world((0.,45.))
    score = (x-goal[0])**2+(y-goal[1])**2+2*48**2*(1-math.cos(b.angle-goal[2]))
    sim.close()
    return score


def solve(index):
    live = Task(obs_type='state')
    live.reset(seed=1500000+index)
    goal = np.r_[center(live.get_goal_pose_body(live.goal_pose)),live.goal_pose[2]]
    g = np.random.default_rng(8100000+index)
    coverage = [float(live._get_coverage())]
    actions = []
    success = False
    for step in range(15):
        s = snapshot(live)
        c = center(live.block)
        # Draw two targets per candidate. Refine around individual elites.
        candidates = (c+g.normal(size=(64,2,2))*[ [100.,100.],[65.,65.] ]).clip(20,492)
        for generation in range(3):
            scores = [objective(s,pair,goal) for pair in candidates]
            elite = candidates[np.argsort(scores)[:8]]
            if generation<2:
                more = elite[g.integers(8,size=56)]+g.normal(size=(56,2,2))*(25 if generation==0 else 7)
                candidates = np.concatenate([elite,more.clip(20,492)])
        # Execute the first half, then replan. Only the live environment determines success.
        target = elite[0,0]
        for _ in range(4):
            _,_,done,trunc,info = live.step(target)
            coverage.append(float(info['coverage']))
            actions.append(target.tolist())
            success = bool(info['is_success'])
            if done or trunc:
                break
        if done or trunc:
            break
    live.close()
    assert success == (max(coverage[1:])>.95)
    return dict(index=index,coverage=coverage,actions=actions,success=success)


if __name__ == '__main__':
    for index in map(int,sys.argv[1:]):
        result = solve(index)
        print(index,round(max(result['coverage']),4),result['success'],flush=True)
        Path(f'pixel/reference-{index}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
