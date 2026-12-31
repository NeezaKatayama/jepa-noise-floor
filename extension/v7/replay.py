import os
os.environ['SDL_VIDEODRIVER']='dummy'
import numpy as np,h5py
from gym_pusht.envs.pusht import PushTEnv
class Task(PushTEnv):
    def _handle_collision(self,arbiter,space,data):
        if {s.body for s in arbiter.shapes}=={self.agent,self.block}:self.hit=True
def step(env,u):
    env.hit=False
    a=np.asarray(env.agent.position)+100*u.astype(np.float64)
    for _ in range(10):
        env.agent.velocity+=(100*(a-env.agent.position)-20*np.asarray(env.agent.velocity))*.01
        env.space.step(.01)
    return env.hit
def init(env,s):
    env._setup()
    env.agent.position=tuple(s[:2]);env.agent.velocity=tuple(s[5:])
    env.block.angle=float(s[4]);env.block.position=tuple(s[2:4])
def get(env):return np.r_[env.agent.position,env.block.position,env.block.angle%(2*np.pi),env.agent.velocity]

def labels(env,s,a,t):
    init(env,s[0])
    hits=[];states=[]
    for u in a[:t+25]:
        hits.append(step(env,u))
        states.append(get(env))
    delta=states-s[1:t+26]
    delta[:,4]=(delta[:,4]+np.pi)%(2*np.pi)-np.pi
    return [hits[t+14],hits[t+24]],np.abs(delta).max(0)
