"""FetchPush-v4 data with an approach prefix and state-independent evaluation commands."""
from pathlib import Path
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import mujoco
import sys
gym.register_envs(gymnasium_robotics)


def observe(d):
    s=d["observation"]
    return np.r_[s[:6],np.sin(s[13]),np.cos(s[13]),s[14:17],s[20:23]]


def make(out,lo,hi):
    env=gym.make("FetchPush-v4")
    base=env.unwrapped
    obj=base.model.geom("object0").id
    grip={base.model.geom("robot0:"+k).id for k in ["gripper_link","r_gripper_finger_link","l_gripper_finger_link"]}
    def capture(action):
        base.touch=False
        for sub in range(base.n_substeps):
            mujoco.mj_step(base.model,base.data)
            if not base.touch:
                for c in base.data.contact:
                    x,y=map(int,c.geom)
                    if ((x==obj and y in grip) or (y==obj and x in grip)) and c.dist<=0.:
                        base.touch=True
                        break
    base._mujoco_step=capture
    X=[];A=[];Y=[]
    for j in range(lo,hi):
        obs,_=env.reset(seed=3600000+j)
        off=np.random.default_rng(3700000+j).normal(0,.023,2)
        for k in range(5):
            d=obs["observation"]
            action=np.r_[np.clip((d[3:5]-d[:2]+off)/.05,-1,1),0.,0.]
            obs,_,term,trunc,_=env.step(action)
            assert not term and not trunc
        states=[observe(obs)];labels=[]
        # Generate all subsequent commands from an independent stream.
        commands=np.random.default_rng(3800000+j).uniform(-.5,.5,(16,2))
        for u in commands:
            obs,_,term,trunc,_=env.step(np.r_[u,0.,0.])
            assert not term and not trunc
            states.append(observe(obs));labels.append(base.touch)
        X.append(states);Y.append(labels);A.append(commands)
    env.close()
    np.savez_compressed(out,x=np.array(X,np.float32),a=np.array(A,np.float32),
                        y=np.array(Y,np.float32),i=np.arange(lo,hi))
    print(lo,hi,np.mean(np.array(Y)[:,7:]),np.mean(Y),flush=True)


if __name__=="__main__":
    make(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
