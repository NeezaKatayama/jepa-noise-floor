"""Run with the v5 repository root on PYTHONPATH. No fitting on the test targets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import env,torch,numpy as np,csv
torch.set_num_threads(1)
def locate(image):
    grid=env.GRID
    p=grid[image.argmax(-1)]
    for _ in range(5):
        d=grid-p[:,None]
        f=torch.exp(-0.5*(d/.12)**2)
        grad=d*f/.12**2
        p=(p+((image-f)*grad).sum(-1)/grad.square().sum(-1)).clamp(-.8,.8)
    return p
def classify(o,a):
    x=locate(o[:,:32]); y=locate(o[:,32:64])
    middle=(x+y)/2
    same=(o[:,64]>.5)|(x>y)
    state=torch.stack([torch.where(same,middle,x),torch.where(same,middle,y)],-1)
    for step in a.T:state=env.step(state,step)
    return env.contact(state)
