"""Count distinct (training episode, time) targets actually sampled for supervised learning."""
import csv,torch,numpy as np
torch.set_num_threads(1)
with open('labels.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['seed','terminal','dense9','dense10','fixed_readout'])
    for s in range(20):
        counts=[]
        for length in (9,10):
            g=torch.Generator().manual_seed(s+999)
            seen=np.zeros((20000,3),bool)
            for _ in range(3000):
                e=torch.randint(0,20000,(512,),generator=g)
                t=torch.randint(0,3,(512,),generator=g).numpy() if length==10 else 0
                seen[e.numpy(),t]=True
            targets=np.zeros((20000,12),bool)
            for k in range(3):targets[:,k:k+length]|=seen[:,k,None]
            counts.append(int(targets.sum()))
        w.writerow([s,counts[0]//9,*counts,4000])
