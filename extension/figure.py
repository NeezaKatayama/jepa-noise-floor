import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('seeds.csv')))
def matrix(keys):
    return np.array([[float(r[k]) for k in keys] for r in rows])
fig,ax=plt.subplots(1,2,figsize=(8.6,3.3),layout='constrained')
for a,values,labels,title,ylabel in [
    (ax[0],100*matrix(['zero','iso','aniso','state','sampled','actual']),
     ['Clean','Iso.','Cov.','Gap','Resample','Rollout'],'A   Contact decoding','Test error (%)'),
    (ax[1],matrix(['gap0','gap1','gap2','gap3']),
     ['Contact','< 0.05','0.05–0.2','> 0.2'],'B   Residual by final gap','RMS per coordinate')]:
    xx=np.arange(len(labels))
    a.plot(xx,values.T,color='#97aaba',alpha=.45,lw=.8)
    a.plot(xx,values.mean(0),'o-',color='#065966',lw=2,ms=5)
    a.set_xticks(xx,labels,fontsize=8)
    a.set_ylabel(ylabel)
    a.set_title(title,loc='left',fontsize=11,fontweight='bold')
    a.spines[['top','right']].set_visible(False)
    a.set_ylim(bottom=0)
fig.savefig('paper/figures/residuals.pdf')
