import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from pathlib import Path
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
r=[json.load(open(f'pca{i}.json')) for i in range(5)]
energy=np.array([a['energy'] for a in r])
print(energy[:,-3:].sum(1))
fig,(a,b)=plt.subplots(1,2,figsize=(7.3,3.05),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
im=a.imshow(energy*100,aspect='auto',cmap='Blues',vmin=0,vmax=70)
a.set(xticks=range(16),xticklabels=range(1,17),xlabel='PC rank (decreasing variance)',ylabel='Seed',yticks=range(5))
a.tick_params(labelsize=7,length=0)
a.set_title('(a)   Class-mean contrast by PC',loc='left',weight='bold',fontsize=9)
cb=fig.colorbar(im,ax=a,orientation='horizontal',fraction=.085,pad=.18,aspect=34)
cb.set_label('Squared alignment (%)',fontsize=8);cb.ax.tick_params(labelsize=7)
b.set_title('(b)   Retrained probe error',loc='left',weight='bold',fontsize=9)
vals=np.array([[a['full'],np.mean(a['control']),a['drop'],a['drop_top'],a['drop_bottom'],a['axis'],a['bottom_only'],a['top_only']] for a in r])*100
for i,x in enumerate(vals):b.scatter(x,np.arange(8)+(i-2)*.075,color='#197384',s=10,alpha=.8)
b.scatter(vals.mean(0),np.arange(8),marker='D',color='#c34724',s=23,zorder=3)
b.set_xscale('log')
b.set(yticks=range(8),yticklabels=['Full','Drop random','Drop contrast','Drop PC 1–3','Drop PC 14–16','Contrast only','PC 14–16 only','PC 1–3 only'],xlabel='Error (%, log scale)',ylim=(7.5,-.5),xlim=(1.3,46))
b.set_xticks([2,3,5,10,20,40],labels=['2','3','5','10','20','40'])
b.grid(axis='x',alpha=.2);b.set_axisbelow(True);b.tick_params(labelsize=8)
Path('figures').mkdir(exist_ok=True)
fig.savefig('figures/fig5.pdf')
