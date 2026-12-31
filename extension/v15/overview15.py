"""Vector overview. All icons are schematics, not measurements."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, Ellipse, Polygon
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
ink,blue,green,grey,gold = '#112c42','#205889','#00766c','#496275','#be6a23'
fig,ax = plt.subplots(figsize=(9,2.58))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,900),ylim=(0,258))
ax.axis('off')

def label(x,y,s,size=11.4,c=ink,bold=False,align='center'):
    ax.text(x,y,s,fontsize=size,color=c,ha=align,va='center',weight='bold' if bold else 'normal')
def arrow(x0,y0,x1,y1,c=grey):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=10,lw=1.25,color=c))
def rect(x,y,w,h,face,edge=None):
    ax.add_patch(Rectangle((x,y),w,h,fc=face,ec=edge,lw=1.35))
rect(0,211,900,47,ink)
label(450,235,'Train on four transitions      /      observed states or model predictions',13.2,'white',True)
for i,(title,desc,desc2) in enumerate([
    ('Replace','Freeze the encoder.','Fit a fresh transition.'),
    ('Whiten','Rescale the codes.','Repeat the refit.'),
    ('Probe and remove','Read out distance.','Remove 1 or 4 axes.'),
    ('Select actions','Score candidate pushes.','Test goal overlap.')]):
    x=112.5+i*225
    c=blue if i<2 else green
    label(x,184,f'{i+1}   '+title,12.7,c,True)
    label(x,76,desc)
    label(x,53,desc2)
    if i<3:
        ax.plot([225*(i+1)]*2,[44,199],color='#ccdae2',lw=.9)
rect(39,111,58,36,'#e4eff7',blue)
label(68,129,'E',13,blue,True)
arrow(102,129,133,129)
rect(137,111,51,36,'#e2f4f1',green)
label(162.5,129,"f ′",13,green,True)
ax.add_patch(Ellipse((290,129),70,25,angle=29,fc='#e4eff7',ec=blue,lw=1.5))
arrow(328,129,354,129)
ax.add_patch(Circle((388,129),26,fc='#e4eff7',ec=blue,lw=1.5))
for i in range(4):
    x=505+i*39
    ax.plot([x,x],[108,149],lw=5,color=(gold if i==1 else green))
ax.plot([530,558],[110,148],lw=2,color=ink)
for x,y in [(757,128),(786,120),(824,138)]:
    ax.add_patch(Circle((x,y),4.5,color=blue))
arrow(749,115,778,130,blue)
def tee(x,y,c,style):
    pts=np.array([[-30,20],[30,20],[30,6],[8,6],[8,-23],[-8,-23],[-8,6],[-30,6]])+[x,y]
    ax.add_patch(Polygon(pts,closed=True,fc='white',ec=c,lw=1.7,linestyle=style))
tee(823,135,green,'--')
tee(812,124,ink,'-')
for x0,x1,t in [(0,450,'Matched CNNs'),(453,674,'Engineered features'),(677,900,'Original transitions')]:
    rect(x0,0,x1-x0,31,'#eaf2f6' if x0==0 else '#e5f3f0')
    label((x0+x1)/2,15,t,10.9,ink,True)
fig.savefig('overview15.pdf',metadata={'CreationDate':None})
