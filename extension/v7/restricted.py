"""Post hoc check on windows with sub-0.001 replay discrepancy in all coordinates."""
import grouped as g
import numpy as np
keep=np.max(g.D['D'],axis=1)<.001
for field in ('Z','P','A','Y'):
    setattr(g,field,getattr(g,field)[keep])
g.D={k:g.D[k][keep] for k in ['S','I','G','D']}
g.cal,g.tr,g.te=[np.flatnonzero(g.D['S']==k) for k in range(3)]
print(len(g.cal),len(g.tr),len(g.te))
g.evaluate('restricted.csv')
