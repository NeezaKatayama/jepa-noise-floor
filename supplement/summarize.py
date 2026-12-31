import json,numpy as np
from pathlib import Path
r=[json.load(open(f'pca{i}.json')) for i in range(5)]
for k in ('full','top_only','bottom_only','drop_bottom','drop_top','drop','control','axis'):
 a=np.array([x[k] for x in r]); print(k,a.mean(),a.std(),a.min(),a.max())
