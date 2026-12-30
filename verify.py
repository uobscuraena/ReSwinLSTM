from pathlib import Path
import numpy as np
r=np.load(Path(__file__).parent/'records.npz',allow_pickle=False)
a,b=[r[p+'_joint_10000'].astype(float) for p in ['serial_grid','parallel_grid']]
assert a.shape==b.shape==(10000,2)
for p in ['pilot','joint']:
 print(p,r['serial_grid_'+p+'_10000'].mean(0))
print('parallel',b.mean(0))
d=b[:,0]-a[:,0]
print('paired difference, 95% interval, wins',d.mean(),d.mean()+np.array([-1,1])*1.96*d.std(ddof=1)/100,(d>0).sum())
for m in [4,8,12,16]:
 print(m,[round(float(r[f'serial_grid_m{m}_k{k}'][:,0].mean()),5) for k in [1,2,3]])
