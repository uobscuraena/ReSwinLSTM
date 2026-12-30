from pathlib import Path
import numpy as np,json
p=Path(__file__).resolve().parents[1] / 'outputs'/'results'
a,b=p/'serial_grid',p/'parallel_grid'
def read(root,stem):
    return json.loads((root/(stem+'.json')).read_text())
scores={}
for name,root,stem in [('pilot',a,'pilot_10000'),('A',a,'joint_10000'),('B',b,'joint_10000')]:
    mat=np.load(root/(stem+'.npy'))
    v=read(root,stem)
    assert mat.shape==(10000,2) and np.isfinite(mat).all()
    np.testing.assert_allclose(mat.mean(0),[v['mse'],v['ssim']])
    scores[name]=mat
    print(name,v)
scores['BASELINE']=np.load(p/'decoder_baselines'/'eval_50000_10000.npy')[:,2,:2]
out={}
for l,r in [('B','A'),('A','BASELINE'),('B','BASELINE')]:
    d=scores[l]-scores[r]
    margin=1.96*d.std(0,ddof=1)/100
    out[l+'-'+r]=np.stack([d.mean(0),d.mean(0)-margin,d.mean(0)+margin],1).tolist()
print(out)
(a/'paired.json').write_text(json.dumps(out,indent=2))
grid=read(a,'grid')
assert len(grid)==12
for m in [4,8,12,16]:
    print(m,[round(x['mse'],5) for x in grid if x['M']==m])
for root in (a,b):
    log=np.loadtxt(root/'joint.csv',delimiter=',',skiprows=1)
    assert log.shape==(3125,3) and np.isfinite(log).all() and (log[:,0]==np.arange(16,50001,16)).all()
    print(root,log[-1])

