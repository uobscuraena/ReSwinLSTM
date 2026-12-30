"""Fitted action values from full feedback, with a training-only budget price."""
from pathlib import Path
import numpy as np
import json

OUT=Path(__file__).resolve().parents[1] / 'outputs'/'results'/'hierarchy_windows'
OPTIONS=np.array([[8,12],[12,8],[12,16],[16,12],[12,12],[16,16]])

def load(split):
    batches=[]
    for i in range(16):
        with np.load(OUT/f'{split}_{i:02}.npz') as data:
            batches.append(dict(data))
    return (np.concatenate([b[k] for b in batches]) for k in ('x','mse','ssim','ms'))

def fit():
    x,frames,_,_=load('train')
    x=x.astype(float)
    mu=x.mean(0)
    sd=x.std(0).clip(1e-6)
    z=(x-mu)/sd
    # Remove shared clip difficulty. The 10-frame return includes future effects.
    value=-frames[:,:4].mean(2).astype(float)
    value-=value.mean(1,keepdims=True)
    bias=value.mean(0)
    w=np.linalg.solve(z.T@z+128*np.eye(z.shape[1]), z.T@(value-bias))
    q=(z@w+bias).reshape(-1,2,2)
    # Target a 75% mean cap on training clips; inference never ranks videos against each other.
    price=np.median(q[:,1].max(1)-q[:,0].max(1))
    np.savez(OUT/'controller.npz',mu=mu,sd=sd,w=w,bias=bias,price=price)
    print('train MSE',frames.mean((0,2)), 'price',price,flush=True)

def choose(x):
    with np.load(OUT/'controller.npz') as p:
        q=(((x-p['mu'])/p['sd'])@p['w']+p['bias']).reshape(-1,2,2)
        high=(q.max(2)-np.array([0,p['price']])).argmax(1)
        mid=q[np.arange(len(x)),high].argmax(1)
        return high*2+mid

def evaluate():
    x,frames,ss,ms=load('test')
    a=choose(x)
    n=len(a)
    idx=np.arange(n)
    mse=frames.mean(2).astype(float)
    rng=np.random.default_rng(42)
    prob=np.bincount(a,minlength=4)/n
    report=dict(test_start=384,n=n,counts=(prob*n).astype(int).tolist(),
                batch_ms_median=np.median(ms.reshape(-1,6),0).tolist())
    losses={}
    for name,acts in [('full',5),('fixed75',4),('front_full',3),('learned',a),('random_expectation',None),
                      ('oracle_only',mse[:,:4].argmin(1))]:
        if acts is None:
            err=mse[:,:4]@prob
            sim=ss[:,:4]@prob
            budget=OPTIONS[a]
            f=np.einsum('nat,a->nt',frames[:,:4],prob)
        else:
            err=mse[idx,acts]
            sim=ss[idx,acts]
            budget=OPTIONS[acts]
            f=frames[idx,acts]
        losses[name]=err
        report[name]=dict(mse=float(err.mean()),ssim=float(sim.mean()),windows=float(budget.mean()/16),
                          first5=float(f[:,:5].mean()),last5=float(f[:,5:].mean()))
    perms=np.array([mse[idx,rng.permutation(a)].mean() for _ in range(5000)])
    report['fraction_shuffles_as_good']=(1+int((perms<=losses['learned'].mean()).sum()))/5001
    for name in ['full','fixed75','front_full','random_expectation']:
        d=losses['learned']-losses[name]
        report['difference_'+name]=[float(d.mean()),float(d.std(ddof=1)/np.sqrt(n))]
    report['fixed_plan_mse']=mse.mean(0).tolist()
    np.save(OUT/'actions.npy',a)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    fit()
    if (OUT/'test_15.npz').exists():
        evaluate()

