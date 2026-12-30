"""V7A fixed budget sweep. Run one configuration at a time; serial_v7a uses module constants."""
import serial_v7a as s
from serial_v7a import (torch,nn,np,random,time,json,F,ROOT,OFFICIAL,Moving_MNIST,
                       Moving_MNIST_Test,SimpleNamespace,structural_similarity)
OUT=ROOT/'results'/'serial_grid'
cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
    input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
    valid_samples=[10000,13000],train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
    test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))

def seed(v):
    random.seed(v)
    np.random.seed(v)
    torch.manual_seed(v)

def batch(ds,n=16):
    return [torch.stack(v).cuda() for v in zip(*(ds[0] for _ in range(n)))]

def policy_update(c,wo,no,error):
    diff=error.roll(len(error)//2,0)-error
    if s.M<16:
        s.fit(c.wnet,wo,c.wrec,s.returns(diff.mean(2),.9))
    s.fit(c.nnet,no,c.nrec,s.returns(diff,.65).gather(2,torch.stack(c.qs,1)))

def validate(c,ds):
    random.seed(10131)
    np.random.seed(10131)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for i in range(32):
        x,y=batch(ds)
        pred=c.run(x,check=i==0)
        ss=[np.mean([structural_similarity(j[0],k[0],data_range=1.) for j,k in zip(u,v)]) for u,v in zip(pred.cpu().numpy(),y.cpu().numpy())]
        rows.append(np.column_stack([(pred-y).square().sum((2,3,4)).mean(1).cpu(),ss]))
    return np.concatenate(rows)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train=Moving_MNIST(cfg,'train')
    val=Moving_MNIST(cfg,'valid')
    report=[]
    t=time.perf_counter()
    for m in (4,8,12,16):
        for k in (1,2,3):
            s.M,s.K=m,k
            stem=f'm{m}_k{k}'
            path=OUT/(stem+'.pt')
            seed(718)
            c=s.Serial()
            if not path.exists():
                if (m,k)==(8,3):
                    s.load_policy(c,2048)
                else:
                    torch.backends.cuda.matmul.allow_tf32=True
                    no=torch.optim.Adam(c.nnet.parameters(),lr=.0006)
                    wo=torch.optim.Adam(c.wnet.parameters(),lr=.003)
                    for i in range(128):
                        x,y=batch(train)
                        u=c.run(x.repeat(2,1,1,1,1),train=True,check=i==0)
                        err=F.avg_pool2d((u-y.repeat(2,1,1,1,1)).square().flatten(0,1),4).view(32,10,256)
                        policy_update(c,wo,no,err)
                        if (i+1)%64==0: print(stem,(i+1)*16,round(time.perf_counter()-t,1),flush=True)
                torch.save(dict(n=c.nnet.state_dict(),w=c.wnet.state_dict(),M=m,K=k,train=2048),path)
            else:
                snap=torch.load(path,weights_only=True)
                c.wnet.load_state_dict(snap['w'])
                c.nnet.load_state_dict(snap['n'])
            cache=OUT/(stem+'.npy')
            if not cache.exists(): np.save(cache,validate(c,val))
            a=np.load(cache)
            assert a.shape==(512,2) and np.isfinite(a).all()
            report.append(dict(M=m,K=k,mse=a[:,0].mean(),ssim=a[:,1].mean(),edges=m*16*k))
            print('valid',report[-1],round(time.perf_counter()-t,1),flush=True)
            (OUT/'grid.json').write_text(json.dumps(report,indent=2))
            del c
            import gc
            gc.collect()
    winner=min(report,key=lambda r:r['mse'])
    dynamic=min((r for r in report if r['M']<16),key=lambda r:r['mse'])
    (OUT/'selection.json').write_text(json.dumps(dict(all=winner,dynamic=dynamic),indent=2))
    print('selection',winner,dynamic)

if __name__=='__main__': main()

