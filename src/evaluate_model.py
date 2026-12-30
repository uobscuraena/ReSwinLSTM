from budget_search import *
import sys
def run(c,name):
    test=Moving_MNIST_Test(cfg)
    begin=time.perf_counter()
    rows=[]
    window_sets=set()
    switched=0
    eligible=0
    changed=0
    cross=0
    total=0
    direction_sets=set()
    for i,(x,y) in enumerate(torch.utils.data.DataLoader(test,batch_size=16),1):
        x,y=x.cuda(),y.cuda()
        u=c.run(x,check=i==1)
        windows=torch.stack(c.ws,1).sort(-1).values
        window_sets.update(map(tuple,windows.flatten(0,1).tolist()))
        switched+=int((windows[:,1:]!=windows[:,:-1]).any(-1).sum())
        q=torch.stack(c.qs,1)
        dirs=torch.stack(c.ds,1)
        assert q.size(-1) in (s.M*16,256) and dirs.size(-1)==s.K
        assert (windows.diff(dim=-1)>0).all() and (dirs.sort(-1).values.diff(dim=-1)>0).all()
        code=(1<<dirs).sum(-1)
        direction_sets.update(code.unique().tolist())
        field=q.new_full((len(q),10,256),-1).scatter_(2,q,code)
        valid=(field[:,1:]>=0)&(field[:,:-1]>=0)
        eligible+=int(valid.sum())
        changed+=int(((field[:,1:]!=field[:,:-1])&valid).sum())
        cross+=int((c.which[q].unsqueeze(-1)!=c.which[torch.stack(c.srcs,1)]).sum())
        total+=dirs.numel()
        ss=[np.mean([structural_similarity(j[0],k[0],data_range=1.) for j,k in zip(a,b)]) for a,b in zip(u.cpu().numpy(),y.cpu().numpy())]
        rows.append(np.column_stack([(u-y).square().sum((2,3,4)).mean(1).cpu(),ss]))
        if i%64==0 or i==625:
            print(name,i*16,np.concatenate(rows).mean(0),round(time.perf_counter()-begin,1),flush=True)
    data=np.concatenate(rows)
    np.save(OUT/f'{name}_10000.npy',data)
    mse,ssim=data.mean(0)
    result=dict(M=s.M,K=s.K,n=len(data),mse=mse,ssim=ssim,mse_reduction_percent=100*(1-mse/17.7),ssim_change=ssim-.962)
    result.update(window_sets=len(window_sets),window_switch=switched/90000,neighbor_sets=len(direction_sets),
                  token_switch=changed/eligible,cross_window=cross/total,messages_per_frame=total/100000)
    print(result)
    (OUT/f'{name}_10000.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    if len(sys.argv)==1:
        c=s.load_policy(s.Serial())
        run(c,'pilot')
    else:
        from train_joint import load
        run(load(),'joint')

