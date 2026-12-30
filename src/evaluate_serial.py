"""Paired serial-routing ablations. Frozen policies switched independently at evaluation."""
from routing import OUT,BASELINE,MODES,M,K,Moving_MNIST_Test,torch,structural_similarity,np,json,time

def evaluate(c,cfg,args):
    torch.manual_seed(719)
    test=Moving_MNIST_Test(cfg)
    ids=range(args.start,args.start+args.test)
    data=torch.utils.data.DataLoader(torch.utils.data.Subset(test,ids),batch_size=16)
    start=time.perf_counter()
    rows=[]
    masks=[]
    directions=[]
    cross=[]
    for i,(x,y) in enumerate(data):
        x,y=x.cuda(),y.cuda()
        results=[]
        for mode in MODES:
            pred=c.run(x,mode,check=i==0)
            mse=(pred-y).square().sum((2,3,4)).mean(1).cpu().numpy()
            ss=[np.mean([structural_similarity(a[0],b[0],data_range=1.) for a,b in zip(u,v)]) for u,v in zip(pred.cpu().numpy(),y.cpu().numpy())]
            results.append(np.column_stack([mse,ss]))
            if mode=='both':
                w=torch.stack(c.ws,1)
                q=torch.stack(c.qs,1)
                src=torch.stack(c.srcs,1)
                d=torch.stack(c.ds,1)
                masks.append(w.cpu().numpy().astype(np.uint8))
                directions.append(d.cpu().numpy().astype(np.uint8))
                cross.append((c.which[q].unsqueeze(-1)!=c.which[src]).float().mean((1,2,3)).cpu().numpy())
        rows.append(np.stack(results,1))
        if i%4==0: print('test',i+1,'sec',round(time.perf_counter()-start,1),flush=True)
    scores=np.concatenate(rows)
    w=np.concatenate(masks)
    d=np.concatenate(directions)
    stem=f'{args.train}_{args.start}_{args.test}'
    np.savez_compressed(OUT/(stem+'.npz'),scores=scores,windows=w,directions=d,modes=MODES)
    ref=np.load(BASELINE/'eval_50000_10000.npy')[ids,2,:2]
    report=dict(train=args.train,start=args.start,test=args.test,M=M,K=K,arms={})
    both=scores[:,MODES.index('both')]
    for name,a in list(zip(MODES,scores.transpose(1,0,2)))+[('BASELINE',ref)]:
        delta=both[:,0]-a[:,0]
        half=1.96*delta.std(ddof=1)/np.sqrt(len(a))
        report['arms'][name]=dict(mse=a[:,0].mean(),ssim=a[:,1].mean(),both_minus_mse=delta.mean(),
            ci95=[delta.mean()-half,delta.mean()+half])
    ws=np.sort(w,axis=-1)
    ds=np.sort(d,axis=-1)
    report['window_subsets']=len(np.unique(ws.reshape(-1,M),axis=0))
    report['frame_change_rate']=float((ws[:,1:]!=ws[:,:-1]).any(-1).mean())
    report['neighbor_subsets']=len(np.unique(ds.reshape(-1,K),axis=0))
    report['cross_window_rate']=float(np.concatenate(cross).mean())
    report['window_frequency']=(np.bincount(w.ravel(),minlength=16)/(len(w)*10)).tolist()
    report['direction_frequency']=(np.bincount(d.ravel(),minlength=8)/d.size).tolist()
    (OUT/(stem+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

