"""Matched 3-way fine-tuning, using the paired generator seed and update convention."""
from paired_training import (ROOT,OFFICIAL,SELECTED,Agent,MLP,Moving_MNIST,Moving_MNIST_Test,
    OfficialMultiLayerSwinLSTM,SparseBlock,WINDOW_DIR,fast_edge,SimpleNamespace,structural_similarity)
import argparse,copy,random,json,time
import torch
from torch import nn
import numpy as np

OUT=ROOT/'results'/'decoder_baselines'
NAMES=['plain','neighbor','two_blocks']

class Split(nn.Module):
    def __init__(self,original,rt,first):
        super().__init__()
        self.first=first
        self.blocks=nn.ModuleList([original,copy.deepcopy(original),copy.deepcopy(original)])
        if first:
            self.blocks[2]=SparseBlock(self.blocks[2],rt)
    def forward(self,x,hx=None):
        hs=hx.chunk(3) if hx is not None else [None]*3
        return torch.cat([m(u,h) for m,u,h in zip(self.blocks,x.chunk(3),hs)])

def build():
    model=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
    ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
    model.load_edge_state_dicts(ck['edges'])
    model.eval().requires_grad_(False)
    rt=model.runtime
    for w,(_,_,h) in zip(model.wrappers,SELECTED):
        fast_edge(w.edge,h)
        route=w.edge.sparse_forward
        # The first arm bypasses every neighbor branch, with no policy or residual.
        def skip_plain(x,actions,route=route):
            n=len(x)//3
            return torch.cat([x[:n],route(x[n:],actions)])
        w.edge.sparse_forward=skip_plain
    parts=[]
    for lid in (3,4):
        w=model.wrappers[lid]
        w.original=Split(w.original,rt,lid==3)
        parts.append(w.original.blocks)
    groups=[nn.ModuleList([parts[0][0]]),nn.ModuleList([parts[0][1]]),
            nn.ModuleList([parts[0][2].block,parts[1][2]])]
    for g in groups: g.requires_grad_(True)
    agent=Agent()
    agent.load_state_dict(torch.load(WINDOW_DIR/'policy_10240.pt',weights_only=True)['agent'])
    agent.eval().requires_grad_(False)
    sparse=parts[0][2]
    @torch.no_grad()
    def observe(module,args):
        f=args[0].chunk(3)[2]
        sparse.plan=None
        if rt.t>=9:
            k=agent.step(f,sparse.prev,rt.t-9)
            sparse.plan=k[:,None].expand(-1,2)
        sparse.observe(module,(f,))
    model.base.Downsample.register_forward_pre_hook(observe)
    actors=nn.ModuleList([MLP(d,128,9,tanh=True,zero_out=True) for _,d,_ in SELECTED])
    for a,s in zip(actors,ck['actors']): a.load_state_dict(s)
    actors.cuda().eval().requires_grad_(False)
    @torch.no_grad()
    def act(i,x,t):
        return {'actions':actors[i](x[len(x)//3:]).argmax(-1)}
    rt.dense=False
    rt.action_fn=act
    return model,agent,groups

def rollout(model,agent,x,y,train):
    rt=model.runtime
    down,up=[None,None],[None,None]
    agent.start(x)
    outputs=[]
    for t in range(19):
        rt.t=t
        rt.step_infos={}
        with torch.no_grad():
            if t<=9: frame=x[:,t].repeat(3,1,1,1)
            down,z=model.base.Downsample(frame,down)
        with torch.set_grad_enabled(train and t>=9):
            up,pred=model.base.Upsample(z,up)
            frame=pred.detach()
            up=[tuple(v.detach() for v in pair) for pair in up]
            if t>=9:
                outputs.append(frame)
                if train:
                    loss=(pred-y[:,t-9].repeat(3,1,1,1)).square().sum()/len(x)/10
                    loss.backward()
    return torch.stack(outputs,1).reshape(3,len(x),10,1,64,64)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    p.add_argument('--eval',type=int,default=0)
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    random.seed(510)
    np.random.seed(510)
    torch.manual_seed(510)
    model,agent,groups=build()
    cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
        input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
        train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
        test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))
    opts=[torch.optim.AdamW(g.parameters(),lr=3e-6,weight_decay=.001) for g in groups]
    n=0
    if args.resume or args.eval:
        s=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=False)
        for g,v in zip(groups,s['groups']): g.load_state_dict(v)
        n=s['n']
        if args.eval:
            evaluate(model,agent,cfg,n,args.eval)
            return
        for o,v in zip(opts,s['opts']): o.load_state_dict(v)
        random.setstate(s['random'])
        np.random.set_state(s['np'])
    elif (OUT/'latest.pt').exists():
        raise RuntimeError('Use --resume')
    ds=Moving_MNIST(cfg,'train')
    def vector(b): return torch.cat([p.detach().flatten() for p in b.parameters()])
    layers=[m for g in groups for m in g]
    initial=[vector(m) for m in layers]
    print('trainable',[sum(p.numel() for p in g.parameters()) for g in groups],flush=True)
    log=open(OUT/'train.csv','a',buffering=1)
    if not n: print('n,plain,neighbor,two_blocks,fraction,elapsed',file=log)
    start=n
    begin=time.perf_counter()
    while n<50000:
        x,y=[torch.stack(v).cuda() for v in zip(*(ds[0] for _ in range(16)))]
        if not n:
            verify(model,agent,x,y)
        torch.backends.cuda.matmul.allow_tf32=True
        for opt in opts: opt.zero_grad()
        pred=rollout(model,agent,x,y,True)
        for g,opt in zip(groups,opts):
            nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        n+=len(x)
        loss=(pred-y).square().sum((3,4,5)).mean((1,2)).tolist()
        rate=float(torch.stack(agent.ks).float().mean()/16)
        elapsed=time.perf_counter()-begin
        print(n,*loss,rate,elapsed,sep=',',file=log)
        if n==start+16 or n%512==0 or n==50000:
            diff=[float((vector(m)-v).norm()) for m,v in zip(layers,initial)]
            assert all(np.isfinite(diff)) and min(diff)>0
            print('n',n,'s',round(elapsed,1),'deltas',np.round(diff,5),flush=True)
            states=[g.state_dict() for g in groups]
            torch.save(dict(groups=states,opts=[o.state_dict() for o in opts],n=n,
                random=random.getstate(),np=np.random.get_state()),OUT/'pending.pt')
            (OUT/'pending.pt').replace(OUT/'latest.pt')
            if n%10240==0 or n==50000:
                for name,v in zip(NAMES,states):
                    torch.save(v,OUT/f'{name}_{n}.pt')
    log.close()

@torch.no_grad()
def verify(model,agent,x,y):
    from official_edge_model import OfficialEdgeSwinLSTM
    ref=OfficialEdgeSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda().eval().base
    down,up=[None,None],[None,None]
    frames=[]
    for t in range(19):
        if t<=9: f=x[:,t]
        down,z=ref.Downsample(f,down)
        up,f=ref.Upsample(z,up)
        if t>=9: frames.append(f)
    base=torch.stack(frames,1)
    pred=rollout(model,agent,x,y,False)
    print('plain max abs',float((base-pred[0]).abs().max()),flush=True)
    torch.testing.assert_close(base,pred[0],atol=.0002,rtol=.0001)
    assert (pred[1]-pred[0]).abs().max()>.0001 and (pred[2]-pred[1]).abs().max()>.0001
    assert len(agent.ks)==10 and torch.stack(agent.ks).min()<16

@torch.no_grad()
def evaluate(model,agent,cfg,n,count):
    assert 0<count<=10000
    ds=Moving_MNIST_Test(cfg)
    stem=f'eval_{n}_{count}'
    pending=OUT/(stem+'_partial.npy')
    rows=[np.load(pending)] if pending.exists() else []
    seen=len(rows[0]) if rows else 0
    begin=time.perf_counter()
    for x,y in torch.utils.data.DataLoader(torch.utils.data.Subset(ds,range(seen,count)),batch_size=16):
        x,y=x.cuda(),y.cuda()
        pred=rollout(model,agent,x,y,False)
        errors=(pred-y).square().sum((3,4,5)).cpu().numpy()
        yt=y.cpu().numpy()
        cols=[]
        for j,u in enumerate(pred.cpu().numpy()):
            scores=[np.mean([structural_similarity(a[0],b[0],data_range=1.) for a,b in zip(p,q)]) for p,q in zip(u,yt)]
            rate=torch.stack(agent.ks,1).float().mean(1).cpu().numpy()/16 if j==2 else np.ones(len(x))
            cols.append(np.column_stack([errors[j].mean(1),scores,rate,errors[j]]))
        rows.append(np.stack(cols,axis=1))
        seen+=len(x)
        if seen%256==0 or seen==count or seen==16:
            data=np.concatenate(rows)
            assert np.isfinite(data).all()
            np.save(OUT/'writing.npy',data)
            (OUT/'writing.npy').replace(pending)
            print('eval',seen,'sec',round(time.perf_counter()-begin,1),'mse',data[:,:,0].mean(0),flush=True)
    data=np.concatenate(rows)
    old=np.load(ROOT/'results'/'paired_training'/'eval_50000_0_10000.npy')[:count]
    arms={k:data[:,i,:2] for i,k in enumerate(NAMES)}
    arms.update(paired_frozen=old[:,1,:2],paired_joint=old[:,0,:2])
    report=dict(train=n,count=count,arms={},comparisons={})
    for k,m in arms.items():
        report['arms'][k]=dict(mse=m[:,0].mean(),ssim=m[:,1].mean())
    report['two_block_window_fraction']=data[:,2,2].mean()
    for left,right in [('neighbor','plain'),('paired_frozen','neighbor'),('two_blocks','paired_frozen'),
                       ('two_blocks','neighbor'),('paired_joint','plain'),('paired_frozen','plain')]:
        delta=arms[left]-arms[right]
        avg=delta.mean(0)
        half=1.96*delta.std(0,ddof=1)/np.sqrt(count)
        report['comparisons'][left+'_minus_'+right]=dict(mse=[avg[0],avg[0]-half[0],avg[0]+half[0]],
            ssim=[avg[1],avg[1]-half[1],avg[1]+half[1]])
    print(json.dumps(report,indent=2))
    (OUT/(stem+'.json')).write_text(json.dumps(report,indent=2))
    pending.replace(OUT/(stem+'.npy'))

if __name__=='__main__':
    main()

