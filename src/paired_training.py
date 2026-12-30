"""paired paired training. Both decoder copies use one-step truncated gradients."""
from window_ppo import (ROOT,OFFICIAL,SELECTED,Agent,update,MLP,Moving_MNIST,
    Moving_MNIST_Test,OfficialMultiLayerSwinLSTM,SparseBlock,OUT as WINDOW_DIR)
import torch, random, json, argparse, time, math, copy
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from types import SimpleNamespace
from skimage.metrics import structural_similarity
from pathlib import Path

OUT=ROOT/'results'/'paired_training'

def fast_edge(edge,h):
    # Gather only the chosen neighbor, with replicated borders.
    pos=torch.arange(h*h,device='cuda')[:,None]
    dy,dx=edge.all_offsets.unbind(1)
    table=((pos//h+dy).clamp(0,h-1)*h+(pos%h+dx).clamp(0,h-1))
    def forward(x,a):
        idx=table[torch.arange(h*h,device=x.device),a]
        z=x.gather(1,idx.unsqueeze(-1).expand_as(x))
        g=torch.sigmoid((edge.q(x)*edge.k(z)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1]))
        return x+(a!=0).unsqueeze(-1)*edge.out(g*F.gelu(edge.v(z)))
    with torch.no_grad():
        x=torch.randn(2,h*h,edge.dim,device='cuda')
        a=torch.randint(9,x.shape[:2],device='cuda')
        torch.testing.assert_close(edge.sparse_forward(x,a),forward(x,a),atol=2e-5,rtol=1e-4)
    edge.sparse_forward=forward

class Twin(nn.Module):
    def __init__(self,orig,rt):
        super().__init__()
        self.rt=rt
        self.blocks=nn.ModuleList([SparseBlock(orig,rt),SparseBlock(copy.deepcopy(orig),rt)])
        self.active=[0,1]
        self.full=False

    @torch.no_grad()
    def observe(self,module,args):
        t=self.rt.t-9
        for i,f in zip(self.active,args[0].chunk(len(self.active))):
            b=self.blocks[i]
            b.plan=None
            if t>=0 and not self.full:
                k=self.policies[i].step(f,b.prev,t)
                b.plan=k[:,None].expand(-1,2)
            b.observe(module,(f,))

    def forward(self,x,hx=None):
        m=len(self.active)
        hs=hx.chunk(m) if hx is not None else [None]*m
        return torch.cat([self.blocks[i](u,h) for i,u,h in zip(self.active,x.chunk(m),hs)])

def neighborhood_step(actor,opt,records):
    obs,a,old,adv=[torch.cat(col) for col in zip(*records)]
    adv=((adv-adv.mean())/adv.std().clamp_min(1e-5)).clamp(-3,3)
    for _ in range(3):
        d=Categorical(logits=actor(obs),validate_args=False)
        ratio=(d.log_prob(a)-old).exp()
        loss=-torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
        opt.step()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=int,default=50000)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--eval',type=int,default=0)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--out',default='paired_training')
    p.add_argument('--swap-neighbor',action='store_true',help='On both sides use the joint block and scheduler, changing only the neighbor actor')
    args=p.parse_args()
    if args.swap_neighbor and not args.eval: p.error('swap requires evaluation')
    out=OUT.parent/args.out
    out.mkdir(parents=True,exist_ok=True)
    random.seed(510)
    np.random.seed(510)
    torch.manual_seed(510)
    model=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
    ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
    model.load_edge_state_dicts(ck['edges'])
    target=model.wrappers[3]
    twin=Twin(target.original,model.runtime)
    target.original=twin
    model.base.Downsample.register_forward_pre_hook(twin.observe)
    model.eval().requires_grad_(False)
    for w,(_,d,h) in zip(model.wrappers,SELECTED):
        fast_edge(w.edge,h)
    actors=nn.ModuleList([MLP(d,128,9,tanh=True,zero_out=True) for _,d,_ in SELECTED])
    for a,s in zip(actors,ck['actors']):
        a.load_state_dict(s)
    actors.cuda().eval().requires_grad_(False)
    neighbor=copy.deepcopy(actors[3]).requires_grad_(True)
    window_state=torch.load(WINDOW_DIR/'policy_10240.pt',weights_only=True)
    agent=Agent()
    agent.load_state_dict(window_state['agent'])
    twin.policies=[agent,copy.deepcopy(agent).eval().requires_grad_(False)]
    for b in twin.blocks: b.block.requires_grad_(True)
    groups=[b.block for b in twin.blocks]+[agent.high,agent.mid,neighbor]
    body=torch.optim.AdamW(twin.blocks.parameters(),lr=3e-6,weight_decay=.001)
    sched=torch.optim.Adam(agent.parameters(),lr=.00015)
    local=torch.optim.Adam(neighbor.parameters(),lr=1e-5)
    optimizers=[body,sched,local]
    modules=[twin.blocks,agent,neighbor]
    cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
        input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
        train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
        test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))
    records=[]
    @torch.no_grad()
    def act(i,x,t):
        if i!=3:
            return {'actions':actors[i](x).argmax(-1)}
        actions=[]
        for branch,obs in zip(twin.active,x.chunk(len(twin.active))):
            if branch==1:
                a=actors[i](obs).argmax(-1)
            else:
                logits=neighbor(obs)
                if agent.training and t>=9:
                    d=Categorical(logits=logits,validate_args=False)
                    a=d.sample()
                    records.append((obs,a,d.log_prob(a)))
                else:
                    a=logits.argmax(-1)
            actions.append(a)
        return {'actions':torch.cat(actions)}
    rt=model.runtime
    rt.dense=False
    rt.action_fn=act
    start=0
    price=window_state['price']
    if args.resume or args.eval:
        saved=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        for m,s in zip(modules,saved['modules']): m.load_state_dict(s)
        start=saved['n']
        if args.resume:
            for opt,s in zip(optimizers,saved['opts']): opt.load_state_dict(s)
            random.setstate(saved['random'])
            np.random.set_state(saved['np'])
            torch.cuda.set_rng_state(saved['cuda'])
            price=saved['price']
    if args.eval:
        agent.eval()
        if args.swap_neighbor:
            twin.blocks[1].load_state_dict(twin.blocks[0].state_dict())
            twin.policies[1].load_state_dict(agent.state_dict())
            out=out/'swap_neighbor'
            out.mkdir(exist_ok=True)
        evaluate(model,twin,act,cfg,args,out,start)
        return
    assert start or not (out/'latest.pt').exists(), 'Use --resume or another --out'
    torch.backends.cuda.matmul.allow_tf32=True
    ds=Moving_MNIST(cfg,'train')
    initial=[torch.cat([p.detach().flatten() for p in g.parameters()]) for g in groups]
    begin=time.perf_counter()
    log=open(out/'train.csv','a',buffering=1)
    if not start: print('n,joint_mse,control_mse,window_fraction,price,elapsed',file=log)
    n=start
    while n<args.train:
        size=min(args.batch,args.train-n)
        x,y=[torch.stack(v).cuda() for v in zip(*(ds[0] for _ in range(size)))]
        records.clear()
        samples=[]
        errors=[]
        body.zero_grad()
        down,up=[None,None],[None,None]
        with torch.no_grad():
            for a in twin.policies: a.start(x)
        for t in range(19):
            rt.t=t
            rt.step_infos={}
            with torch.no_grad():
                if t<=9: frame=x[:,t].repeat(2,1,1,1)
                down,z=model.base.Downsample(frame,down)
            with torch.set_grad_enabled(t>=9):
                up,pred=model.base.Upsample(z,up)
                frame=pred.detach()
                up=[tuple(v.detach() for v in pair) for pair in up]
                if t<9: continue
                squared=(pred-y[:,t-9].repeat(2,1,1,1)).square()
                errors.append(squared.detach().sum((1,2,3)))
                (squared.sum()/size/10).backward()
                obs,a,old=records.pop()
                region=F.avg_pool2d(squared.detach(),4).flatten(1)
                advantage=(region[size:]-region[:size])/.0043-.001*(a!=0).float()
                ids=torch.randint(size*256,(1024,),device=x.device)
                samples.append((obs.flatten(0,1)[ids],a.flatten()[ids],old.flatten()[ids],advantage.flatten()[ids]))
        for g in groups[:2]:
            nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True)
        body.step()
        err,base=torch.stack(errors,1).chunk(2)
        price=update(agent,sched,err,base,price)
        neighborhood_step(neighbor,local,samples)
        n+=size
        elapsed=time.perf_counter()-begin
        values=[n,float(err.mean()),float(base.mean()),float(torch.stack(agent.ks).float().mean()/16),price,elapsed]
        print(*values,sep=',',file=log)
        if n==start+size or n%512==0 or n==args.train:
            changes=[float((torch.cat([p.detach().flatten() for p in g.parameters()])-v).norm()) for g,v in zip(groups,initial)]
            print('n',n,'seconds',round(elapsed,2),'delta',changes,'MB',torch.cuda.max_memory_allocated()//2**20,flush=True)
            assert all(np.isfinite(changes)) and all(k>0 for k in changes)
            torch.save(dict(n=n,modules=[m.state_dict() for m in modules],opts=[o.state_dict() for o in optimizers],price=price,
                random=random.getstate(),np=np.random.get_state(),cuda=torch.cuda.get_rng_state()),out/'pending.pt')
            (out/'pending.pt').replace(out/'latest.pt')
            if n%10240==0 or n==args.train:
                torch.save(dict(n=n,modules=[m.state_dict() for m in modules]),out/f'model_{n}.pt')
    log.close()

@torch.no_grad()
def evaluate(model,twin,act,cfg,args,out,start):
    assert 0<=args.start<args.start+args.eval<=10000
    ds=Moving_MNIST_Test(cfg)
    subset=torch.utils.data.Subset(ds,range(args.start,args.start+args.eval))
    stem=f'eval_{start}_{args.start}_{args.eval}'
    prior=out/(stem+'_partial.npy')
    rows=[]
    if prior.exists():
        rows=[np.load(prior)]
        subset=torch.utils.data.Subset(subset,range(len(rows[0]),len(subset)))
    begin=time.perf_counter()
    n=0 if not rows else len(rows[0])
    for i,(x,y) in enumerate(torch.utils.data.DataLoader(subset,batch_size=args.batch),1):
        x,y=x.cuda(),y.cuda()
        for a in twin.policies:
            a.start(x)
        xx=x.repeat(2,1,1,1,1)
        pred,steps=model.rollout(xx,y.repeat(2,1,1,1,1),action_fn=act)
        pred=pred[:,9:]
        metrics=[]
        rates=torch.stack([(s[3]['actions']!=0).float().mean(1) for s in steps[9:]],1).mean(1)
        for a,u,rate in zip(twin.policies,pred.chunk(2),rates.chunk(2)):
            errors=(u-y).square().sum((2,3,4))
            scores=[np.mean([structural_similarity(j[0],k[0],data_range=1.) for j,k in zip(p,q)]) for p,q in zip(u.cpu().numpy(),y.cpu().numpy())]
            windows=torch.stack(a.ks,1)
            metrics.append(np.column_stack((errors.mean(1).cpu(),scores,windows.cpu(),rate.cpu(),errors.cpu(),a.total.cpu())))
        rows.append(np.stack(metrics,1))
        n+=len(x)
        if i%16==0 or n==args.eval or i==1:
            data=np.concatenate(rows)
            assert np.isfinite(data).all()
            np.save(out/(stem+'_writing.npy'),data)
            (out/(stem+'_writing.npy')).replace(prior)
            print('eval',n,'MSE',data[:,:,0].mean(0),'sec',round(time.perf_counter()-begin,1),flush=True)
    data=np.concatenate(rows)
    assert len(data)==args.eval
    result=dict(train=start,test=len(data),start=args.start)
    for j,key in enumerate(['joint','control']):
        a=data[:,j]
        result[key]=dict(mse=a[:,0].mean(),ssim=a[:,1].mean(),
            fraction=a[:,2:12].mean()/16,unique=len(np.unique(a[:,2:12],axis=0)),
            layer3_comm=a[:,12].mean(),mse_by_frame=a[:,13:23].mean(0).tolist(),
            windows_by_frame=a[:,2:12].mean(0).tolist(),high_fraction=float((a[:,23]==12).mean()))
    for j,name in enumerate(['mse','ssim']):
        delta=data[:,0,j]-data[:,1,j]
        half=1.96*delta.std(ddof=1)/math.sqrt(len(delta))
        result['joint_minus_control_'+name]=[delta.mean(),delta.mean()-half,delta.mean()+half]
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2))
    prior.replace(out/(stem+'.npy'))
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
