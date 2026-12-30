"""Online hierarchical PPO for an unshifted decoder block. Frozen token PPO."""
from hierarchy_windows import (ROOT, OFFICIAL, SELECTED, Moving_MNIST, Moving_MNIST_Test,
    OfficialMultiLayerSwinLSTM, MLP, SparseBlock, state)
from types import SimpleNamespace
from pathlib import Path
import random, time, json, argparse
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from skimage.metrics import structural_similarity

OUT=ROOT/'results'/'hierarchy_v4'
def policy(d,k):
    m=nn.Sequential(nn.Linear(d,32),nn.Tanh(),nn.Linear(32,k))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m.cuda()

class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.high=policy(10,2)
        self.mid=policy(9,3)
        self.register_buffer('mu',torch.zeros(10,device='cuda'))
        self.register_buffer('sd',torch.ones(10,device='cuda'))

    def draw(self,net,x,mask):
        logits=net(x).masked_fill(~mask,-1e8)
        dist=Categorical(logits=logits,validate_args=False)
        a=dist.sample() if self.training else logits.argmax(-1)
        return a,(x,mask,a,dist.log_prob(a))

    def start(self,x):
        z=((state(x)-self.mu)/self.sd).clamp(-4,4)
        a,self.top=self.draw(self.high,z,torch.ones(len(x),2,dtype=torch.bool,device=x.device))
        self.remaining=8+4*a
        self.total=self.remaining.clone()
        self.records=[]
        self.ks=[]

    def step(self,f,prev,t):
        # Only the last observed frame or prior predictions are visible.
        delta=(f-prev).abs()
        avg=lambda v:v.mean((1,2,3))
        z=torch.stack([avg(f)*15,avg(delta)*15,avg(f*(1-f))*80,
            avg((f>.2).float())*12,delta.flatten(1).amax(1),
            torch.full_like(avg(f),t/9),self.total/10-1,
            (self.remaining-(10-t)*self.total/10)/3,self.remaining/12],1)
        # Soft tracking: all actions remain feasible even in the final frame.
        a,rec=self.draw(self.mid,z,torch.ones(len(f),3,device=f.device,dtype=torch.bool))
        self.remaining=self.remaining-a
        self.records.append(rec)
        self.ks.append(8+4*a)
        return self.ks[-1]

class OnlineBlock(SparseBlock):
    def observe(self,module,args):
        t=self.runtime.t-9
        if t>=0 and self.agent is not None:
            n=len(self.agent.total)
            k=self.agent.step(args[0][:n],self.prev[:n],t)
            if len(args[0])==2*n:
                k=torch.cat((k,torch.full_like(k,12)))
            self.plan=k[:,None].expand(-1,2)
        super().observe(module,args)

def ppo(net,rec,adv):
    x,mask,a,old=rec
    d=Categorical(logits=net(x).masked_fill(~mask,-1e8),validate_args=False)
    ratio=(d.log_prob(a)-old).exp()
    adv=adv.clamp(-3,3)
    return -torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()-.025*d.entropy().mean()

def update(agent,opt,err,base,price):
    ks=torch.stack(agent.ks,1)
    # A cost per executed window plus soft deviation from the manager's pace.
    cost=ks.float()/16-.75
    target=(agent.total.float()/40-.25)[:,None]
    deviation=(cost-target).cumsum(1)
    r=base-err-price*cost
    hi=r.mean(1)
    shaped=r-.12*deviation.square()
    lo=shaped.clone()
    for t in range(8,-1,-1):
        lo[:,t]+=.90*lo[:,t+1]
    lo=(lo-lo.mean(0))/lo.std(0).clamp_min(.05)
    hi=(hi-hi.mean())/hi.std().clamp_min(.02)
    mid=tuple(torch.stack(c,1) for c in zip(*agent.records))
    for _ in range(4):
        loss=ppo(agent.high,agent.top,hi)+ppo(agent.mid,mid,lo)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(),.5)
        opt.step()
    return max(0.,price+.25*(float(ks.float().mean()/16)-.75))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=int,default=10240)
    p.add_argument('--test',type=int,default=1024)
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--compare-early',action='store_true')
    args=p.parse_args()
    if args.compare_early:
        args.eval_only=True
    assert args.train%16==0 and args.test<=8336
    OUT.mkdir(parents=True,exist_ok=True)
    random.seed(407)
    np.random.seed(407)
    torch.manual_seed(407)
    agent=Agent()
    opt=torch.optim.Adam(agent.parameters(),lr=.001)
    model=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
    ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
    model.load_edge_state_dicts(ck['edges'])
    target=model.wrappers[3]
    block=OnlineBlock(target.original,model.runtime)
    target.original=block
    model.base.Downsample.register_forward_pre_hook(block.observe)
    model.eval()
    actors=nn.ModuleList([MLP(d,128,9,tanh=True,zero_out=True) for _,d,_ in SELECTED])
    for a,s in zip(actors,ck['actors']):
        a.load_state_dict(s)
    actors.cuda().eval()
    def act(i,x,t):
        return {'actions':actors[i](x.flatten(0,1)).reshape(*x.shape[:2],9).argmax(-1)}
    cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
        input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
        train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
        test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))

    @torch.no_grad()
    def run(mode):
        block.agent=agent if mode=='ppo' else None
        block.plan=None
        if mode=='ppo': agent.start(x)
        if mode=='fixed': block.plan=torch.full((len(x),2),12,device=x.device)
        pred=model.rollout(x,y,action_fn=act)[0][:,9:]
        return pred,(pred-y).square().sum((2,3,4))

    @torch.no_grad()
    def paired(x,y):
        # Share the conditioning pass, then forecast PPO and fixed jointly.
        rt=model.runtime
        rt.dense=False
        rt.action_fn=act
        block.agent=None
        block.plan=None
        down,up=[None,None],[None,None]
        def step(f,t,d,u):
            rt.t=t
            rt.step_infos={}
            d,h=model.base.Downsample(f,d)
            u,out=model.base.Upsample(h,u)
            return d,u,out
        for t in range(9):
            down,up,_=step(x[:,t],t,down,up)
        def twice(v):
            if torch.is_tensor(v): return torch.cat((v,v))
            return type(v)(twice(a) for a in v)
        down,up=twice(down),twice(up)
        cur=twice(x[:,-1])
        block.prev=twice(block.prev)
        block.agent=agent
        agent.start(x)
        errors=[]
        for t in range(10):
            down,up,cur=step(cur,t+9,down,up)
            errors.append((cur-twice(y[:,t])).square().sum((1,2,3)))
        return torch.stack(errors,1).chunk(2)

    start=time.perf_counter()
    price=.25
    if not args.eval_only:
        ds=Moving_MNIST(cfg,'train')
        # Calibration uses only generated training sequences.
        agent.mu.copy_(state(torch.stack([ds[i][0] for i in range(128)]).cuda()).mean(0))
        agent.sd.copy_(state(torch.stack([ds[i][0] for i in range(128)]).cuda()).std(0).clamp_min(.0001))
        log=[]
        for i,(x,y) in enumerate(torch.utils.data.DataLoader(torch.utils.data.Subset(ds,range(args.train)),batch_size=16),1):
            x,y=x.cuda(),y.cuda()
            err,base=paired(x,y)
            if i==1:
                _,check=run('fixed')
                print('fixed batch check',float((check-base).abs().max()))
                torch.testing.assert_close(check,base,rtol=.001,atol=.002)
            price=update(agent,opt,err,base,price)
            log.append([i,float(base.mean()),float(err.mean()),float(torch.stack(agent.ks).float().mean()/16),price])
            if i==1 or i%8==0 or i*16==args.train:
                print('train',i*16,'seconds',round(time.perf_counter()-start,1),'last8',np.mean(log[-8:],0).round(4),flush=True)
                torch.save(dict(agent=agent.state_dict(),price=price,n=i*16),OUT/f'policy_{i*16}.pt')
                np.savetxt(OUT/'training.csv',log,delimiter=',',header='batch,fixed,ppo,window_fraction,price')
    if args.compare_early:
        final=np.load(OUT/f'test_{args.train}_{args.test}.npy')
    step=2048 if args.compare_early else args.train
    saved=torch.load(OUT/f'policy_{step}.pt',weights_only=True)
    agent.load_state_dict(saved['agent'])
    agent.eval()
    ds=Moving_MNIST_Test(cfg)
    names=['ppo'] if args.compare_early else ['full','fixed','ppo']
    rows=[]
    for i,(x,y) in enumerate(torch.utils.data.DataLoader(torch.utils.data.Subset(ds,range(1664,1664+args.test)),batch_size=16),1):
        x,y=x.cuda(),y.cuda()
        batch={}
        for mode in np.random.permutation(names):
            torch.cuda.synchronize()
            tick=time.perf_counter()
            pred,err=run(mode)
            torch.cuda.synchronize()
            ms=(time.perf_counter()-tick)*1000
            ss=[np.mean([structural_similarity(a[0],b[0],data_range=1.) for a,b in zip(u,v)]) for u,v in zip(pred.cpu().numpy(),y.cpu().numpy())]
            batch[mode]=np.column_stack((err.mean(1).cpu(),ss,np.full(len(x),ms)))
        ks=torch.stack(agent.ks,1)
        assert ((ks==8)|(ks==12)|(ks==16)).all()
        rows.append(np.column_stack([batch[m] for m in names]+[ks.cpu()]))
        if i%8==0 or i==1:
            print('test',i*16,'seconds',round(time.perf_counter()-start,1),flush=True)
            if not args.compare_early: np.save(OUT/'test_partial.npy',np.concatenate(rows))
    a=np.concatenate(rows)
    if args.compare_early:
        d=final[:,6]-a[:,0]
        sd=d.std(ddof=1)/np.sqrt(len(d))
        diff=dict(early_mse=a[:,0].mean(),early_ssim=a[:,1].mean(),early_fraction=a[:,3:].mean()/16,
                  early_unique=len(np.unique(a[:,3:],axis=0)),final_minus_early=d.mean(),
                  ci95=[d.mean()-1.96*sd,d.mean()+1.96*sd],n=len(d))
        print(json.dumps(diff,indent=2))
        np.save(OUT/f'early_{args.test}.npy',a)
        (OUT/f'scale_{args.train}_{args.test}.json').write_text(json.dumps(diff,indent=2))
        return
    np.save(OUT/f'test_{args.train}_{args.test}.npy',a)
    report=dict(n_train=saved['n'],n_test=len(a),start=1664,ppo_window_fraction=a[:,9:].mean()/16,
        avg_windows_per_step=a[:,9:].mean(0).tolist(),below_75=int((a[:,9:].sum(1)<120).sum()),
        unique_schedules=len(np.unique(a[:,9:],axis=0)))
    for j,m in enumerate(names):
        diff=a[:,6]-a[:,j*3]
        report[m]=dict(mse=a[:,3*j].mean(),ssim=a[:,3*j+1].mean(),batch_ms=np.median(a[::16,j*3+2]),
                       ppo_minus_mse=diff.mean(),se=diff.std(ddof=1)/np.sqrt(len(a)))
    print(json.dumps(report,indent=2))
    (OUT/f'results_{args.train}_{args.test}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()



