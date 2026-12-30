"""Fixed-cardinality serial PPO: window subset, local Swin, then neighbor subset."""
from paired_training import (ROOT,OFFICIAL,SELECTED,MLP,Moving_MNIST,Moving_MNIST_Test,
    OfficialMultiLayerSwinLSTM,SparseBlock,fast_edge,SimpleNamespace,structural_similarity)
from decoder_baselines import OUT as BASELINE
import torch, random, argparse, json, time
from torch import nn
from torch.nn import functional as F
import numpy as np

OUT=ROOT/'results'/'routing'
M,K=8,3
MODES=('fixed','random','window','neighbor','both','motion')

def ordered_logp(scores,actions):
    """Plackett-Luce log probability of ordered draws without replacement."""
    used=F.one_hot(actions,scores.size(-1))
    past=(used.cumsum(-2)-used).bool()
    logp=scores.unsqueeze(-2).masked_fill(past,-1e8).log_softmax(-1)
    return logp.gather(-1,actions.unsqueeze(-1)).squeeze(-1).sum(-1)

def order(scores,explore):
    if explore:
        scores=scores-torch.empty_like(scores).exponential_().clamp_min(1e-12).log()
    return scores.argsort(-1,descending=True)

def fit(net,opt,records,adv):
    x,bias,a,old=[torch.stack(z,1).flatten(0,adv.ndim-1) for z in zip(*records)]
    adv=adv.flatten()
    adv=(adv/adv.std().clamp_min(1e-7)).clamp(-4,4)
    for _ in range(4):
        idx=torch.randperm(len(adv),device='cuda')[:4096]
        logits=net(x[idx]).squeeze(-1)+bias[idx]
        lp=ordered_logp(logits,a[idx])
        ratio=(lp-old[idx]).exp()
        v=adv[idx]
        loss=-torch.minimum(ratio*v,ratio.clamp(.8,1.2)*v).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        opt.step()

class Serial:
    def __init__(self):
        self.model=m=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
        ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
        m.load_edge_state_dicts(ck['edges'])
        nn.ModuleList([m.wrappers[i].original for i in (3,4)]).load_state_dict(
            torch.load(BASELINE/'two_blocks_50000.pt',map_location='cpu',weights_only=True))
        self.actors=nn.ModuleList([MLP(d,128,9,tanh=True,zero_out=True) for _,d,_ in SELECTED])
        for a,s in zip(self.actors,ck['actors']): a.load_state_dict(s)
        self.actors.cuda().eval().requires_grad_(False)
        for w,(_,_,h) in zip(m.wrappers,SELECTED): fast_edge(w.edge,h)
        target=m.wrappers[3]
        self.block=target.original=SparseBlock(target.original,m.runtime)
        m.base.Downsample.register_forward_pre_hook(self.observe)
        m.eval().requires_grad_(False)
        self.edge=target.edge
        self.original=self.edge.sparse_forward
        self.edge.sparse_forward=self.combine
        pos=torch.arange(256,device='cuda')[:,None]
        dy,dx=self.edge.all_offsets[1:].unbind(1)
        y,x=pos//16+dy,pos%16+dx
        self.valid=(x>=0)&(x<16)&(y>=0)&(y<16)
        self.index=(y*16+x).clamp(0,255)
        self.windows=pos.view(4,4,4,4).transpose(1,2).reshape(16,16)
        self.which=(pos//16//4*4+(pos%16)//4).flatten()
        # Fixed checkerboard windows and fixed direction priority with boundary fallback.
        self.fixed_w=torch.tensor([0,2,5,7,8,10,13,15,1,3,4,6,9,11,12,14],device='cuda')
        self.fixed_n=torch.tensor([4.,8.,3.,5.,7.,2.,6.,1.],device='cuda')
        self.wnet=nn.Sequential(nn.Linear(6,32),nn.Tanh(),nn.Linear(32,1)).cuda()
        self.nnet=nn.Sequential(nn.Linear(256,64),nn.Tanh(),nn.Linear(64,8)).cuda()

    def observe(self,mod,args):
        f=args[0]
        b=self.block
        b.plan=None
        if self.model.runtime.t<9:
            b.prev=f
            return
        diff=(f-b.prev).abs()
        b.prev=f
        u=torch.cat([f,diff,f*(1-f)],1)
        z=torch.cat([F.avg_pool2d(u,16)*5,F.max_pool2d(u,16)],1).flatten(2).transpose(1,2)
        logits=self.wnet(z).squeeze(-1)
        if self.mode in ('both','window'):
            ids=order(logits,self.train)
        elif self.mode=='random':
            ids=order(torch.zeros_like(logits),True)
        elif self.mode=='motion':
            ids=order(z[:,:,0]+z[:,:,1],False)
        else:
            ids=self.fixed_w.expand(len(f),-1)
        a=ids[:,:M]
        if self.train:
            self.wrec.append((z,torch.zeros_like(logits),a,ordered_logp(logits,a)))
        b.plan=ids.new_full((len(f),2),M)
        b.order=ids
        self.q=self.windows[a].flatten(1)
        self.ws.append(a)
        self.qs.append(self.q)

    def act(self,i,x,t):
        if i==3 and t>=9:
            return {'actions':self.q}
        return {'actions':self.actors[i](x).argmax(-1)}

    def combine(self,x,a):
        if self.model.runtime.t<9:
            return self.original(x,a)
        # x already contains updated selected windows plus residuals everywhere else.
        batch=torch.arange(len(x),device=x.device)[:,None]
        q=x[batch,self.q]
        valid=self.valid[self.q]
        bias=torch.zeros_like(valid,dtype=x.dtype).masked_fill(~valid,-1e8)
        if self.mode in ('neighbor','both','motion'):
            logits=self.nnet(q)+bias
        elif self.mode=='random':
            logits=bias
        else:
            logits=self.fixed_n+bias
        dirs=order(logits,self.train or self.mode=='random')[:,:,:K]
        if self.train:
            self.nrec.append((q,bias,dirs,ordered_logp(logits,dirs)))
        src=self.index[self.q.unsqueeze(-1),dirs]
        self.srcs.append(src)
        self.ds.append(dirs)
        e=self.edge
        neighbors=x[batch.unsqueeze(-1),src]
        gate=torch.sigmoid((e.q(q).unsqueeze(2)*e.k(neighbors)).sum(-1,keepdim=True)/16)
        msg=e.out(gate*F.gelu(e.v(neighbors))).mean(2)
        result=x.clone()
        result[batch,self.q]=q+msg
        if self.check:
            assert valid.gather(-1,dirs).all()
            assert (dirs.sort(-1).values.diff(dim=-1)>0).all()
            keep=torch.zeros_like(x[:,:,0],dtype=torch.bool).scatter_(1,self.q,True)
            assert (keep.sum(1)==16*M).all()
            assert torch.equal(x[~keep],result[~keep])
            assert torch.equal(self.which[self.q],self.ws[-1].repeat_interleave(16,1))
        return result

    @torch.no_grad()
    def run(self,x,mode='both',train=False,check=False):
        self.mode,self.train,self.check=mode,train,check
        self.ws,self.qs,self.srcs,self.ds=[],[],[],[]
        self.wrec,self.nrec=[],[]
        y=self.model.rollout(x,torch.empty_like(x),action_fn=self.act)[0][:,9:]
        assert len(self.ws)==len(self.ds)==10
        return y

def returns(r,g):
    out=r.clone()
    for i in range(8,-1,-1): out[:,i]+=g*out[:,i+1]
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=int,default=2048)
    p.add_argument('--test',type=int,default=512)
    p.add_argument('--start',type=int,default=5000)
    p.add_argument('--eval-only',action='store_true')
    args=p.parse_args()
    assert 0<=args.start and args.start+args.test<=10000 and args.train%16==0
    OUT.mkdir(parents=True,exist_ok=True)
    random.seed(718)
    np.random.seed(718)
    torch.manual_seed(718)
    c=Serial()
    cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
        input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
        train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
        test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))
    begin=time.perf_counter()
    if not args.eval_only:
        train=Moving_MNIST(cfg,'train')
        no=torch.optim.Adam(c.nnet.parameters(),lr=.0006)
        wo=torch.optim.Adam(c.wnet.parameters(),lr=.003)
        log=[]
        torch.backends.cuda.matmul.allow_tf32=True
        for i in range(16,args.train+1,16):
            x,y=[torch.stack(v).cuda() for v in zip(*(train[0] for _ in range(16)))]
            # Two independent sampled trajectories per training clip, each as the other's baseline.
            pred=c.run(x.repeat(2,1,1,1,1),train=True,check=i==16)
            error=F.avg_pool2d((pred-y.repeat(2,1,1,1,1)).square().flatten(0,1),4).view(len(pred),10,256)
            diff=error.roll(16,0)-error
            wa=returns(diff.mean(2),.9)
            na=returns(diff,.65).gather(2,torch.stack(c.qs,1))
            fit(c.wnet,wo,c.wrec,wa)
            fit(c.nnet,no,c.nrec,na)
            log.append([i,float(error.mean()*4096)])
            if i==16 or i%256==0 or i==args.train:
                print('train',i,'sec',round(time.perf_counter()-begin,1),'mse',np.mean(log[-16:],0)[1],flush=True)
                torch.save(dict(n=c.nnet.state_dict(),w=c.wnet.state_dict(),M=M,K=K,train=i),OUT/f'policy_{i}.pt')
                np.savetxt(OUT/'train.csv',log,delimiter=',',header='n,mse')
    torch.backends.cuda.matmul.allow_tf32=False
    load_policy(c,args.train)
    from evaluate_serial import evaluate
    evaluate(c,cfg,args)

def load_policy(c,n=2048):
    saved=torch.load(OUT/f'policy_{n}.pt',weights_only=True)
    assert (M,K)==(saved['M'],saved['K'])
    c.nnet.load_state_dict(saved['n'])
    c.wnet.load_state_dict(saved['w'])
    return c

if __name__=='__main__':
    main()

