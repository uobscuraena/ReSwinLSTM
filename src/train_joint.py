"""Joint fine-tuning for the lowest validation MSE among genuinely dynamic window choices."""
from budget_search import *
import argparse

def build(m,k):
    s.M,s.K=m,k
    c=s.Serial()
    return c,nn.ModuleList([c.block.block,c.model.wrappers[4].original])

def load():
    data=torch.load(OUT/'joint_50000.pt',weights_only=True)
    c,blocks=build(data['M'],data['K'])
    blocks.load_state_dict(data['blocks'])
    c.wnet.load_state_dict(data['w'])
    c.nnet.load_state_dict(data['n'])
    return c

def paired(c,x,y,check):
    # Shared conditioning before prediction. Both branches sample fresh actions.
    c.mode='both'
    c.train=True
    c.check=check
    c.ws,c.qs,c.srcs,c.ds=[],[],[],[]
    c.wrec,c.nrec=[],[]
    model=c.model
    rt=model.runtime
    rt.dense=False
    rt.action_fn=c.act
    down,up=[None,None],[None,None]
    def double(a):
        if torch.is_tensor(a): return torch.cat([a,a])
        return type(a)(double(v) for v in a)
    errors=[]
    for t in range(19):
        rt.t=t
        rt.step_infos={}
        with torch.no_grad():
            if t<9: frame=x[:,t]
            if t==9:
                frame=double(x[:,9])
                down=double(down)
                up=double(up)
                c.block.prev=double(c.block.prev)
            down,z=model.base.Downsample(frame,down)
        with torch.set_grad_enabled(t>=9):
            up,pred=model.base.Upsample(z,up)
            frame=pred.detach()
            up=[tuple(v.detach() for v in pair) for pair in up]
            if t<9: continue
            sq=(pred-double(y[:,t-9])).square()
            errors.append(F.avg_pool2d(sq.detach(),4).flatten(1))
            # Use detached on-policy observations and old probabilities for multiple PPO epochs.
            c.nrec[-1]=tuple(v.detach() for v in c.nrec[-1])
            (sq.sum()/len(frame)/10).backward()
    return torch.stack(errors,1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    seed(719)
    win=json.loads((OUT/'selection.json').read_text())['dynamic']
    m,k=win['M'],win['K']
    c,blocks=build(m,k)
    blocks.requires_grad_(True)
    no=torch.optim.Adam(c.nnet.parameters(),lr=.00006)
    wo=torch.optim.Adam(c.wnet.parameters(),lr=.00015)
    body=torch.optim.AdamW(blocks.parameters(),lr=2e-6,weight_decay=.001)
    opts=[no,wo,body]
    checkpoint=OUT/'joint_latest.pt'
    if not args.resume and checkpoint.exists(): raise RuntimeError('Pass --resume')
    saved=torch.load(checkpoint if args.resume else OUT/f'm{m}_k{k}.pt',map_location='cpu',weights_only=False)
    assert (m,k)==(saved['M'],saved['K'])
    c.nnet.load_state_dict(saved['n'])
    c.wnet.load_state_dict(saved['w'])
    start=0
    if args.resume:
        blocks.load_state_dict(saved['blocks'])
        for o,v in zip(opts,saved['opts']): o.load_state_dict(v)
        random.setstate(saved['random'])
        np.random.set_state(saved['np'])
        torch.cuda.set_rng_state(saved['cuda'])
        start=saved['step']
    def weights(net):
        return torch.cat([p.flatten().detach() for p in net.parameters()])
    parts=[*blocks,c.wnet,c.nnet]
    initial=[weights(g) for g in parts]
    ds=Moving_MNIST(cfg,'train')
    torch.backends.cuda.matmul.allow_tf32=True
    log=open(OUT/'joint.csv','a',buffering=1)
    if not start: print('n,mse,seconds',file=log)
    print('start',m,k,start,flush=True)
    begin=time.perf_counter()
    for i in range(start+16,50001,16):
        x,y=batch(ds)
        body.zero_grad()
        err=paired(c,x,y,i==start+16)
        nn.utils.clip_grad_norm_(blocks.parameters(),1.,error_if_nonfinite=True)
        body.step()
        policy_update(c,wo,no,err)
        elapsed=time.perf_counter()-begin
        print(i,float(err.mean()*4096),elapsed,sep=',',file=log)
        if i==start+16 or i%512==0 or i==50000:
            diff=[float((weights(g)-v).norm()) for g,v in zip(parts,initial)]
            print('joint',i,round(elapsed,1),np.round(diff,6),flush=True)
            assert min(diff)>0 and np.isfinite(diff).all()
            state=dict(M=m,K=k,n=c.nnet.state_dict(),w=c.wnet.state_dict(),blocks=blocks.state_dict(),step=i)
            torch.save(dict(**state,opts=[o.state_dict() for o in opts],random=random.getstate(),
                       np=np.random.get_state(),cuda=torch.cuda.get_rng_state()),OUT/'saving.pt')
            (OUT/'saving.pt').replace(checkpoint)
            if i%10240==0 or i==50000: torch.save(state,OUT/f'joint_{i}.pt')
    log.close()

if __name__=='__main__': main()

