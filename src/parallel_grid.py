"""Parallel parallel routing. The window and all-token message branches both read u.
Output is SwinSelected(u) + Message(u); the identity is counted only once.
"""
import train_joint as joint
from budget_search import *
SERIAL=OUT
OUT=ROOT/'results'/'parallel_grid'
OUT.mkdir(exist_ok=True)

class Parallel(s.Serial):
    def __init__(self):
        super().__init__()
        self.block.register_forward_pre_hook(self.remember)
    def remember(self,mod,args):
        self.u=args[0]
    def observe(self,mod,args):
        super().observe(mod,args)
        if self.model.runtime.t>=9:
            self.q=torch.arange(256,device='cuda').expand(len(args[0]),256)
            self.qs[-1]=self.q
    def combine(self,x,a):
        if self.model.runtime.t<9: return self.original(x,a)
        u=self.u
        # The aggregate computed by the serial helper contains one residual copy.
        verify=self.check
        self.check=False
        delta=super().combine(u,a)-u
        self.check=verify
        if verify:
            idx=self.ds[-1]
            assert idx.shape==(len(u),256,s.K)
            assert self.valid.expand(len(u),-1,-1).gather(2,idx).all()
            assert (idx.sort(-1).values.diff(dim=-1)>0).all()
            assert self.ws[-1].shape==(len(u),s.M)
            assert (self.ws[-1].sort(1).values.diff(dim=1)>0).all()
            inactive=torch.ones_like(u[:,:,0],dtype=torch.bool)
            inactive.scatter_(1,self.windows[self.ws[-1]].flatten(1),False)
            assert torch.equal(x[inactive],u[inactive])
            assert delta[inactive].abs().max()>0
        return x+delta

def build(m,k):
    s.M,s.K=m,k
    c=Parallel()
    return c,nn.ModuleList([c.block.block,c.model.wrappers[4].original])

def prepare():
    # Same starting BASELINE blocks, warm-up samples and optimizer settings as the serial sweep.
    selection=json.loads((SERIAL/'selection.json').read_text())
    win=selection['dynamic']
    (OUT/'selection.json').write_text(json.dumps(dict(dynamic=win,source='serial validation'),indent=2))
    m,k=win['M'],win['K']
    path=OUT/f'm{m}_k{k}.pt'
    if path.exists(): return
    seed(718)
    c,_=build(m,k)
    train=Moving_MNIST(cfg,'train')
    torch.backends.cuda.matmul.allow_tf32=True
    no=torch.optim.Adam(c.nnet.parameters(),lr=.0006)
    wo=torch.optim.Adam(c.wnet.parameters(),lr=.003)
    for i in range(128):
        x,y=batch(train)
        u=c.run(x.repeat(2,1,1,1,1),train=True,check=i==0)
        err=F.avg_pool2d((u-y.repeat(2,1,1,1,1)).square().flatten(0,1),4).view(32,10,256)
        policy_update(c,wo,no,err)
        if (i+1)%32==0: print('parallel warmup',(i+1)*16,flush=True)
    torch.save(dict(n=c.nnet.state_dict(),w=c.wnet.state_dict(),M=m,K=k,train=2048),path)

def load():
    data=torch.load(OUT/'joint_50000.pt',weights_only=True)
    c,blocks=build(data['M'],data['K'])
    blocks.load_state_dict(data['blocks'])
    c.wnet.load_state_dict(data['w'])
    c.nnet.load_state_dict(data['n'])
    return c

if __name__=='__main__':
    import sys
    if '--eval' in sys.argv:
        import evaluate_model
        evaluate_model.OUT=OUT
        evaluate_model.run(load(),'joint')
    else:
        prepare()
        joint.OUT=OUT
        joint.build=build
        joint.main()

