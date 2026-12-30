"""Two learned scheduling levels over the frozen token PPO. Run from any cwd."""
import random, json, argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from skimage.metrics import structural_similarity
from official_multilayer_model import OfficialMultiLayerSwinLSTM, OFFICIAL, SELECTED
from marl_common import MLP
from dataset import Moving_MNIST, Moving_MNIST_Test

ROOT = Path(__file__).resolve().parents[1] / 'outputs'
# Cap active tokens per layer. The first 9 conditioning steps always use original PPO.
OPTIONS = [(4, 6), (6, 4), (6, 8), (8, 6)]
NAMES = ['ppo', 'flat75', 'hierarchy']
def features(x):
    mass = x.mean((2,3,4))
    diff = x.diff(dim=1).abs().mean((2,3,4))
    return torch.stack([mass.mean(1), mass.std(1), diff.mean(1), diff.std(1),
                        diff[:,-1], mass[:,-1]], 1)

class Manager(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = nn.Linear(6,2)
        self.mid = nn.Linear(6,4)
        self.register_buffer('mu',torch.zeros(6))
        self.register_buffer('sd',torch.ones(6))

    def forward(self, x):
        z = (x-self.mu)/self.sd
        return self.high(z), self.mid(z).reshape(-1,2,2)

    def decide(self, x):
        h,m = self(x)
        budget = h.argmax(1)
        return 2*budget + m.argmax(2).gather(1,budget[:,None]).flatten()

def fit(x, mse, comm, price):
    # Full-feedback contextual bandit: integrate over both categorical policies.
    net = Manager().cuda()
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(1e-6))
    reward = -mse - price*comm
    advantage = reward - reward.mean(1, keepdim=True)
    advantage = advantage / advantage.std().clamp_min(1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=.03)
    for _ in range(150):
        h,m = net(x)
        logp = (h.log_softmax(1)[:,:,None]+m.log_softmax(2)).flatten(1)
        loss = (logp.exp()*(.08*logp-advantage)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print('train means',mse.mean(0).tolist(),comm.mean(0).tolist(),flush=True)
    return net.eval()

@torch.no_grad()
def rollout(model, actors, x, y, schedule):
    def act(lid, obs, t):
        b,n,d = obs.shape
        logits = actors[lid](obs.reshape(-1,d)).view(b,n,9)
        a = logits.argmax(-1)
        if schedule is not None and t >= 9:
            # Prefer tokens with strongest evidence for communication vs silence.
            margin = logits[:,:,1:].amax(2)-logits[:,:,0]
            rank = margin.argsort(1,descending=True).argsort(1)
            cap = schedule[:,int(t>=14),None]*n//8
            a = a.masked_fill(rank>=cap,0)
        return {'actions':a}
    pred, steps = model.rollout(x,y,action_fn=act)
    pred = pred[:,9:]
    rates = torch.stack([torch.stack([(s[i]['actions']!=0).float().mean(1)
                         for s in steps],1) for i in range(5)],2)
    err = (pred-y).square().sum((2,3,4)).mean(1)
    return pred,err,rates[:,9:].mean((1,2)),rates.mean((1,2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=int,default=128)
    p.add_argument('--test',type=int,default=128)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--price',type=float,default=.5)
    p.add_argument('--out',default='hierarchy_pilot')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--verify',action='store_true',help='Frozen pilot on clips starting at 128, with a shuffled control')
    args=p.parse_args()
    out=ROOT/'results'/args.out
    out.mkdir(parents=True,exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
    ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
    model.load_edge_state_dicts(ck['edges'])
    model.set_train_mode(False)
    actors=nn.ModuleList([MLP(d,128,9,tanh=True,zero_out=True) for _,d,_ in SELECTED])
    for a,s in zip(actors,ck['actors']):
        a.load_state_dict(s)
    actors.cuda().eval()
    opts=torch.tensor(OPTIONS,device='cuda')
    cfg=SimpleNamespace(num_frames_input=10,num_frames_output=10,image_size=(28,28),
        input_size=(64,64),step_length=.1,num_objects=[2],train_samples=[0,10000],
        train_data_dir=str(OFFICIAL/'data'/'train-images-idx3-ubyte.gz'),
        test_data_dir=str(OFFICIAL/'data'/'mnist_test_seq.npy'))
    cache=out/'train.pt'
    if args.verify:
        saved=torch.load(out/'manager.pt',map_location='cuda',weights_only=True)
        assert saved['options']==OPTIONS and saved['args']['price']==args.price
        net=Manager().cuda()
        net.load_state_dict(saved['manager'])
        net.eval()
        out=out/'verify'
        out.mkdir(exist_ok=True)
    elif args.resume:
        data=torch.load(cache,weights_only=True,map_location='cuda')
        assert len(data[0])==args.train
    else:
        train=Moving_MNIST(cfg,'train')
        batches=[]
        for i,(x,y) in enumerate(torch.utils.data.DataLoader(torch.utils.data.Subset(train,range(args.train)),batch_size=args.batch)):
            x,y=x.cuda(),y.cuda()
            runs=[rollout(model,actors,x,y,o.expand(len(x),2)) for o in opts]
            batches.append((features(x),torch.stack([r[1] for r in runs],1),torch.stack([r[2] for r in runs],1)))
            print('train batch',i+1,flush=True)
        data=[torch.cat(col) for col in zip(*batches)]
        torch.save(data,cache)
    if not args.verify: net=fit(*data,args.price)
    if not args.verify: torch.save(dict(manager=net.state_dict(),options=OPTIONS,args=vars(args)),out/'manager.pt')
    test=Moving_MNIST_Test(cfg)
    rows=[]
    start=128 if args.verify else 0
    names=NAMES+(['shuffled'] if args.verify else [])
    rng=np.random.default_rng(123)
    assert start+args.test <= len(test)
    for i,(x,y) in enumerate(torch.utils.data.DataLoader(torch.utils.data.Subset(test,range(start,start+args.test)),batch_size=args.batch)):
        x,y=x.cuda(),y.cuda()
        choice=net.decide(features(x))
        batch=[]
        plans=[None,torch.full_like(opts[choice],6),opts[choice]]
        shuffled=choice[rng.permutation(len(choice)).tolist()]
        if args.verify: plans.append(opts[shuffled])
        for k,schedule in enumerate(plans):
            pred,err,comm,all_comm=rollout(model,actors,x,y,schedule)
            ss=[np.mean([structural_similarity(a[0],b[0],data_range=1.) for a,b in zip(u,v)])
                for u,v in zip(pred.cpu().numpy(),y.cpu().numpy())]
            batch.append(np.column_stack([err.cpu(),ss,comm.cpu(),all_comm.cpu(),(shuffled if k==3 else choice).cpu()]))
        rows.append(np.stack(batch))
        print('test batch',i+1,flush=True)
    arr=np.concatenate(rows,axis=1)
    np.save(out/'paired.npy',arr)
    report=dict(start=start,args=vars(args),options_eighths=OPTIONS,counts=np.bincount(arr[-1,:,4].astype(int),minlength=4).tolist())
    for name,a in zip(names,arr):
        report[name]=dict(zip(['mse','ssim','forecast_comm','overall_comm'],a.mean(0)[:4]))
        report[name]['cost']=float((a[:,0]+args.price*a[:,2]).mean())
    for i in range(len(names)):
        if i==2: continue
        diff=arr[2,:,0]-arr[i,:,0]
        report['delta_vs_'+names[i]]=dict(mean=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(len(diff))))
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()

