"""Counterfactual window budget experiments on one unshifted decoder block."""
from hierarchical_routing import (ROOT, OFFICIAL, SELECTED, Moving_MNIST,
    Moving_MNIST_Test, OfficialMultiLayerSwinLSTM, MLP, features)
from official_dual_internal import partition_windows, reverse_windows
from types import SimpleNamespace
import torch
from torch import nn
import numpy as np
import random, time
from skimage.metrics import structural_similarity

OUT = ROOT / 'results' / 'hierarchy_windows'
PLANS = [(8,12),(12,8),(12,16),(16,12),(12,12),None]
START = 384

def state(x):
    grid = nn.functional.avg_pool2d(x.flatten(0,1),16).reshape(len(x),10,16)
    moving = grid.diff(dim=1).abs()
    return torch.cat([features(x), (grid>.01).float().mean(2)[:,[0,-1]],
                      moving.mean((1,2))[:,None],grid[:,-1].amax(1,keepdim=True)],1)

class SparseBlock(nn.Module):
    def __init__(self,block,runtime):
        super().__init__()
        assert block.shift_size==0 and block.window_size==4
        self.block=block
        self.runtime=runtime
        self.plan=None

    def observe(self,module,args):
        frame=args[0]
        if self.runtime.t>=9 and self.plan is not None:
            score=frame.abs()+(frame-self.prev).abs()
            self.order=nn.functional.avg_pool2d(score,16).flatten(1).argsort(descending=True)
        self.prev=frame

    def forward(self,x,hx=None):
        t=self.runtime.t
        b=self.block
        if t<9 or self.plan is None:
            return b(x,hx)
        n,_,d=x.shape
        def windows(z):
            return partition_windows(z.reshape(n,16,16,d),4)
        # A tensor plan supports different per-video decisions in one batch.
        k=self.plan[:,int(t>=14)]
        keep=self.order.argsort(1)<k[:,None]
        idx=keep.flatten().nonzero().flatten()
        w=windows(x)
        residual=w[idx]
        z=b.norm1(residual)
        if hx is not None:
            z=b.red(torch.cat([z,b.norm1(windows(hx)[idx])],-1))
        z=residual+b.attn(z,mask=None)
        z=z+b.mlp(b.norm2(z))
        result=w.index_copy(0,idx,z)
        return reverse_windows(result,4,16,16).reshape_as(x)

@torch.no_grad()
def main(live=False):
    random.seed(77)
    np.random.seed(77)
    torch.manual_seed(77)
    OUT.mkdir(parents=True,exist_ok=True)
    model=OfficialMultiLayerSwinLSTM(OFFICIAL/'Pretrained'/'trained_model_state_dict').cuda()
    ck=torch.load(ROOT/'checkpoints'/'official_multilayer5_long_ppo.pt',map_location='cpu',weights_only=False)
    model.load_edge_state_dicts(ck['edges'])
    target=model.wrappers[3]
    block=SparseBlock(target.original,model.runtime)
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
    for split in ['train','test']:
        training=split=='train'
        if live and training:
            continue
        if live:
            from fit_window_policy import choose, OPTIONS
            checks=[]
        ds=Moving_MNIST(cfg,'train') if training else Moving_MNIST_Test(cfg)
        ids=range(256) if training else range(START,START+256)
        for i,(x,y) in enumerate(torch.utils.data.DataLoader(torch.utils.data.Subset(ds,ids),batch_size=16)):
            path=OUT/f'{split}_{i:02}.npz'
            if live:
                x,y=x.cuda(),y.cuda()
                torch.cuda.synchronize()
                begin=time.perf_counter()
                actions=choose(state(x).cpu().numpy())
                block.plan=torch.as_tensor(OPTIONS[actions],device='cuda')
                pred=model.rollout(x,y,action_fn=act)[0][:,9:]
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-begin)*1000
                actual=(pred-y).square().sum((2,3,4)).cpu().numpy()
                expected=np.load(path)['mse'][np.arange(len(x)),actions]
                checks.append([elapsed,actual.mean(),np.abs(expected-actual).max()])
                print('live',i,checks[-1],flush=True)
                np.savetxt(OUT/'live.csv',checks,delimiter=',',header='batch_ms,mse,max_abs_frame_mse_diff')
                continue
            if path.exists(): continue
            x,y=x.cuda(),y.cuda()
            if training and i==0:
                block.plan=None
                ref=model.rollout(x,y,action_fn=act)[0]
                block.plan=torch.full((len(x),2),16,device='cuda')
                same=model.rollout(x,y,action_fn=act)[0]
                print('full max abs',float((same-ref).abs().max()))
                torch.testing.assert_close(ref,same,atol=1e-5,rtol=1e-5)
            errors,ss,times=[],[],[]
            for j in np.random.permutation(len(PLANS)):
                p=PLANS[j]
                block.plan=None if p is None else torch.tensor(p,device='cuda').expand(len(x),2)
                torch.cuda.synchronize()
                start=time.perf_counter()
                pred=model.rollout(x,y,action_fn=act)[0][:,9:]
                torch.cuda.synchronize()
                times.append((j,(time.perf_counter()-start)*1000))
                errors.append((j,(pred-y).square().sum((2,3,4)).cpu().numpy()))
                if not training:
                    ss.append((j,[np.mean([structural_similarity(a[0],b[0],data_range=1.)
                         for a,b in zip(u,v)]) for u,v in zip(pred.cpu().numpy(),y.cpu().numpy())]))
            mse=np.stack([a for _,a in sorted(errors)],1)
            np.savez(path,x=state(x).cpu().numpy(),mse=mse,ssim=np.array([s for _,s in sorted(ss)]).T,
                     ms=np.array([v for _,v in sorted(times)]))
            print(split,i,mse.mean((0,2)).round(3),flush=True)

if __name__=='__main__':
    import sys
    main('--live' in sys.argv)

