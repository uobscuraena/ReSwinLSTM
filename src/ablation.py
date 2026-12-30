"""Matched inference ablation on the same 512 Moving MNIST clips."""
from train_joint import load, cfg, Moving_MNIST_Test, torch, np, s, structural_similarity
import json

def main():
    torch.manual_seed(719)
    model = load()
    assert (s.M, s.K) == (12, 3)
    clips = torch.utils.data.Subset(Moving_MNIST_Test(cfg), range(5000, 5512))
    modes = ('fixed', 'neighbor', 'window', 'both')
    scores = {name: [] for name in modes}
    for i, (x, y) in enumerate(torch.utils.data.DataLoader(clips, batch_size=16)):
        x, y = x.cuda(), y.cuda()
        for mode in modes:
            pred = model.run(x, mode=mode, check=(i == 0))
            mse = (pred-y).square().sum((2,3,4)).mean(1).cpu().numpy()
            for value, a, b in zip(mse, pred.cpu().numpy(), y.cpu().numpy()):
                sim = np.mean([structural_similarity(u[0], v[0], data_range=1.) for u,v in zip(a,b)])
                scores[mode].append([float(value),float(sim)])
        if i % 4 == 3:
            print('clips:', (i+1)*16, flush=True)
    report = {}
    for mode, rows in scores.items():
        a = np.array(rows)
        diff = a[:,0]-np.array(scores['both'])[:,0]
        margin = 1.96 * diff.std(ddof=1) / np.sqrt(len(rows))
        report[mode] = dict(mse=a[:,0].mean(), ssim=a[:,1].mean(), delta=diff.mean(),
                            ci95=[diff.mean()-margin,diff.mean()+margin])
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
