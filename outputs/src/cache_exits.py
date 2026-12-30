"""Cache per-sample quality for every exit and input-derived policy features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import SwinLSTMAdaptive
from train_backbone import MovingData


def input_features(inputs: torch.Tensor) -> torch.Tensor:
    """Ten causal features computed only from the ten observed frames."""
    x = inputs.float()  # B,10,1,64,64
    mean = x.mean((1, 2, 3, 4))
    std = x.std((1, 2, 3, 4), unbiased=False)
    diff = (x[:, 1:] - x[:, :-1]).abs()
    mean_diff = diff.mean((1, 2, 3, 4))
    std_diff = diff.std((1, 2, 3, 4), unbiased=False)
    bright_area = (x > 0.05).float().mean((1, 2, 3, 4))
    gx = (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs().mean((1, 2, 3, 4))
    gy = (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs().mean((1, 2, 3, 4))
    grad = gx + gy
    # Energy-weighted centroid movement is a compact measure of motion speed.
    denom = x.sum((2, 3, 4)).clamp_min(1e-6)
    grid = torch.arange(64, device=x.device, dtype=x.dtype)
    cx = (x.sum((2, 4)) * grid).sum(-1) / denom  # B,10
    cy = (x.sum((2, 3)) * grid).sum(-1) / denom
    cx_var = cx.var(1, unbiased=False) / 64.0
    cy_var = cy.var(1, unbiased=False) / 64.0
    total_energy_var = x.sum((2, 3, 4)).var(1, unbiased=False)
    return torch.stack([mean, std, mean_diff, std_diff, bright_area,
                        grad, cx_var, cy_var, total_energy_var], dim=1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location=args.device,
                      weights_only=False)
    cfg = ckpt["args"]
    model = SwinLSTMAdaptive(
        dim=cfg["dim"], patch=cfg["patch"], heads=cfg["heads"],
        ws=cfg["window"], max_blocks=cfg["max_blocks"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    dataset = MovingData(args.data)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True)
    depths = list(model.valid_depths)
    all_losses, all_features, all_family = [], [], []
    for inputs, targets, family in loader:
        inputs, targets = inputs.to(args.device), targets.to(args.device)
        all_features.append(input_features(inputs).cpu())
        all_family.append(family.cpu())
        losses = []
        for k in depths:
            pred = model.rollout(inputs, targets, depth=k)
            future = pred[:, inputs.shape[1] - 1:]
            per_sample = (future - targets).square().mean((1, 2, 3, 4))
            losses.append(per_sample.cpu())
        all_losses.append(torch.stack(losses, dim=1))
    losses = torch.cat(all_losses).numpy()
    features = torch.cat(all_features).numpy()
    family = torch.cat(all_family).numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, losses=losses, features=features,
                        family=family,
                        depths=np.asarray(depths, dtype=np.int64))
    print("saved", args.out, losses.shape, features.shape)
    print("mean loss by depth", dict(zip(depths, losses.mean(0))))
    for f in sorted(np.unique(family)):
        print("family", int(f), dict(zip(
            depths, losses[family == f].mean(0))))


if __name__ == "__main__":
    main()
