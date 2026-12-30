"""Train a cost-aware spatial window router with actor-critic REINFORCE.

The dense SwinLSTM backbone is frozen.  The router and copied boost blocks are
trained on a dense per-window reward:

    r[t,w] = -region_MSE[t,w] / scale - lambda * window_cost(action[t,w]).

The per-window region error provides useful credit assignment for window
actions.  It is deliberately described as dense reward shaping rather than
the true long-horizon objective; evaluation always uses global future MSE.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spatial_model import (
    SpatialAdaptiveSwinLSTM, routing_cost_fraction,
    weighted_routing_cost,
)
from train_backbone import MovingData


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def region_mse(pred, target):
    """MSE for each of 16 spatially aligned 16x16 image regions."""
    b, t = pred.shape[:2]
    p = pred.float().reshape(b, t, 4, 16, 4, 16).permute(
        0, 1, 2, 4, 3, 5).reshape(b, t, 16, 256)
    y = target.float().reshape(b, t, 4, 16, 4, 16).permute(
        0, 1, 2, 4, 3, 5).reshape(b, t, 16, 256)
    return (p - y).square().mean(-1)


@torch.no_grad()
def quick_validate(model, loader, device, max_batches=3):
    model.set_train_mode(False)
    total, count, cost, boost, active = 0.0, 0, 0.0, 0.0, 0.0
    batches = 0
    for inputs, targets, _ in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        rollout = model.rollout(inputs, targets, sample_actions=False)
        future = rollout.outputs[:, inputs.shape[1] - 1:]
        total += F.mse_loss(future, targets, reduction="sum").item()
        count += targets.numel()
        acts = torch.stack(rollout.actions, dim=1)
        cost += routing_cost_fraction(acts).mean().item()
        boost += (acts == 2).float().mean().item()
        active += (acts > 0).float().mean().item()
        batches += 1
        if batches >= max_batches:
            break
    return {"mse": total / count, "cost_fraction": cost / batches,
            "boost_fraction": boost / batches,
            "active_fraction": active / batches}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dense-checkpoint", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--lambda-cost", type=float, default=0.20)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit-train", type=int, default=1200)
    p.add_argument("--train-offset", type=int, default=0,
                   help="Use a disjoint slice of training sequences for the "
                        "router; 1200 trains only on sequences unseen by the "
                        "backbone.")
    p.add_argument("--lr-policy", type=float, default=8e-4)
    p.add_argument("--lr-boost", type=float, default=1e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.2)
    p.add_argument("--aux-coef", type=float, default=8.0)
    p.add_argument("--error-scale", type=float, default=0.0159)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda")
    ckpt = torch.load(args.dense_checkpoint, map_location="cuda",
                      weights_only=False)
    cfg = ckpt["args"]
    model = SpatialAdaptiveSwinLSTM(
        dim=cfg["dim"], patch=cfg["patch"], heads=cfg["heads"],
        ws=cfg["window"], max_blocks=cfg["max_blocks"],
        dense_state=ckpt["model"]).to(device)
    if args.resume:
        saved = torch.load(args.resume, map_location="cuda", weights_only=False)
        model.router.load_state_dict(saved["router"])
        model.boost_blocks.load_state_dict(saved["boost_blocks"])
    policy_params = list(model.router.parameters())
    boost_params = list(model.boost_blocks.parameters())
    optimizer = torch.optim.AdamW([
        {"params": policy_params, "lr": args.lr_policy},
        {"params": boost_params, "lr": args.lr_boost},
    ], weight_decay=1e-4)
    train_data = MovingData(args.data_dir / "train.npz")
    if args.limit_train:
        start = min(args.train_offset, len(train_data))
        stop = min(start + args.limit_train, len(train_data))
        train_data = torch.utils.data.Subset(train_data, range(start, stop))
    loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=True, pin_memory=True)
    val_data = MovingData(args.data_dir / "val.npz")
    val_loader = torch.utils.data.DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True)
    iterator = iter(loader)
    log_path = args.run_dir / "log.csv"
    new_log = not (args.resume and log_path.exists())
    log_file = log_path.open("w" if new_log else "a", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(["iteration", "loss", "mse", "reward",
                         "active_fraction", "boost_fraction",
                         "cost_fraction", "seconds"])
    for iteration in range(args.iterations):
        t0 = time.time()
        try:
            inputs, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, targets, _ = next(iterator)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        model.set_train_mode(True)
        optimizer.zero_grad(set_to_none=True)
        rollout = model.rollout(inputs, targets, sample_actions=True)
        all_targets = torch.cat((inputs[:, 1:], targets), dim=1)
        # Per-step/per-region error for credit assignment.
        err = region_mse(rollout.outputs.detach(), all_targets.detach())
        actions = torch.stack(rollout.actions, dim=1)       # B,T,W
        values = torch.stack(rollout.value, dim=1)          # B,T,W
        logp = torch.stack(rollout.logp, dim=1)             # B,T,W
        entropy = torch.stack(rollout.entropy, dim=1)       # B,T,W
        wcost = weighted_routing_cost(actions)              # B,T,W
        reward = -err / args.error_scale - args.lambda_cost * wcost
        advantage = reward - values.detach()
        # Normalize only the scalar scale, preserving per-window ordering.
        advantage = advantage / advantage.std().clamp_min(1e-5)
        policy_loss = -(logp * advantage).mean() - args.entropy * entropy.mean()
        value_loss = F.mse_loss(values, reward)
        aux_loss = F.mse_loss(rollout.outputs, all_targets)
        loss = policy_loss + args.value_coef * value_loss + args.aux_coef * aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.router.parameters()) + list(model.boost_blocks.parameters()),
            1.0)
        optimizer.step()
        sec = time.time() - t0
        cost = reward.detach()
        row = [iteration + 1, float(loss.detach()),
               float(aux_loss.detach()), float(reward.detach().mean()),
               float((actions > 0).float().mean()),
               float((actions == 2).float().mean()),
               float(wcost.mean() * actions.shape[2]),
               sec]
        writer.writerow(row)
        if iteration % 10 == 0 or iteration == args.iterations - 1:
            print(
                f"iter={iteration+1} loss={row[1]:.4f} "
                f"aux={row[2]:.5f} active={row[4]:.3f} "
                f"boost={row[5]:.3f} sec={sec:.2f}", flush=True)
        if (iteration + 1) % 50 == 0 or iteration == args.iterations - 1:
            metrics = quick_validate(model, val_loader, device)
            print("validation", json.dumps(metrics), flush=True)
            (args.run_dir / "validation.json").write_text(
                json.dumps({"iteration": iteration + 1, **metrics}, indent=2),
                encoding="utf-8")
            torch.save({
                "router": model.router.state_dict(),
                "boost_blocks": model.boost_blocks.state_dict(),
                "args": vars(args), "iteration": iteration + 1,
                "validation": metrics,
            }, args.run_dir / "last.pt")
        if (iteration + 1) % 25 == 0:
            snap_dir = args.run_dir / "snapshots"
            snap_dir.mkdir(exist_ok=True)
            torch.save({
                "router": model.router.state_dict(),
                "boost_blocks": model.boost_blocks.state_dict(),
                "args": vars(args), "iteration": iteration + 1,
            }, snap_dir / f"iter_{iteration+1:04d}.pt")
        log_file.flush()
    log_file.close()
    print("spatial routing training complete", flush=True)


if __name__ == "__main__":
    main()
