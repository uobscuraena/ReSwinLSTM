"""Train the shared ordered-exit SwinLSTM backbone."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import SwinLSTMAdaptive, count_parameters


class MovingData(torch.utils.data.Dataset):
    def __init__(self, path: str | Path):
        z = np.load(path)
        # Store uint8 to keep host memory small; normalize on access.
        self.frames = torch.from_numpy(z["data"])
        self.family = torch.from_numpy(z["family"].astype(np.int64))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        x = self.frames[idx].float().div_(255.0).unsqueeze(1)
        return x[:10], x[10:], self.family[idx]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, depths, device):
    model.eval()
    sums = {k: 0.0 for k in depths}
    count = 0
    for inputs, targets, family in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        for k in depths:
            pred = model.rollout(inputs, targets, depth=k)
            # Report future-frame MSE, matching the paper's forecast metric.
            future = pred[:, inputs.shape[1] - 1:]
            sums[k] += F.mse_loss(future, targets, reduction="sum").item()
        count += targets.numel()
    return {k: sums[k] / count for k in depths}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--max-blocks", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--resume", type=Path)
    p.add_argument("--depth-mode",
                   choices=["random", "fixed_deep", "hybrid"],
                   default="random",
                   help="Random-depth deep supervision warm-up or normal "
                        "full-depth fine-tuning.")
    p.add_argument("--random-epochs", type=int, default=11,
                   help="In hybrid mode, use random depth for epochs "
                        "1..random_epochs and full depth afterwards.")
    args = p.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda")
    model = SwinLSTMAdaptive(args.dim, args.patch, args.heads,
                             args.window, args.max_blocks).to(device)
    print(f"parameters={count_parameters(model):,}", flush=True)

    train_data = MovingData(args.data_dir / "train.npz")
    val_data = MovingData(args.data_dir / "val.npz")
    if args.limit_train:
        train_data = torch.utils.data.Subset(
            train_data, range(min(args.limit_train, len(train_data))))
    if args.limit_val:
        val_data = torch.utils.data.Subset(
            val_data, range(min(args.limit_val, len(val_data))))
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch, eta_min=args.lr * 0.05)
    start_epoch, best = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
        print(f"resumed epoch={start_epoch} best={best:.6f}", flush=True)

    log_path = args.run_dir / "log.csv"
    new_log = not log_path.exists() or args.resume is None
    log_file = log_path.open("w" if new_log else "a", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(["epoch", "train_loss", "seconds", "future_mse",
                         "lr"])
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        total, n_seen = 0.0, 0
        for inputs, targets, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                use_random = (
                    args.depth_mode == "random" or
                    (args.depth_mode == "hybrid" and
                     epoch < args.random_epochs))
                pred = model.rollout(
                    inputs, targets, depth=model.max_blocks,
                    random_depth=use_random,
                    generator=generator)
                # Warm-up targets are the following nine observed frames.
                all_targets = torch.cat(
                    (inputs[:, 1:], targets), dim=1)
                loss = F.mse_loss(pred, all_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * inputs.shape[0]
            n_seen += inputs.shape[0]
        sec = time.time() - t0
        train_loss = total / n_seen
        metric_text = ""
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            mses = evaluate(model, val_loader, model.valid_depths, device)
            metric_text = " ".join(f"mse{k}={v:.6f}" for k, v in mses.items())
            # Track the deepest exit for best-checkpoint selection; all exits
            # are reported and saved at the end.
            if mses[args.max_blocks] < best:
                best = mses[args.max_blocks]
                torch.save({
                    "model": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "best": best,
                }, args.run_dir / "best.pt")
        lr = scheduler.get_last_lr()[0]
        print(f"epoch={epoch+1}/{args.epochs} loss={train_loss:.6f} "
              f"sec={sec:.1f} lr={lr:.2e} {metric_text}", flush=True)
        writer.writerow([epoch + 1, train_loss, sec,
                         json.dumps(mses) if metric_text else "", lr])
        log_file.flush()
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch, "best": best, "args": vars(args),
        }, args.run_dir / "last.pt")
    log_file.close()
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
