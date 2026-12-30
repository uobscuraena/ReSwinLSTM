"""Window-level adaptive computation for the reduced SwinLSTM-B backbone.

At every recurrent step a shared router assigns one action per 4x4-token
window:

    0 = skip    (identity at each non-shifted W-MSA block)
    1 = normal  (standard Swin block)
    2 = boost   (standard Swin block plus one extra trainable block)

The mask is shared by the four non-shifted blocks (indices 0, 2, 4, 6).
Shifted-window blocks remain dense so that every region can still exchange
information across window boundaries.  Skipped and boosted windows really
execute different amounts of computation; this is not an attention-weight
mask.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SwinBlock, SwinLSTMAdaptive, window_partition, window_reverse


def apply_window_block(block: SwinBlock, windows: torch.Tensor) -> torch.Tensor:
    """Apply a non-shifted block independently to already-partitioned windows."""
    shortcut = windows
    x = block.norm1(windows)
    y = shortcut + block.attn(x)
    return y + block.mlp(block.norm2(y))


def apply_sparse_block(block: SwinBlock, tokens: torch.Tensor,
                       actions: torch.Tensor,
                       boost: Optional[SwinBlock] = None
                       ) -> torch.Tensor:
    """Apply 0/1/2 computation actions to windows and reinsert the results."""
    b, n, c = tokens.shape
    h = int(math.sqrt(n))
    ws = block.ws
    nw = (h // ws) ** 2
    x = tokens.view(b, h, h, c)
    windows = window_partition(x, ws).view(b, nw, ws * ws, c)
    flat = windows.reshape(b * nw, ws * ws, c)
    flat_actions = actions.reshape(-1)
    active = flat_actions > 0
    base_out = flat.clone()  # skipped windows follow the residual identity
    if active.any():
        base_out[active] = apply_window_block(block, flat[active])
    final = base_out.clone()
    boosted = flat_actions == 2
    if boosted.any():
        if boost is None:
            raise ValueError("boost action requested without a boost block")
        final[boosted] = apply_window_block(boost, base_out[boosted])
    final = final.view(b * nw, ws, ws, c)
    out = window_reverse(final, ws, h, h)
    return out.view(b, n, c)


class WindowRouter(nn.Module):
    """Shared per-window three-action policy and value estimator."""

    def __init__(self, dim: int = 64, ws: int = 4, grid: int = 4,
                 pos_dim: int = 8, hidden: int = 64):
        super().__init__()
        self.dim = dim
        self.ws = ws
        self.grid = grid
        self.nw = grid * grid
        in_dim = 4 * dim + 1 + pos_dim
        self.pos = nn.Embedding(self.nw, pos_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 3)
        self.critic = nn.Linear(hidden, 1)
        # Uniform actions at initialization are important for exploration.
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def features(self, tokens: torch.Tensor, time_fraction: float):
        b, n, c = tokens.shape
        h = int(math.sqrt(n))
        x = tokens.view(b, h, h, c)
        wins = window_partition(x, self.ws).view(
            b, self.nw, self.ws * self.ws, c)
        own_mean = wins.mean(2)
        own_std = wins.std(2, unbiased=False)
        grid = own_mean.view(b, self.grid, self.grid, c)
        padded = F.pad(grid.permute(0, 3, 1, 2), (1, 1, 1, 1),
                       mode="replicate")
        neighbor = sum([
            padded[:, :, :-2, 1:-1], padded[:, :, 2:, 1:-1],
            padded[:, :, 1:-1, :-2], padded[:, :, 1:-1, 2:],
        ]) / 4.0
        neighbor = neighbor.permute(0, 2, 3, 1).reshape(b, self.nw, c)
        global_mean = own_mean.mean(1, keepdim=True).expand(-1, self.nw, -1)
        t = torch.full((b, self.nw, 1), float(time_fraction),
                       device=tokens.device, dtype=tokens.dtype)
        pos = self.pos.weight.unsqueeze(0).expand(b, -1, -1)
        feat = torch.cat([own_mean, own_std, neighbor, global_mean, t, pos],
                         dim=-1)
        return self.net(feat)

    def forward(self, tokens: torch.Tensor, time_fraction: float,
                sample: bool = True, actions: Optional[torch.Tensor] = None,
                epsilon: Optional[float] = None):
        hidden = self.features(tokens, time_fraction)
        logits = self.actor(hidden)
        value = self.critic(hidden).squeeze(-1)
        if actions is None:
            if epsilon is not None:
                greedy = logits.argmax(-1)
                rand = torch.randint(0, 3, greedy.shape, device=greedy.device)
                mask = torch.rand(greedy.shape, device=greedy.device) < epsilon
                actions = torch.where(mask, rand, greedy)
            elif sample:
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
            else:
                actions = logits.argmax(-1)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return {
            "actions": actions, "logits": logits, "value": value,
            "logp": logp, "entropy": entropy, "hidden": hidden,
        }


@dataclass
class RoutedRollout:
    outputs: torch.Tensor
    actions: list[torch.Tensor]
    logp: list[torch.Tensor]
    value: list[torch.Tensor]
    entropy: list[torch.Tensor]
    hidden: list[torch.Tensor]


class SpatialAdaptiveSwinLSTM(nn.Module):
    def __init__(self, dim: int = 64, patch: int = 4, heads: int = 4,
                 ws: int = 4, max_blocks: int = 8,
                 dense_state: Optional[dict] = None,
                 routed_indices: tuple[int, ...] = (0, 2, 4, 6)):
        super().__init__()
        self.dim = dim
        self.patch = patch
        self.ws = ws
        self.max_blocks = max_blocks
        self.routed_indices = tuple(routed_indices)
        self.backbone = SwinLSTMAdaptive(
            dim=dim, patch=patch, heads=heads, ws=ws, max_blocks=max_blocks)
        if dense_state is not None:
            self.backbone.load_state_dict(dense_state)
        # One extra trainable attention+MLP block for each routed W-MSA layer.
        # Copying the corresponding dense block gives boost a meaningful
        # initial function instead of an untrained random branch.
        self.boost_blocks = nn.ModuleList([
            copy.deepcopy(self.backbone.cell.blocks[i])
            for i in (0, 2, 4, 6)
        ])
        self.router = WindowRouter(dim=dim, ws=ws, grid=(64 // patch) // ws)
        # The dense trunk is frozen in the course pilot.
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def trainable_parameters(self):
        return list(self.boost_blocks.parameters()) + list(
            self.router.parameters())

    def set_train_mode(self, training=True):
        self.backbone.eval()
        self.boost_blocks.train(training)
        self.router.train(training)

    def step(self, image: torch.Tensor, state, t: int, total_steps: int,
             sample_actions: bool = True,
             actions: Optional[torch.Tensor] = None,
             epsilon: Optional[float] = None,
             depth: Optional[torch.Tensor | int] = None):
        base = self.backbone
        x = base.patch_embed(image)
        h_prev, c_prev = state
        if h_prev is None:
            h_prev = torch.zeros_like(x)
            c_prev = torch.zeros_like(x)
        u = base.cell.project(torch.cat([x, h_prev], dim=-1))
        info = self.router(u, (t + 1) / total_steps,
                           sample=sample_actions, actions=actions,
                           epsilon=epsilon)
        acts = info["actions"]
        if depth is not None:
            if isinstance(depth, int):
                depth_t = torch.full((acts.shape[0],), depth, dtype=torch.long,
                                     device=acts.device)
            else:
                depth_t = depth.to(device=acts.device, dtype=torch.long)
        else:
            depth_t = torch.full((acts.shape[0],), self.max_blocks,
                                 dtype=torch.long, device=acts.device)
        for i, block in enumerate(base.cell.blocks):
            active_samples = depth_t > i
            if i in self.routed_indices:
                acts_eff = acts.clone()
                acts_eff[~active_samples] = 0
                u = apply_sparse_block(
                    block, u, acts_eff, boost=self.boost_blocks[i // 2])
            else:
                if active_samples.all():
                    side = int(math.sqrt(u.shape[1]))
                    u = block(u, (side, side))
                elif active_samples.any():
                    out = u.clone()
                    side = int(math.sqrt(u.shape[1]))
                    out[active_samples] = block(u[active_samples], (side, side))
                    u = out
        gate = torch.sigmoid(u)
        candidate = torch.tanh(u)
        c_t = gate * (candidate + c_prev)
        h_t = gate * torch.tanh(c_t)
        side = int(math.sqrt(h_t.shape[1]))
        feat = h_t.transpose(1, 2).reshape(h_t.shape[0], self.dim, side, side)
        pred = torch.sigmoid(base.reconstruct(feat))
        return pred, (h_t, c_t), info

    def rollout(self, inputs: torch.Tensor, targets: torch.Tensor,
                sample_actions: bool = True,
                action_schedule: Optional[list[torch.Tensor]] = None,
                epsilon: Optional[float] = None,
                depth: Optional[torch.Tensor | int] = None
                ) -> RoutedRollout:
        b = inputs.shape[0]
        total_steps = inputs.shape[1] - 1 + targets.shape[1]
        state = (None, None)
        outputs = []
        records = {"actions": [], "logp": [], "value": [], "entropy": [],
                   "hidden": []}

        def one_step(frame, t):
            nonlocal state
            acts = None if action_schedule is None else action_schedule[t]
            pred, state, info = self.step(
                frame, state, t, total_steps,
                sample_actions=sample_actions, actions=acts,
                epsilon=epsilon, depth=depth)
            outputs.append(pred)
            for key in records:
                records[key].append(info[key])
            return pred

        step = 0
        for t in range(inputs.shape[1] - 1):
            one_step(inputs[:, t], step)
            step += 1
        current = inputs[:, -1]
        for _ in range(targets.shape[1]):
            current = one_step(current, step)
            step += 1
        return RoutedRollout(torch.stack(outputs, dim=1),
                             records["actions"], records["logp"],
                             records["value"], records["entropy"],
                             records["hidden"])


def routing_cost_fraction(actions: torch.Tensor) -> torch.Tensor:
    """Cost of this action mask relative to all-normal computation.

    A normal window executes four base W-blocks.  A boosted window executes
    those four plus four extra blocks.  The denominator 16 windows * 4 base
    executions is the dense cost of the routed layers.
    """
    # Each active window pays one base execution and boosted windows one extra;
    # relative to all-normal routing this is independent of layer count.
    return ((actions > 0).float() + (actions == 2).float()).mean()


def weighted_routing_cost(actions: torch.Tensor) -> torch.Tensor:
    """Per-window normalized cost used by the dense per-window reward."""
    denom = actions.shape[-1]
    return ((actions > 0).float() + (actions == 2).float()) / denom
