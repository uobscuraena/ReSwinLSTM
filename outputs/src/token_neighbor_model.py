"""Token-level hard-routed nearby attention for the reduced SwinLSTM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SwinLSTMAdaptive


class TokenEdgeAttention(nn.Module):
    """One-hop hard attention over the eight neighboring token patches.

    The dense warm-up attends over self + eight neighbors.  At deployment,
    action 0 is identity and actions 1..8 gather exactly one neighboring
    value with a learned scalar attention gate.
    """

    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer(
            "all_offsets",
            torch.tensor([(0, 0), (-1, -1), (-1, 0), (-1, 1),
                          (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]),
            persistent=False)

    def as_map(self, x):
        b, n, c = x.shape
        h = int(math.sqrt(n))
        return x.view(b, h, h, c).permute(0, 3, 1, 2)

    def candidates(self, xmap, include_self=True):
        b, c, h, w = xmap.shape
        padded = F.pad(xmap, (1, 1, 1, 1), mode="replicate")
        outs = []
        offsets = self.all_offsets if include_self else self.all_offsets[1:]
        for dy, dx in offsets.tolist():
            outs.append(padded[:, :, 1 + dy:1 + dy + h,
                               1 + dx:1 + dx + w])
        # B, C, H, W, candidates
        return torch.stack(outs, dim=-1)

    def dense_forward(self, tokens):
        b, n, c = tokens.shape
        xmap = self.as_map(tokens)
        cand = self.candidates(xmap, True)
        x_nhwc = xmap.permute(0, 2, 3, 1)
        q = self.q(x_nhwc)
        kc = torch.stack([
            self.k(cand[:, :, :, :, j].permute(0, 2, 3, 1))
            for j in range(9)], dim=-2)
        vc = torch.stack([
            self.v(cand[:, :, :, :, j].permute(0, 2, 3, 1))
            for j in range(9)], dim=-2)
        score = (q.unsqueeze(-2) * kc).sum(-1) / math.sqrt(c)
        weight = score.softmax(-1)
        ctx = (weight.unsqueeze(-1) * vc).sum(-2)
        delta = self.out(F.gelu(ctx))
        return (xmap + delta.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)

    def sparse_forward(self, tokens, actions):
        b, n, c = tokens.shape
        xmap = self.as_map(tokens)
        cand = self.candidates(xmap, False)  # B,C,H,W,8
        active = actions != 0
        delta = torch.zeros_like(xmap).permute(0, 2, 3, 1)
        if active.any():
            idx = (actions.long() - 1).clamp_min(0).view(
                b, int(math.sqrt(n)), int(math.sqrt(n)))
            gather_idx = idx[..., None, None].expand(-1, -1, -1, c, 1)
            selected_all = cand.permute(0, 2, 3, 1, 4).gather(
                4, gather_idx).squeeze(-1)
            q_all = self.q(xmap.permute(0, 2, 3, 1))
            active_map = active.view(
                b, int(math.sqrt(n)), int(math.sqrt(n)))
            q = q_all[active_map]
            selected = selected_all[active_map]
            kval = self.k(selected)
            vval = self.v(selected)
            gate = torch.sigmoid(
                (q * kval).sum(-1) / math.sqrt(c)).unsqueeze(-1)
            delta[active_map] = self.out(gate * F.gelu(vval))
        return (xmap + delta.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)


@dataclass
class TokenRollout:
    outputs: torch.Tensor
    actions: list[torch.Tensor]
    obs: list[torch.Tensor]
    info: list[dict]


class TokenNeighborSwinLSTM(nn.Module):
    def __init__(self, dense_state, dim=64, patch=4, heads=4, ws=4,
                 max_blocks=8, insert_after=4):
        super().__init__()
        self.dim = dim
        self.insert_after = insert_after
        self.backbone = SwinLSTMAdaptive(
            dim=dim, patch=patch, heads=heads, ws=ws, max_blocks=max_blocks)
        if dense_state is not None:
            self.backbone.load_state_dict(dense_state)
        self.edge = TokenEdgeAttention(dim)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def set_train_mode(self, training=True):
        self.backbone.eval()
        self.edge.train(training)

    def step(self, image, state, t, total_steps, action_fn=None,
             actions=None, dense=False):
        base = self.backbone
        x = base.patch_embed(image)
        h_prev, c_prev = state
        if h_prev is None:
            h_prev = torch.zeros_like(x)
            c_prev = torch.zeros_like(x)
        u = base.cell.project(torch.cat([x, h_prev], dim=-1))
        for i, block in enumerate(base.cell.blocks):
            side = int(math.sqrt(u.shape[1]))
            u = block(u, (side, side))
            if i == self.insert_after:
                if dense:
                    u = self.edge.dense_forward(u)
                    info = {"obs": u.detach(), "actions": None}
                else:
                    obs = u.detach()
                    if actions is None:
                        info = action_fn(obs, t)
                    else:
                        info = {"actions": actions}
                    info["obs"] = obs
                    actions_ = info["actions"]
                    u = self.edge.sparse_forward(u, actions_)
        gate = torch.sigmoid(u)
        candidate = torch.tanh(u)
        c_t = gate * (candidate + c_prev)
        h_t = gate * torch.tanh(c_t)
        side = int(math.sqrt(h_t.shape[1]))
        feat = h_t.transpose(1, 2).reshape(h_t.shape[0], self.dim, side, side)
        pred = torch.sigmoid(base.reconstruct(feat))
        return pred, (h_t, c_t), info

    def rollout(self, inputs, targets, action_fn=None, action_schedule=None,
                dense=False):
        state = (None, None)
        outputs, actions, obs, infos = [], [], [], []

        def one(frame, t):
            nonlocal state
            acts = None if action_schedule is None else action_schedule[t]
            pred, state, info = self.step(
                frame, state, t, inputs.shape[1] - 1 + targets.shape[1],
                action_fn=action_fn, actions=acts, dense=dense)
            outputs.append(pred)
            actions.append(info.get("actions"))
            obs.append(info["obs"])
            infos.append(info)
            return pred

        t = 0
        for i in range(inputs.shape[1] - 1):
            one(inputs[:, i], t)
            t += 1
        current = inputs[:, -1]
        for _ in range(targets.shape[1]):
            current = one(current, t)
            t += 1
        return TokenRollout(torch.stack(outputs, 1), actions, obs, infos)
