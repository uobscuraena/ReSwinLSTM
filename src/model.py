"""Reduced SwinLSTM-B with a shared stack and ordered STB exits."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(
        -1, ws * ws, c)


def window_reverse(windows: torch.Tensor, ws: int, h: int,
                   w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / ws / ws))
    x = windows.view(b, h // ws, w // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, heads: int, ws: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.ws = ws
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(
            torch.zeros((2 * ws - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(
            torch.arange(ws), torch.arange(ws), indexing="ij"))
        coords = coords.flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("rel_index", rel.sum(-1), persistent=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.bias[self.rel_index.reshape(-1)].view(
            n, n, self.heads).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            batch = b // nw
            attn = attn.view(batch, nw, self.heads, n, n)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.heads, n, n)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ws: int, shift: int,
                 img_size: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, ws)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)
        self.ws = ws
        self.shift = shift
        if shift > 0:
            mask = torch.zeros((1, img_size, img_size, 1), dtype=torch.float32)
            h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
            w_slices = h_slices
            cnt = 0
            for hs in h_slices:
                for wsl in w_slices:
                    mask[:, hs, wsl, :] = cnt
                    cnt += 1
            m = window_partition(mask, ws).view(-1, ws * ws)
            attn_mask = m.unsqueeze(1) - m.unsqueeze(2)
            self.register_buffer(
                "attn_mask",
                attn_mask.masked_fill(attn_mask != 0, -100.0),
                persistent=False)
        else:
            self.attn_mask = None

    def forward(self, x: torch.Tensor, hw: tuple[int, int]):
        h, w = hw
        shortcut = x
        x = self.norm1(x).view(x.shape[0], h, w, -1)
        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
            windows = window_partition(x, self.ws)
            y = self.attn(windows, self.attn_mask)
        else:
            windows = window_partition(x, self.ws)
            y = self.attn(windows)
        y = window_reverse(y, self.ws, h, w)
        if self.shift > 0:
            y = torch.roll(y, shifts=(self.shift, self.shift), dims=(1, 2))
        y = y.view(x.shape[0], h * w, -1)
        x = shortcut + y
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, in_chans: int, dim: int, patch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, patch, patch)
        self.norm = nn.LayerNorm(dim)
        self.patch = patch

    def forward(self, image: torch.Tensor):
        x = self.proj(image).flatten(2).transpose(1, 2)
        return self.norm(x)


class SharedSwinLSTMCell(nn.Module):
    def __init__(self, dim: int, heads: int, ws: int, max_blocks: int,
                 img_size: int):
        super().__init__()
        self.dim = dim
        self.project = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.GELU())
        self.blocks = nn.ModuleList([
            SwinBlock(dim, heads, ws,
                      shift=0 if i % 2 == 0 else ws // 2,
                      img_size=img_size)
            for i in range(max_blocks)
        ])

    def forward(self, x: torch.Tensor, state, depth: int):
        h_prev, c_prev = state
        if h_prev is None:
            h_prev = torch.zeros_like(x)
            c_prev = torch.zeros_like(x)
        u = self.project(torch.cat([x, h_prev], dim=-1))
        side = int(math.sqrt(u.shape[1]))
        for block in self.blocks[:depth]:
            u = block(u, (side, side))
        gate = torch.sigmoid(u)
        candidate = torch.tanh(u)
        c_t = gate * (candidate + c_prev)
        h_t = gate * torch.tanh(c_t)
        return h_t, (h_t, c_t)


class SwinLSTMAdaptive(nn.Module):
    """SwinLSTM-B variant whose valid exit depths are even integers.

    A single residual STB representation feeds both the sigmoid gate and tanh
    candidate, matching Eq. (5).  Early termination therefore changes both
    branches jointly rather than truncating only one branch.
    """

    def __init__(self, dim: int = 64, patch: int = 4, heads: int = 4,
                 ws: int = 4, max_blocks: int = 8):
        super().__init__()
        self.dim = dim
        self.max_blocks = max_blocks
        self.valid_depths = tuple(range(2, max_blocks + 1, 2))
        self.patch_embed = PatchEmbed(1, dim, patch)
        token_side = 64 // patch
        self.cell = SharedSwinLSTMCell(dim, heads, ws, max_blocks,
                                       img_size=token_side)
        self.reconstruct = nn.ConvTranspose2d(
            dim, 1, kernel_size=patch, stride=patch)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Residual output projections should start near identity.
        for block in self.cell.blocks:
            nn.init.trunc_normal_(block.attn.proj.weight, std=0.02)
            nn.init.trunc_normal_(block.mlp.fc2.weight, std=0.02)

    def step(self, image: torch.Tensor, state, depth: int):
        x = self.patch_embed(image)
        h, state = self.cell(x, state, depth)
        side = int(math.sqrt(h.shape[1]))
        feat = h.transpose(1, 2).reshape(h.shape[0], self.dim, side, side)
        pred_logits = self.reconstruct(feat)
        return torch.sigmoid(pred_logits), state

    def rollout(self, inputs: torch.Tensor, targets: torch.Tensor, depth,
                random_depth: bool = False, generator=None):
        """Paper-style 9 warm-up predictions plus 10 free-running predictions."""
        b = inputs.shape[0]
        state = (None, None)
        outputs = []
        # Warm-up: inputs t=0..8 predict next observed frame t+1.
        for t in range(inputs.shape[1] - 1):
            k = int(torch.randint(1, self.max_blocks // 2 + 1,
                                  (1,), generator=generator,
                                  device=inputs.device).item()) * 2 \
                if random_depth else depth
            pred, state = self.step(inputs[:, t], state, k)
            outputs.append(pred)
        # Prediction: feed each prediction back as the next input.
        current = inputs[:, -1]
        for _ in range(targets.shape[1]):
            k = int(torch.randint(1, self.max_blocks // 2 + 1,
                                  (1,), generator=generator,
                                  device=inputs.device).item()) * 2 \
                if random_depth else depth
            pred, state = self.step(current, state, k)
            outputs.append(pred)
            current = pred
        return torch.stack(outputs, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
