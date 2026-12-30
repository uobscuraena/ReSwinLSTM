"""Single-layer dual control prototype inside official SwinLSTM-D."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from official_multilayer_model import OfficialMultiLayerSwinLSTM


def partition_windows(x, ws):
    b, h, w, c = x.shape
    return x.view(b, h // ws, ws, w // ws, ws, c).permute(
        0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)


def reverse_windows(x, ws, h, w):
    b = x.shape[0] // ((h // ws) * (w // ws))
    return x.view(b, h // ws, w // ws, ws, ws, -1).permute(
        0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class AdaptiveInternalSwinBlock(nn.Module):
    """Depth run/skip, window 2/4, and token output gating for one block."""

    def __init__(self, original, dim=256, heads=8):
        super().__init__()
        self.original = original
        self.dim = dim
        self.heads = original.attn.num_heads
        # New relative-position bias for window size 2.
        self.bias_ws2 = nn.Parameter(torch.zeros((3 * 3, self.heads)))

    def _relative_index(self, ws, device):
        coords = torch.stack(torch.meshgrid(
            torch.arange(ws, device=device),
            torch.arange(ws, device=device), indexing="ij")).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        return rel.sum(-1)

    def _attention(self, xwin, ws):
        attn = self.original.attn
        b, n, c = xwin.shape
        qkv = attn.qkv(xwin).reshape(
            b, n, 3, attn.num_heads, c // attn.num_heads).permute(
                2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q * attn.scale) @ k.transpose(-2, -1)
        if ws == 4:
            idx = attn.relative_position_index.reshape(-1)
            bias = attn.relative_position_bias_table[idx].view(
                n, n, attn.num_heads).permute(2, 0, 1)
        else:
            idx = self._relative_index(ws, xwin.device).reshape(-1)
            bias = self.bias_ws2[idx].view(
                n, n, attn.num_heads).permute(2, 0, 1)
        scores = scores + bias.unsqueeze(0)
        weights = scores.softmax(-1)
        out = (weights @ v).transpose(1, 2).reshape(b, n, c)
        return attn.proj(out)

    def forward(self, x, hx=None, control=None):
        # control: depth(0/1), window(2/4), token_mask(B,N) in bool.
        if control is None:
            control = {"depth": 1, "window": 4, "token_mask": None}
        if int(control["depth"]) == 0:
            return x
        ws = int(control["window"])
        mask = control.get("token_mask")
        if ws == 4 and mask is None:
            # Fast path exactly preserves the official block.
            return self.original(x, hx)
        H, W = self.original.input_resolution
        B, L, C = x.shape
        shortcut = x
        z = self.original.norm1(x)
        if hx is not None:
            hz = self.original.norm1(hx)
            z = self.original.red(torch.cat((z, hz), -1))
        zmap = z.view(B, H, W, C)
        if self.original.shift_size > 0:
            raise RuntimeError("Prototype targets the non-shifted block 0.")
        xw = partition_windows(zmap, ws)
        aw = self._attention(xw, ws)
        delta = reverse_windows(aw, ws, H, W).view(B, L, C)
        if mask is not None:
            delta = delta * mask.unsqueeze(-1).to(delta.dtype)
        out = shortcut + delta
        mlp_delta = self.original.mlp(self.original.norm2(out))
        if mask is not None:
            mlp_delta = mlp_delta * mask.unsqueeze(-1).to(mlp_delta.dtype)
        return out + mlp_delta


class OfficialDualControlSwinLSTM(OfficialMultiLayerSwinLSTM):
    """Five-layer official model with adaptive internals at layer id 3."""

    TARGET_ID = 3

    def __init__(self, checkpoint_path=None):
        super().__init__(checkpoint_path)
        target = self.wrappers[self.TARGET_ID]
        target.original = AdaptiveInternalSwinBlock(
            target.original, dim=256, heads=8)
        self.structural_fn = None

    def internal_parameters(self):
        return list(self.wrappers[self.TARGET_ID].original.parameters())

    def rollout_dual(self, inputs, targets, structural_fn,
                     neighbor_action_fn=None, dense_external=False):
        """Run with independent internal structural and external neighbor policies."""

        # Patch the selected official block with internal control.
        target = self.wrappers[self.TARGET_ID]
        adaptive = target.original
        original_forward = target.forward
        self.dual_history = []
        self._dual_current_structural = None

        def controlled_forward(x, hx=None):
            control = structural_fn(x, hx)
            self._dual_current_structural = control
            target.runtime.t = getattr(self, "_dual_t", 0)
            y = adaptive(x, hx, control=control)
            if dense_external:
                y = target.edge.dense_forward(y)
                info = {"obs": target.edge.dense_forward(y) * 0 + y.detach()}
            else:
                obs = y.detach()
                info = neighbor_action_fn(target.layer_id, obs,
                                          target.runtime.t)
                info["obs"] = obs
                y = target.edge.sparse_forward(y, info["actions"])
            target.runtime.step_infos[target.layer_id] = info
            return y

        # Other wrappers retain their normal forward.
        target.forward = controlled_forward
        try:
            outputs = []
            steps = []
            states_down, states_up = [None, None], [None, None]
            total = inputs.shape[1] - 1 + targets.shape[1]
            self.runtime.dense = False
            self.runtime.action_fn = neighbor_action_fn

            def one(frame, t):
                nonlocal states_down, states_up
                self._dual_t = t
                self._dual_current_structural = None
                self.runtime.t = t
                self.runtime.step_infos = {}
                states_down, z = self.base.Downsample(frame, states_down)
                states_up, out = self.base.Upsample(z, states_up)
                outputs.append(out)
                self.dual_history.append(self._dual_current_structural)
                steps.append({k: dict(v) for k, v in
                              self.runtime.step_infos.items()})
                return out

            for i in range(inputs.shape[1] - 1):
                one(inputs[:, i], i)
            cur = inputs[:, -1]
            for j in range(targets.shape[1]):
                cur = one(cur, inputs.shape[1] - 1 + j)
            return torch.stack(outputs, 1), steps
        finally:
            target.forward = original_forward
