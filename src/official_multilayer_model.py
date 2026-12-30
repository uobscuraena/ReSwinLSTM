"""Official SwinLSTM-D with RL neighbor branches at five high-sensitivity blocks."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from official_edge_model import OFFICIAL, OfficialEdgeSwinLSTM
from token_neighbor_model import TokenEdgeAttention


SELECTED = [
    ("Downsample.layers.1.Swin.layers.0", 256, 16),
    ("Upsample.layers.0.Swin.layers.0", 512, 8),
    ("Upsample.layers.0.Swin.layers.1", 512, 8),
    ("Upsample.layers.1.Swin.layers.0", 256, 16),
    ("Upsample.layers.1.Swin.layers.1", 256, 16),
]
SELECTED3 = [SELECTED[1], SELECTED[2], SELECTED[3]]


@dataclass
class MultiRuntime:
    dense: bool = True
    t: int = 0
    action_fn: object = None
    step_infos: dict = field(default_factory=dict)


class RoutedOfficialBlock(nn.Module):
    def __init__(self, original, dim, layer_id, runtime):
        super().__init__()
        self.original = original
        self.edge = TokenEdgeAttention(dim=dim)
        self.layer_id = layer_id
        self.runtime = runtime

    def forward(self, x, hx=None):
        y = self.original(x, hx)
        if self.runtime.dense:
            y = self.edge.dense_forward(y)
            info = {"obs": y.detach()}
        else:
            obs = y.detach()
            info = self.runtime.action_fn(self.layer_id, obs, self.runtime.t)
            info["obs"] = obs
            y = self.edge.sparse_forward(y, info["actions"])
        self.runtime.step_infos[self.layer_id] = info
        return y


class OfficialMultiLayerSwinLSTM(nn.Module):
    def __init__(self, checkpoint_path=None, selected=None):
        super().__init__()
        base_wrapper = OfficialEdgeSwinLSTM(checkpoint_path)
        self.base = base_wrapper.base
        self.runtime = MultiRuntime()
        # Freeze all official weights first.
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.wrappers = []
        selected_layers = SELECTED if selected is None else selected
        for lid, (path, dim, res) in enumerate(selected_layers):
            parts = path.split(".")
            parent = self.base
            for part in parts[:-1]:
                parent = getattr(parent, part)
            original = getattr(parent, parts[-1])
            wrapped = RoutedOfficialBlock(original, dim, lid, self.runtime)
            setattr(parent, parts[-1], wrapped)
            self.wrappers.append(wrapped)
        for w in self.wrappers:
            for p in w.edge.parameters():
                p.requires_grad_(True)

    def set_train_mode(self, training=True):
        self.base.eval()
        for w in self.wrappers:
            w.edge.train(training)

    def edge_parameters(self):
        return [p for w in self.wrappers for p in w.edge.parameters()]

    def edge_state_dicts(self):
        return [w.edge.state_dict() for w in self.wrappers]

    def load_edge_state_dicts(self, states):
        for w, s in zip(self.wrappers, states):
            w.edge.load_state_dict(s)

    def rollout(self, inputs, targets, action_fn=None, dense=False):
        bs = inputs.shape[0]
        states_down = [None, None]
        states_up = [None, None]
        outputs, steps = [], []
        self.runtime.dense = dense
        self.runtime.action_fn = action_fn
        total = inputs.shape[1] - 1 + targets.shape[1]

        def one(frame, t):
            nonlocal states_down, states_up
            self.runtime.t = t
            self.runtime.step_infos = {}
            states_down, x = self.base.Downsample(frame, states_down)
            states_up, out = self.base.Upsample(x, states_up)
            outputs.append(out)
            steps.append({k: dict(v) for k, v in self.runtime.step_infos.items()})
            return out

        for i in range(inputs.shape[1] - 1):
            one(inputs[:, i], i)
        current = inputs[:, -1]
        for j in range(targets.shape[1]):
            current = one(current, inputs.shape[1] - 1 + j)
        return torch.stack(outputs, 1), steps
