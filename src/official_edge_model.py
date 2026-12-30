"""Official SwinLSTM-D wrapper with token-level nearby attention at bottleneck."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "work" / "official_SwinLSTM"
if str(OFFICIAL) not in sys.path:
    sys.path.insert(0, str(OFFICIAL))

from SwinLSTM_D import SwinLSTM  # type: ignore
from token_neighbor_model import TokenEdgeAttention


@dataclass
class OfficialEdgeRollout:
    outputs: torch.Tensor
    actions: list
    obs: list
    info: list


class OfficialEdgeSwinLSTM(nn.Module):
    def __init__(self, checkpoint_path=None):
        super().__init__()
        self.base = SwinLSTM(
            img_size=(64, 64), patch_size=2, in_chans=1, embed_dim=128,
            depths_downsample=[2, 6], depths_upsample=[6, 2],
            num_heads=[4, 8], window_size=4)
        if checkpoint_path is not None:
            state = torch.load(checkpoint_path, map_location="cpu",
                               weights_only=False)
            self.base.load_state_dict(state)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.edge = TokenEdgeAttention(dim=512)

    def set_train_mode(self, training=True):
        self.base.eval()
        self.edge.train(training)

    def step(self, image, states_down, states_up, t, total, action_fn=None,
             actions=None, dense=False):
        states_down, x = self.base.Downsample(image, states_down)
        obs = x.detach()
        if dense:
            x = self.edge.dense_forward(x)
            info = {"obs": obs, "actions": None}
        else:
            if actions is None:
                info = action_fn(obs, t)
            else:
                info = {"actions": actions}
            info["obs"] = obs
            x = self.edge.sparse_forward(x, info["actions"])
        states_up, output = self.base.Upsample(x, states_up)
        return output, states_down, states_up, info

    def rollout(self, inputs, targets, action_fn=None, action_schedule=None,
                dense=False):
        bs, _, h, w = inputs.shape[1:]
        states_down = [None] * 2
        states_up = [None] * 2
        outputs, acts, obs, infos = [], [], [], []
        total = inputs.shape[1] - 1 + targets.shape[1]

        def one(frame, t):
            nonlocal states_down, states_up
            a = None if action_schedule is None else action_schedule[t]
            out, states_down, states_up, info = self.step(
                frame, states_down, states_up, t, total,
                action_fn=action_fn, actions=a, dense=dense)
            outputs.append(out)
            acts.append(info.get("actions"))
            obs.append(info["obs"])
            infos.append(info)
            return out

        for i in range(inputs.shape[1] - 1):
            one(inputs[:, i], i)
        current = inputs[:, -1]
        for j in range(targets.shape[1]):
            current = one(current, inputs.shape[1] - 1 + j)
        return OfficialEdgeRollout(
            torch.stack(outputs, 1), acts, obs, infos)
