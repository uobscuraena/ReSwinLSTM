"""Shared cooperative MARL utilities: depth agent + spatial window agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cache_exits import input_features
from spatial_model import SpatialAdaptiveSwinLSTM, weighted_routing_cost
from train_spatial_rl import region_mse


DEPTH_ACTIONS = (2, 4, 6, 8)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, tanh=True, zero_out=False):
        super().__init__()
        act = nn.Tanh if tanh else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), act(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, out_dim))
        if zero_out:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class QMixer(nn.Module):
    """Standard two-layer QMIX monotonic hypernetwork mixer."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ELU(),
            nn.Linear(embed_dim, 1))

    def forward(self, qs, state):
        b = qs.shape[0]
        w1 = self.hyper_w1(state).abs().view(b, self.n_agents,
                                              self.embed_dim)
        b1 = self.hyper_b1(state).view(b, 1, self.embed_dim)
        h = F.elu(torch.bmm(qs.unsqueeze(1), w1) + b1)
        w2 = self.hyper_w2(state).abs().view(b, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(b, 1, 1)
        return torch.bmm(h, w2).squeeze(-1).squeeze(-1) + b2.squeeze(-1).squeeze(-1)


class CentralCritic(nn.Module):
    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_frozen_model(dense_path, routed_path, device="cuda"):
    dense = torch.load(dense_path, map_location=device, weights_only=False)
    cfg = dense["args"]
    model = SpatialAdaptiveSwinLSTM(
        cfg["dim"], cfg["patch"], cfg["heads"], cfg["window"],
        cfg["max_blocks"], dense_state=dense["model"]).to(device)
    routed = torch.load(routed_path, map_location=device, weights_only=False)
    model.router.load_state_dict(routed["router"])
    model.boost_blocks.load_state_dict(routed["boost_blocks"])
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    for p in model.boost_blocks.parameters():
        p.requires_grad_(False)
    for p in model.router.net.parameters():
        p.requires_grad_(False)
    model.router.pos.requires_grad_(False)
    return model


def load_feature_normalizer(policy_path, device="cpu"):
    ck = torch.load(policy_path, map_location=device, weights_only=False)
    mean = torch.as_tensor(ck["feature_mean"], dtype=torch.float32,
                           device=device)
    std = torch.as_tensor(ck["feature_std"], dtype=torch.float32,
                          device=device)
    return mean, std


def depth_features(inputs, mean, std):
    return (input_features(inputs) - mean) / std


def joint_components(inputs, targets, rollout, depth_action,
                     lambda_depth=0.10, lambda_spatial=6.0,
                     error_scale=0.0159):
    """Return dense per-step team rewards and effective compute fractions."""
    b = inputs.shape[0]
    all_targets = torch.cat((inputs[:, 1:], targets), dim=1)
    err = region_mse(rollout.outputs.detach(), all_targets.detach())
    actions = torch.stack(rollout.actions, dim=1)  # B,T,16
    depths = (depth_action.long() + 1) * 2             # B
    routed_layers = (depths // 2).float()              # B
    c_routed = (weighted_routing_cost(actions).mean(-1)
                * actions.shape[-1])  # B,T, average active+boost fraction
    # Shifted/non-routed dense blocks are charged once to Agent 1.  Routed
    # even blocks are charged every step to Agent 2.
    depth_reward = -lambda_depth * ((depths.float() - routed_layers) / 8.0)
    reward = (-err.mean(-1) / error_scale
              - lambda_spatial * (routed_layers[:, None] / 8.0) * c_routed)
    reward[:, 0] += depth_reward
    effective = ((depths.float()[:, None] - routed_layers[:, None]
                  + routed_layers[:, None] * c_routed) / 8.0)
    return {
        "reward": reward, "actions": actions, "depths": depths,
        "routed_c": c_routed, "effective_compute": effective,
        "region_error": err,
    }


@torch.no_grad()
def summarize_outputs(outputs, targets, inputs_len, components):
    future = outputs[:, inputs_len - 1:]
    mse = F.mse_loss(future, targets, reduction="mean").item()
    actions = components["actions"]
    return {
        "mse": mse,
        "effective_compute": float(components["effective_compute"].mean()),
        "skip_fraction": float((actions == 0).float().mean()),
        "normal_fraction": float((actions == 1).float().mean()),
        "boost_fraction": float((actions == 2).float().mean()),
        "depth_counts": {
            str(k): int((components["depths"] == k).sum())
            for k in DEPTH_ACTIONS
        },
    }
