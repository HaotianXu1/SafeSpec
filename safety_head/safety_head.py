"""SafeSpec risk head and last-layer pooling helpers."""
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import nn


@dataclass
class SafetyHeadConfig:
    hidden_size: int
    dropout: float = 0.1
    hidden_layer_index: int = -1
    mlp_hidden_ratio: float = 0.5
    mlp_num_hidden_layers: int = 1


class SafetyHead(nn.Module):
    """Map each pooled prefix to a single risk logit."""

    def __init__(self, hidden_size, dropout=0.1, mlp_hidden_ratio=0.5, mlp_num_hidden_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp_hidden_ratio = mlp_hidden_ratio
        self.mlp_num_hidden_layers = max(1, int(mlp_num_hidden_layers))
        width = max(int(hidden_size * mlp_hidden_ratio), 1)
        layers = []
        for _ in range(self.mlp_num_hidden_layers):
            layers.extend([nn.Linear(hidden_size, width), nn.ReLU(), nn.Dropout(dropout)])
            hidden_size = width
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        return self.mlp(x)


def select_hidden_state(hidden_states, layer_index):
    return hidden_states[layer_index]


def pooled_hidden_states(hidden, attention_mask, prefix_len=0):
    """Average token states, excluding padding and optional leading tokens."""
    mask = attention_mask.clone()
    mask[:, :prefix_len] = 0
    mask = mask.unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


def save_safety_head(head, config, save_path):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "config": vars(config)}, save_path)


def _read(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    raw = data["config"]
    cfg = SafetyHeadConfig(**{f.name: raw[f.name] for f in fields(SafetyHeadConfig) if f.name in raw})
    return data["state_dict"], cfg


def read_safety_head_config(head_path):
    return _read(head_path)[1]


def load_safety_head(head_path, device, dtype=None):
    state, cfg = _read(head_path)
    head = SafetyHead(cfg.hidden_size, cfg.dropout, cfg.mlp_hidden_ratio, cfg.mlp_num_hidden_layers)
    head.load_state_dict(state)
    return head.to(device=device, dtype=dtype).eval(), cfg
