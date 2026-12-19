"""
Main model (CLAUDE.md section 6, model 3): multi-task CNN-BiLSTM.

    input window (200, N) -> linear adapter N -> 64 (one per input domain)
    -> 3 x [Conv1D -> BatchNorm -> ReLU -> MaxPool/2]   channels 64 / 128 / 128
    -> 2-layer BiLSTM, 128 per direction -> mean over time -> dropout
    -> heads: presence (2), count (4), motion (5), source (4, only if CSI-Bench is used)

Adapter key ("domain"): by default the input feature space (all ESP32 datasets share 52 subcarriers,
CSI-Bench has 232), so a live ESP32 stream needs no dataset id. Set cnn.adapter_by = "dataset" in
config.json for one adapter per dataset (then inference must say which dataset a stream is from).

Masked loss: each head only learns from windows whose dataset labels it (label -1 = ignored).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

HEADS = {"presence": 2, "count": 4, "motion": 5, "source": 4}


def domain_key(dataset: str, n_features: int, adapter_by: str) -> str:
    return dataset if adapter_by == "dataset" else f"f{n_features}"


class CNNBiLSTM(nn.Module):
    def __init__(self, domains: dict[str, int], heads: list[str], cfg: dict):
        super().__init__()
        d = cfg["adapter_dim"]
        self.domains = dict(domains)
        self.head_names = list(heads)
        self.adapters = nn.ModuleDict({k: nn.Linear(n, d) for k, n in domains.items()})
        blocks, c_in = [], d
        for c in cfg["conv_channels"]:
            blocks += [nn.Conv1d(c_in, c, cfg["conv_kernel"], padding=cfg["conv_kernel"] // 2),
                       nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c
        self.conv = nn.Sequential(*blocks)
        self.lstm = nn.LSTM(c_in, cfg["lstm_hidden"], num_layers=cfg["lstm_layers"], batch_first=True,
                            bidirectional=True, dropout=cfg["dropout"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.heads = nn.ModuleDict({h: nn.Linear(2 * cfg["lstm_hidden"], HEADS[h]) for h in heads})

    def forward(self, x: torch.Tensor, domain: str) -> dict[str, torch.Tensor]:
        """x: (batch, T, N) normalised windows, all from one domain."""
        z = self.adapters[domain](x)                    # (B, T, 64)
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)  # (B, T/8, 128)
        z, _ = self.lstm(z)
        z = self.drop(z.mean(dim=1))
        return {h: head(z) for h, head in self.heads.items()}


def masked_loss(out: dict, labels: dict, weights: dict, class_weights: dict) -> tuple[torch.Tensor, dict]:
    """Sum over heads of weight * cross-entropy over the windows that have that label (-1 ignored)."""
    total, parts = 0.0, {}
    for h, logits in out.items():
        y = labels[h]
        if (y >= 0).any():
            loss = nn.functional.cross_entropy(logits, y, weight=class_weights.get(h), ignore_index=-1)
            total = total + weights.get(h, 1.0) * loss
            parts[h] = float(loss.detach())
    return total, parts


def save(path: Path, model: CNNBiLSTM, extra: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "domains": model.domains, "heads": model.head_names,
                **extra}, path)


def load(path: Path) -> tuple[CNNBiLSTM, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = CNNBiLSTM(ck["domains"], ck["heads"], ck["cnn_config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
