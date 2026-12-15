"""Duration-agnostic, lead-masked ECG classifier.

Input is a batch of multi-lead windows.  A window has a variable number of
samples (any duration) and a variable set of observed leads.  The model never
sees zero padding: missing leads are not fed at all, and short windows are
shorter tensors.

    per-lead stem  ->  cross-lead attention  ->  dilated temporal blocks
                   ->  masked attention pooling  ->  5 superclass logits

Design notes
------------
* The lead stem is shared over leads and uses a small number of channels, so
  the whole model stays under 0.25 M parameters.
* Lead attention gives each observed lead a weight; the weights are returned so
  the paper can show which lead the model uses at short durations.
* Temporal attention pooling weights each time step; the weights are also
  returned for the "where does the evidence sit in time" figure.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int = 1,
                 dilation: int = 1, drop: float = 0.1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, padding=pad,
                              dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(F.gelu(self.bn(self.conv(x))))


class ResidualBlock(nn.Module):
    def __init__(self, c: int, k: int = 3, dilation: int = 1, drop: float = 0.1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv1 = nn.Conv1d(c, c, k, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, k, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        h = self.drop(self.bn2(self.conv2(h)))
        return F.gelu(x + h)


class LeadTemporalNet(nn.Module):
    """Shared-lead, masked, duration-agnostic ECG classifier."""

    def __init__(self, n_classes: int = 5, n_leads: int = 12, width: int = 32,
                 drop: float = 0.1, pool: str = "attn"):
        super().__init__()
        self.pool = pool
        w = width
        # per-lead stem: each lead is encoded alone at first
        self.stem = nn.Sequential(
            ConvBlock(1, w // 2, 15, stride=2, drop=drop),
            ConvBlock(w // 2, w, 11, stride=2, drop=drop),
            ConvBlock(w, w, 7, stride=2, drop=drop),
        )
        # cross-lead mixing: learned lead embedding + masked attention
        self.lead_emb = nn.Parameter(torch.zeros(n_leads, w))
        self.lead_score = nn.Sequential(nn.Linear(w, w // 2), nn.Tanh(),
                                        nn.Linear(w // 2, 1))
        self.lead_mix = nn.Sequential(nn.Linear(w, w), nn.GELU(),
                                      nn.Linear(w, w), nn.GELU())
        # temporal context
        self.temporal = nn.Sequential(
            ResidualBlock(w, 3, 1, drop),
            ResidualBlock(w, 3, 2, drop),
            ResidualBlock(w, 3, 4, drop),
        )
        self.time_score = nn.Sequential(nn.Linear(w, w // 2), nn.Tanh(),
                                        nn.Linear(w // 2, 1))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(w * 2, w),
                                  nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(w, n_classes))

    def forward(self, x: torch.Tensor, lead_mask: Optional[torch.Tensor] = None,
                return_attn: bool = False):
        """x: (B, L, T) observed leads stacked, or (B, 12, T) with lead_mask.

        Returns logits (B, n_classes).  With return_attn, also returns a dict
        of lead weights (B, 12) and time weights (B, T').
        """
        b, l, t = x.shape
        hs = self.stem(x.reshape(b * l, 1, t))
        h = hs.reshape(b, l, hs.shape[1], hs.shape[-1])
        h = h + self.lead_emb[:l].view(1, l, -1, 1)
        s = self.lead_score(h.mean(-1)).squeeze(-1)          # (B, L)
        if lead_mask is not None:
            s = s.masked_fill(lead_mask < 0.5, -1e4)
        alpha = torch.softmax(s, dim=1)
        # attention-weighted sum of per-lead features, then a small MLP
        pooled = (h * alpha[:, :, None, None]).sum(1)        # (B, C, T')
        pooled = pooled + self.lead_mix(pooled.transpose(1, 2)).transpose(1, 2)

        z = self.temporal(pooled)
        ts = self.time_score(z.transpose(1, 2)).squeeze(-1)  # (B, T')
        if self.pool == "mean":
            beta = torch.full_like(ts, 1.0 / ts.shape[1])
        else:
            beta = torch.softmax(ts, dim=1)
        feats = torch.cat([(z * beta[:, None, :]).sum(-1),
                           z.mean(-1)], dim=1)
        logits = self.head(feats)
        if return_attn:
            return logits, {"lead": alpha, "time": beta}
        return logits


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_model(name: str = "ltn", **kw) -> nn.Module:
    """Small registry so ablations keep one entry point."""
    if name == "ltn":
        return LeadTemporalNet(**kw)
    raise KeyError(name)
