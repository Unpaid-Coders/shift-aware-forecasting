"""LSTM baseline with the same quantile output as QuantilePatchTST.

Same input (the last seq_len readings), same RevIN normalisation, same non-crossing quantile head and
same pinball loss as the transformer, so the only difference in the comparison is the sequence
encoder: a stacked LSTM instead of the patch transformer. The last hidden state is mapped to
pred_len x n_quantiles outputs.
"""
from typing import Sequence

import torch
from torch import nn

from .patchtst.RevIN import RevIN
from .quantile_patchtst import QuantilePatchTST


class QuantileLSTM(nn.Module):
    def __init__(self, c_in: int, seq_len: int, pred_len: int, quantiles: Sequence[float],
                 hidden: int = 128, n_layers: int = 2, dropout: float = 0.2,
                 target_ch: int = -1, revin: bool = True):
        super().__init__()
        qs = sorted(quantiles)
        assert 0.5 in qs, "quantile grid must include the median"
        self.register_buffer("quantiles", torch.tensor(qs))
        self.mid = qs.index(0.5)
        self.pred_len, self.n_q, self.target_ch, self.c_in = pred_len, len(qs), target_ch, c_in
        self.revin = RevIN(c_in, affine=False) if revin else None
        self.lstm = nn.LSTM(c_in, hidden, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, c_in * pred_len * len(qs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, C] -> quantile forecasts of the target channel, [B, H, Q]."""
        if self.revin is not None:
            x = self.revin(x, "norm")
        _, (h, _) = self.lstm(x)                                   # h: [layers, B, hidden]
        z = self.head(h[-1]).reshape(x.shape[0], self.c_in, self.pred_len, self.n_q)
        z = QuantilePatchTST.monotone(z, self.mid)                 # non-crossing quantiles
        if self.revin is not None:
            B, C = z.shape[:2]
            z = self.revin(z.permute(0, 2, 3, 1).reshape(B, -1, C), "denorm")
            z = z.reshape(B, self.pred_len, self.n_q, C).permute(0, 3, 1, 2)
        return z[:, self.target_ch]                                # [B, H, Q]
