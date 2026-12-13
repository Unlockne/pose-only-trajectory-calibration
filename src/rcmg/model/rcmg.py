"""The RCMG predictor: frozen DINOv2 tokens + DistilBERT fusion + factorised heads.

The network implements the architecture of the paper.  Robot conditioning enters
**only** through the scalar anchor, which is applied outside the network, so the
forward pass is identical for every arm; only the anchor passed to the loss and
to the decoder changes.

This module requires ``torch`` and ``transformers``; it is imported lazily by the
pipeline so that the data and evaluation layers stay usable without a GPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rcmg.config import K_SUB, MAX_STEPS, N_LENGTH_BINS, N_MANEUVERS, N_STATIONS

N_VISUAL_TOKENS = 17  # 1 class token + 4x4 pooled patch grid
TEXT_MODEL = "distilbert-base-uncased"
VISION_MODEL = "facebook/dinov2-base"


class RCMGNet(nn.Module):
    """Shared visual-language predictor with four factorised heads."""

    def __init__(self, hidden: int = 768, head_hidden: int = 1024, k_sub: int = K_SUB,
                 n_maneuvers: int = N_MANEUVERS, n_bins: int = N_LENGTH_BINS,
                 max_steps: int = MAX_STEPS, n_stations: int = N_STATIONS) -> None:
        super().__init__()
        from transformers import DistilBertModel  # noqa: PLC0415

        self.encoder = DistilBertModel.from_pretrained(TEXT_MODEL)
        self.visual_proj = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.visual_type = nn.Parameter(torch.zeros(N_VISUAL_TOKENS, hidden))
        self.k_sub, self.n_man, self.n_bins, self.max_steps = k_sub, n_maneuvers, n_bins, max_steps
        self.n_stations = n_stations
        self.shared = nn.Sequential(nn.Linear(hidden, head_hidden), nn.GELU())
        self.man_head = nn.Linear(head_hidden, n_maneuvers)
        self.sub_head = nn.Linear(head_hidden, n_maneuvers * k_sub)
        self.len_head = nn.Linear(head_hidden, n_maneuvers * k_sub * n_bins)
        self.step_head = nn.Linear(head_hidden, max_steps)
        self.shape = nn.Parameter(torch.zeros(n_maneuvers, k_sub, n_stations, 3))

    def goal_feature(self, visual_tokens: torch.Tensor, input_ids: torch.Tensor,
                     attention_mask: torch.Tensor) -> torch.Tensor:
        """``visual_tokens [B, 17, 768]`` + word ids -> ``h`` at the CLS position."""
        words = self.encoder.embeddings.word_embeddings(input_ids)
        x = torch.cat([self.visual_proj(visual_tokens) + self.visual_type, words], dim=1)
        mask = torch.cat([attention_mask.new_ones(visual_tokens.shape[:2]), attention_mask], dim=1)
        return self.encoder(inputs_embeds=x, attention_mask=mask).last_hidden_state[:, 17]

    def heads(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.shared(h)
        b = h.shape[0]
        return {
            "m": self.man_head(z),
            "j": self.sub_head(z).view(b, self.n_man, self.k_sub),
            "dl": self.len_head(z).view(b, self.n_man, self.k_sub, self.n_bins),
            "t": self.step_head(z),
            "U": self.shape,
        }

    def forward(self, visual_tokens, input_ids, attention_mask) -> dict[str, torch.Tensor]:
        return self.heads(self.goal_feature(visual_tokens, input_ids, attention_mask))
