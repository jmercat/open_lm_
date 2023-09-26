# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import torch
import torch.nn as nn
from typing import Tuple

# from einops import repeat, rearrange
from open_lm.positional_embedding.utils import apply_rotary_pos_emb
from open_lm.positional_embedding.rotary import RotaryEmbedding


class XPos(RotaryEmbedding):
    def __init__(self, head_dim, num_heads, scale_base=2048, is_multiscale=True) -> None:
        super().__init__(head_dim)

        self.scale_base = scale_base
        scale_dim = (torch.arange(0, head_dim, 2) + 0.4 * head_dim) / (1.4 * head_dim)
        if is_multiscale:
            scale_heads = torch.arange(1, num_heads+1, 1)*(2/num_heads)
            # Scale shape is (1, num_heads, head_dim/2)
            self.register_buffer(
                "scale", scale_heads[None, None, :, None] * scale_dim[None, None, None, :]
            )
        else:
            self.register_buffer("scale", scale_dim[None, None, None, :])

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._cos_cached, self._sin_cached = self._update_cos_sin_tables(
            k
        )
        length = q.shape[1]
        min_pos = -length // 2
        max_pos = length + min_pos
        scale = self.scale ** torch.arange(min_pos, max_pos, 1, device=self.scale.device).view(1, length, 1, 1).div(self.scale_base)
        scale = scale[:, : q.shape[1], :, :].repeat(1, 1, 1, 2)

        return (
            apply_rotary_pos_emb(q, self._cos_cached, self._sin_cached, scale),
            apply_rotary_pos_emb(k, self._cos_cached, self._sin_cached, scale),
        )

class XPosWithCast(XPos):
    def forward(self, q, k, v):
        q, k = super().forward(q, k)
        return q.to(v.dtype), k.to(v.dtype), v