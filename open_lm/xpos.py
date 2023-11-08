# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import torch
import torch.nn as nn
from einops import repeat, rearrange


def fixed_pos_embedding(x):
    _, seq_len, dim = x.shape
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim) / dim))
    sinusoid_inp = torch.einsum(
        "i , j -> i j", torch.arange(0, seq_len, dtype=torch.float), inv_freq
    ).to(x)
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


def rotate_every_two(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x = torch.stack((-x2, x1), dim=-1)
    x = rearrange(x, "... d j -> ... (d j)")
    return x


def duplicate_interleave(m):
    """
    A simple version of `torch.repeat_interleave`
    for duplicating a matrix while interleaving the copy.
    """
    # Repeat, interleaving the copy
    m = repeat(m, "n d -> () n () (d repeat)", repeat=2)
    return m


def apply_rotary_pos_emb(x, sin, cos, scale=1):
    sin = torch.einsum("ld, hld -> hld", sin, scale)
    cos = torch.einsum("ld, hld -> hld", cos, scale)
    sin = repeat(sin, "h l d -> () h l (d repeat)", repeat=2)
    cos = repeat(cos, "h l d -> () h l (d repeat)", repeat=2)

    return (x * cos) + (rotate_every_two(x) * sin)


class XPOS(nn.Module):
    def __init__(self, head_dim, num_heads, scale_base=512):
        super().__init__()
        self.head_dim = head_dim
        self.scale_base = scale_base
        scale_dim = (torch.arange(0, head_dim, 2) + 0.4 * head_dim) / (1.4 * head_dim)
        scale_heads = torch.arange(1, num_heads + 1, 1) * (2 / num_heads)
        # Scale shape is (num_heads, 1, head_dim/2)
        self.register_buffer(
            "scale", scale_heads[:, None, None] * scale_dim[None, None, :]
        )
        print(f"head_dim: {head_dim}")

    def forward(self, x, offset=0, downscale=False):
        # x shape is (batch_size, num_heads, length, head_dim)
        length = x.shape[-2]
        min_pos = -(length + offset) // 2
        max_pos = length + offset + min_pos
        # scale shape becomes (num_heads, length, head_dim/2)
        scale = self.scale ** torch.arange(min_pos, max_pos, 1).view(1, -1, 1).to(
            self.scale
        ).div(self.scale_base)
        sin, cos = fixed_pos_embedding(scale)

        if scale.shape[0] > length:
            scale = scale[:, -length:]
            sin = sin[-length:]
            cos = cos[-length:]

        if downscale:
            scale = 1 / scale

        x = apply_rotary_pos_emb(x, sin, cos, scale)
        return x
