import torch

@torch.jit.script
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


@torch.jit.script
def apply_rotary_pos_emb(x, cos, sin, scale):
    # NOTE: This could probably be moved to Triton

    # Handle a possible sequence length mismatch in between q and k
    cos = cos[:, : x.shape[1], :, :]*scale
    sin = sin[:, : x.shape[1], :, :]*scale

    return (x * cos) + (rotate_half(x) * sin)
