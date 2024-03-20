import math
import torch
from lightning_attn import lightning_attn_func as lightning_attn_ops
from lightning_attn import linear_attn as linear_attn_decay_ops


MASK = torch.tril(torch.ones(1, 1, 1024, 1024, requires_grad=False), diagonal=0) == 0


def no_slope_tensor(n_attention_heads: int, device: torch.device, dtype: torch.dtype):
    # h, 1, 1
    slopes = torch.zeros(n_attention_heads, 1, 1, device=device, dtype=dtype)

    return slopes


def depth_slope_tensor(n_attention_heads: int, depth: int, device: torch.device, dtype: torch.dtype):
    if depth is None:
        depth = 6
    def get_slopes(n):
        def get_slopes_power_of_2(n):
            start = 2 ** (-(2 ** -(math.log2(n) - depth//2)))
            ratio = start
            return [start * ratio**i for i in range(n)]

        if math.log2(n).is_integer():
            return get_slopes_power_of_2(
                n
            )  # In the paper, we only train models that have 2^a heads for some a. This function has
        else:  # some good properties that only occur when the input is a power of 2. To maintain that even
            closest_power_of_2 = 2 ** math.floor(
                math.log2(n)
            )  # when the number of heads is not a power of 2, we use this workaround.
            return (
                get_slopes_power_of_2(closest_power_of_2)
                + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
            )

    # h, 1, 1
    slopes = torch.tensor(get_slopes(n_attention_heads), dtype=dtype, device=device).reshape(
        n_attention_heads, 1,
    )

    return slopes

def lightning_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, use_decay: bool = True) -> torch.Tensor:
    """
    This is the lightning attention function, which is a kernel linear approximation of the softmax function 
    Almost the same as linear_attn_func but using the triton kernel from lightning_attn and a decaying factor (from RetNet paper https://arxiv.org/pdf/2307.08621.pdf)
    as defined by the depth_slope_tensor function (using no_slope_tensor is equivalent to linear_attn_func).
    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
        depth: (optional) depth of the model, used to compute the slope tensor
    """
    # q = torch.randn((b, h, n, d), dtype=dtype, device=device).requires_grad_()
    # k = torch.randn((b, h, n, d), dtype=dtype, device=device).requires_grad_()
    # v = torch.randn((b, h, n, e), dtype=dtype, device=device).requires_grad_()
    h = q.shape[1]
    if use_decay:
        s = depth_slope_tensor(h, depth, q.device, q.dtype)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)
    return lightning_attn_ops(q, k, v, s)


# @torch.jit.script
def linear_attn_decay_func(q, k, v, causal: bool, qk_scale: float, depth: int = None) -> torch.Tensor:
    h = q.shape[1]
    s = depth_slope_tensor(h, depth, q.device, q.dtype)
    return linear_attn_decay_ops(q, k, v, s)


@torch.jit.script
def linear_attn_func(q, k, v, causal: bool, qk_scale: float) -> torch.Tensor:
    """
    This is the linear attention function, which is a kernel linear approximation of the softmax function.

    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
    """
    assert causal, "Only causal attention is supported"
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0
    lin_attention = lin_attention.masked_fill(mask, float(0.0))
    output = lin_attention @ v  # (B, nh, T, T) x (B, nh, T, h[s) -> (B, nh, T, hs)
    # norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
    # return output / norm.unsqueeze(-1)
    return output

@torch.jit.script
def linear_norm_attn_func(q, k, v, causal: bool, qk_scale: float) -> torch.Tensor:
    """
    This is the linear attention function, which is a kernel linear approximation of the softmax function.

    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
    """
    assert causal, "Only causal attention is supported"
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0
    lin_attention = lin_attention.masked_fill(mask, float(0.0))
    output = lin_attention @ v  # (B, nh, T, T) x (B, nh, T, h[s) -> (B, nh, T, hs)
    norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
    return output / norm.unsqueeze(-1)


@torch.jit.script
def linear_quadratic_attn_func(q, k, v, causal: bool, qk_scale: float) -> torch.Tensor:
    """
    This is the quadratic attention function, which is a kernel quadratic approximation of the softmax function.

    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
    """
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0

    # Compute the KV matrix, namely the dot product of keys and values so
    # that we never explicitly compute the attention matrix and thus
    # decrease the complexity
    # The softmax Taylor approximation to
    # the second order makes the complexity l*d^3 instead of l*d^2
    if causal:
        lin_attention = lin_attention.masked_fill(mask, float(0.0))

    quad_lin_attention = lin_attention * lin_attention
    # quad_lin_attention = (1.0 + 0.5 * lin_attention) * lin_attention
    output = quad_lin_attention @ v
    #norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
    # return output / norm.unsqueeze(-1)
    return output


@torch.jit.script
def linear_taylor_attn_func(q, k, v, causal: bool, qk_scale: float) -> torch.Tensor:
    """
    This is the quadratic attention function, which is a kernel quadratic approximation of the softmax function.

    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
    """

    qq = (q * q).clone()
    kk = (k * k).clone()
    taylor_q = torch.cat([torch.ones_like(q), q, qq], -1)
    taylor_k = torch.cat([torch.ones_like(k), k, 0.5 * kk], -1)

    taylor_attention = taylor_q @ (taylor_k.transpose(-2, -1) * qk_scale)

    # Compute the KV matrix, namely the dot product of keys and values so
    # that we never explicitly compute the attention matrix and thus
    # decrease the complexity
    # The softmax Taylor approximation to
    # the second order makes the complexity l*d^3 instead of l*d^2
    if causal:
        mask = torch.tril(torch.ones_like(taylor_attention[:1, :1]), diagonal=0) == 0
        taylor_attention = taylor_attention.masked_fill(mask, float(0.0))

    output = taylor_attention @ v
    norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", taylor_q, taylor_k.cumsum(2)), 1e-6)
    return output / norm.unsqueeze(-1)

def lightning_taylor_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, use_decay: bool = True) -> torch.Tensor:
    """
    This is the lightning attention function, which is a kernel linear approximation of the softmax function 
    Almost the same as linear_attn_func but using the triton kernel from lightning_attn and a decaying factor (from RetNet paper https://arxiv.org/pdf/2307.08621.pdf)
    as defined by the depth_slope_tensor function (using no_slope_tensor is equivalent to linear_attn_func).
    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
        depth: (optional) depth of the model, used to compute the slope tensor
    """
    h = q.shape[1]
    if use_decay:
        s = depth_slope_tensor(h, depth, q.device, q.dtype)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)

    qq = (q * q).clone()
    kk = (k * k).clone()
    # Add 0 so that the dim is multiplied by 4 and stays a power of 2
    taylor_q = torch.cat([torch.zeros_like(q), torch.ones_like(q), q, qq], -1)
    taylor_k = torch.cat([torch.zeros_like(q), torch.ones_like(k), k, 0.5 * kk], -1)
    norm = torch.clamp_min(torch.einsum("nlhd, nlhd->nlh", taylor_q, taylor_k.cumsum(2)), 1e-6).unsqueeze(-1)
    return lightning_attn_ops(taylor_q, taylor_k / norm, v, s)


# @torch.jit.script
def loop_linear_attn_func(q, k, v, causal: bool, qk_scale: float, block_size: int = 512, mask=MASK) -> torch.Tensor:
    assert causal, "Only causal attention is supported"
    batch_size, num_heads, seqlen, head_dim = q.shape
    assert seqlen == k.shape[2] and seqlen == v.shape[2]
    assert block_size <= mask.shape[-1], "block_size must be lower that mask size, use linear_attn_func, or decrease block_size, or pass a bigger mask"

    output = torch.zeros_like(q)
    s = torch.zeros(batch_size, num_heads, head_dim, head_dim).to(q.device)
    mask_chunk = mask[:, :, :block_size, :block_size].to(q.device)
    for chunk in range(0, seqlen, block_size):
        q_chunk = q[:, :, chunk : chunk + block_size, :]
        k_chunk = k[:, :, chunk : chunk + block_size, :] * qk_scale
        v_chunk = v[:, :, chunk : chunk + block_size, :]
        s_n = s + k_chunk.transpose(-1, -2) @ v_chunk
        lin_attention = q_chunk @ k_chunk.transpose(-2, -1)
        lin_attention = lin_attention.masked_fill(mask_chunk, float(0.0))
        output_chunk = lin_attention @ v_chunk
        output[:, :, chunk : chunk + block_size, :] = output_chunk + (q_chunk @ s)
        s = s_n

    return output
