import math
import torch
from lightning_attn import lightning_attn_func as lightning_attn_ops
from lightning_attn import linear_attn as linear_attn_decay_ops
# from open_lm.attention.lightning_attn2_dd import lightning_attn_func_dd as lightning_attn_ops_dd
# from fla.ops.gla import chunk_gla, fused_chunk_gla, fused_recurrent_gla
# from fla.ops.retention import parallel_retention as linear_attn_decay_ops
from typing import Tuple


MASK = torch.tril(torch.ones(1, 1, 1024, 1024, requires_grad=False), diagonal=0) == 0

def no_slope_tensor(n_attention_heads: int, device: torch.device, dtype: torch.dtype):
    # h, 1, 1
    slopes = torch.zeros(n_attention_heads, 1, 1, device=device, dtype=dtype)

    return slopes

def get_slopes_power_of_2(n, depth, start):
    ratio = 2 ** (-(2 ** -(math.log2(n) - depth//2)))
    if start is None:
        start = ratio
    return [start * ratio**i for i in range(n)]

def get_slopes(n, depth, start):
    if math.log2(n).is_integer():
        return get_slopes_power_of_2(
            n, depth, start
        )  # In the paper, we only train models that have 2^a heads for some a. This function has
    else:  # some good properties that only occur when the input is a power of 2. To maintain that even
        closest_power_of_2 = 2 ** math.floor(
            math.log2(n)
        )  # when the number of heads is not a power of 2, we use this workaround.
        return (
            get_slopes_power_of_2(closest_power_of_2, depth, start)
            + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
        )

def depth_slope_tensor(n_attention_heads: int, depth: int, start: float, device: torch.device, dtype: torch.dtype):

    if depth is None:
        head_count = torch.arange(n_attention_heads, device=device, dtype=dtype)
        gamma = 1 - torch.exp2(-5 - head_count.float())
        slopes = -torch.log(gamma.unsqueeze(-1))
    else:
        # h, 1, 1
        slopes = torch.tensor(get_slopes(n_attention_heads, depth, start), dtype=dtype, device=device).reshape(
            n_attention_heads, 1,
        )
    return slopes
 

def lightning_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, start: float = None, use_decay: bool = True, normalize: bool = False) -> torch.Tensor:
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
    assert causal
    h = q.shape[1]
    if use_decay:
        s = depth_slope_tensor(h, depth, start, q.device, torch.float32)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)
    output = lightning_attn_ops(q, k * qk_scale, v, s)
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


def associative_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, start: float = None, use_decay: bool = True, normalize: bool = False) -> torch.Tensor:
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
    assert causal
    h = q.shape[1]
    if use_decay:
        s = depth_slope_tensor(h, depth, start, q.device, torch.float32)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)
    
    # normalize k
    eps = 1e-8
    k = k / (torch.norm(k, dim=-1, keepdim=True) + eps)
    delta_rule = lightning_attn_ops(k.clone(), k * qk_scale, v, s)
    update_v = v.clone()
    update_v[:, :, 1:] = v[:, :, 1:] - delta_rule[:, :, :-1]
    update_v = update_v
    output = lightning_attn_ops(q.contiguous(), k * qk_scale, update_v, s)
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


@torch.jit.script
def _get_decay(decay: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    q_decay = torch.exp2(-(decay / 20).cumsum(-1)).clamp(min=1e-16, max=1e-16)
    k_decay = q_decay.clone().flip(-1)
    qk_decay_scale = 1.0 / (q_decay[..., 0:1] * k_decay[..., 0:1]).clamp_min(1e-16)
    q_decay = (q_decay).unsqueeze(-1)
    k_decay = (k_decay * qk_decay_scale).unsqueeze(-1)
    return q_decay, k_decay


# @torch.jit.script
def linear_attn_decay_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, start: float = None, normalize: bool = False) -> torch.Tensor:
    h = q.shape[1]
    s = depth_slope_tensor(h, depth, start, q.device, torch.float32)
    output = linear_attn_decay_ops(q, k * qk_scale, v, s)
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


def linearflash_attn_gla_func(q, k, v, causal: bool, qk_scale: float, decay: int = None, normalize: bool = False, recurrent_state: torch.tensor = None) -> torch.Tensor:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if decay is not None:
        decay = decay.contiguous()
    if recurrent_state is not None and q.shape[2] > 1:
        output = fused_chunk_gla(q, k, v, -decay, scale=qk_scale, state=recurrent_state)
    elif recurrent_state is not None and q.shape[2] == 1:
        output = fused_recurrent_gla(q, k, v, -decay, scale=qk_scale, state=recurrent_state)
    else:
        output, _ = fused_chunk_gla(q, k, v, -decay, scale=qk_scale)

    if normalize:
        assert recurrent_state is None
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


# @torch.jit.script
def linear_attn_dd_func(q, k, v, causal: bool, qk_scale: float, decay: torch.Tensor, normalize: bool=False) -> torch.Tensor:
    """
    This is the linear attention function.
    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
        decay: decay factor for the attention weights
        normalize: whether to normalize the output by the sum of the attention weights
    """
    # assert causal, "Only causal attention is supported"
    batch, heads, seq_len, _ = q.shape
    decay_vec = decay.cumsum(-1).clone()
    mask = torch.tril(torch.ones(size=(1, 1, seq_len, seq_len), device=q.device), diagonal=0) == 0
    decay = torch.zeros((batch, heads, seq_len, seq_len), device=q.device, dtype=q.dtype)
    indices = torch.arange(seq_len, device=q.device)
    indices = indices.unsqueeze(-1) - indices.unsqueeze(-2) - 1
    decay = decay_vec[:, :, indices].clone()
    decay = decay.masked_fill(indices < 0, 0)
    decay = decay.masked_fill(mask, float("inf"))
    # decay = torch.exp2(decay.min(-1, keepdim=True).values.min(-2, keepdim=True).values - decay).to(v.dtype)
    decay = torch.exp2(-decay).to(v.dtype)
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    output = (lin_attention * decay) @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
    # if normalize:
    #     norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
    #     return output / norm.unsqueeze(-1)
    # else:
    return output


def lightning_attn_dd_func(q, k, v, causal: bool, qk_scale: float, decay: torch.Tensor, normalize: bool=False) -> torch.Tensor:
    """
    This is the linear attention function.
    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
        decay: decay factor for the attention weights
        normalize: whether to normalize the output by the sum of the attention weights
    """
    # assert causal, "Only causal attention is supported"

    output = lightning_attn_dd_func(q, k, v, causal, qk_scale, decay)
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


@torch.jit.script
def linear_attn_func(q, k, v, causal: bool, qk_scale: float, normalize: bool=False) -> torch.Tensor:
    """
    This is the linear attention function.
    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
        normalize: whether to normalize the output by the sum of the attention weights
    """
    assert causal, "Only causal attention is supported"
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0
    lin_attention = lin_attention.masked_fill(mask, float(0.0))
    output = lin_attention @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2) * qk_scale), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output

@torch.jit.script
def linear_norm_attn_func(q, k, v, causal: bool, qk_scale: float, normalize: bool = False) -> torch.Tensor:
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
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output


@torch.jit.script
def linear_quadratic_attn_func(q, k, v, causal: bool, qk_scale: float, normalize: bool = False) -> torch.Tensor:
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
    if normalize:
        norm = torch.clamp_min(quad_lin_attention.cumsum(-1), 1e-6)
        quad_lin_attention = quad_lin_attention / norm
    # quad_lin_attention = (1.0 + 0
    # .5 * lin_attention) * lin_attention
    output = quad_lin_attention @ v
    #norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
    # return output / norm.unsqueeze(-1)
    return output


@torch.jit.script
def linear_taylor_attn_func(q, k, v, causal: bool, qk_scale: float, normalize: bool = False) -> torch.Tensor:
    """
    This is the quadratic attention function, which is a kernel quadratic approximation of the softmax function.

    Args:
        q: queries, shape (batch_size, num_heads, seq_len, dim_qk)
        k: keys, shape (batch_size, num_heads, seq_len, dim_qk)
        v: values, shape (batch_size, num_heads, seq_len, dim_v)
        causal: whether to apply a causal mask
        qk_scale: scale factor for queries and keys
    """

    # Calculate qq and kk using the provided code
    qq = 2 * (q.unsqueeze(-1) * q.unsqueeze(-2)).clone()
    # divide by 2 the diagonal terms
    qq[:, :, :, torch.arange(qq.shape[-1]), torch.arange(qq.shape[-1])] *= 0.5
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(qq[:1, :1]), diagonal=0) == 1
    qq = torch.masked_select(qq, mask).reshape(qq.shape[0], qq.shape[1], qq.shape[2], -1)

    kk = (k.unsqueeze(-1) * k.unsqueeze(-2)).clone()
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(kk[:1, :1]), diagonal=0) == 1
    kk = torch.masked_select(kk, mask).reshape(kk.shape[0], kk.shape[1], kk.shape[2], -1)
    taylor_q = torch.cat([torch.ones_like(q[..., :1]), q, qq], -1)
    taylor_k = torch.cat([torch.ones_like(k[..., :1]), k * qk_scale, 0.5 * kk * qk_scale * qk_scale], -1)

    taylor_attention = taylor_q @ (taylor_k.transpose(-2, -1))

    # Compute the KV matrix, namely the dot product of keys and values so
    # that we never explicitly compute the attention matrix and thus
    # decrease the complexity
    # The softmax Taylor approximation to
    # the second order makes the complexity l*d^3 instead of l*d^2
    if causal:
        mask = torch.tril(torch.ones_like(taylor_attention[:1, :1]), diagonal=0) == 0
        taylor_attention = taylor_attention.masked_fill(mask, float(0.0))

    output = taylor_attention @ v
    if normalize:
        norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", taylor_q, taylor_k.cumsum(2)), 1e-6)
        return output / norm.unsqueeze(-1)
    else:
        return output
    

def lightning_taylor_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, start: float = None, use_decay: bool = True, normalize: bool = False) -> torch.Tensor:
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
        s = depth_slope_tensor(h, depth, start, q.device, torch.float32)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)

    # Calculate qq and kk using the provided code
    qq = 2 * (q.unsqueeze(-1) * q.unsqueeze(-2)).clone()
    # divide by 2 the diagonal terms
    qq[:, :, :, torch.arange(qq.shape[-1]), torch.arange(qq.shape[-1])] *= 0.5
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(qq[:1, :1]), diagonal=0) == 1
    qq = torch.masked_select(qq, mask).reshape(qq.shape[0], qq.shape[1], qq.shape[2], -1)

    kk = (k.unsqueeze(-1) * k.unsqueeze(-2)).clone()
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(kk[:1, :1]), diagonal=0) == 1
    kk = torch.masked_select(kk, mask).reshape(kk.shape[0], kk.shape[1], kk.shape[2], -1)

    # Add 0 so that the dim is multiplied by 4 and stays a power of 2
    dim_q = 1 + q.shape[-1] + qq.shape[-1]
    next_power_of_2 = 2**math.ceil(math.log2(dim_q))
    diff = int(next_power_of_2 - dim_q)
    taylor_q = torch.cat([torch.zeros((*q.shape[:-1], diff), device=q.device, dtype=q.dtype), torch.ones_like(q[..., :1]), q, qq], -1).contiguous()
    taylor_k = torch.cat([torch.zeros((*k.shape[:-1], diff), device=k.device, dtype=k.dtype), torch.ones_like(k[..., :1]), k * qk_scale, 0.5 * kk * qk_scale * qk_scale], -1).contiguous()
    if normalize:
        norm = torch.clamp_min(torch.einsum("nlhd, nlhd->nlh", taylor_q, taylor_k.cumsum(2)), 1e-6).unsqueeze(-1)
        return lightning_attn_ops(taylor_q, taylor_k / norm, v, s)
    else:
        return lightning_attn_ops(taylor_q, taylor_k, v, s)


def lightning_quadratic_attn_func(q, k, v, causal: bool, qk_scale: float, depth: int = None, start: float = None, use_decay: bool = True, normalize: bool = False) -> torch.Tensor:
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
        s = depth_slope_tensor(h, depth, start, q.device, torch.float32)
    else:
        s = no_slope_tensor(h, q.device, q.dtype)

    # Calculate qq and kk using the provided code
    qq = 2 * (q.unsqueeze(-1) * q.unsqueeze(-2)).clone()
    # divide by 2 the diagonal terms
    qq[:, :, :, torch.arange(qq.shape[-1]), torch.arange(qq.shape[-1])] *= 0.5
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(qq[:1, :1]), diagonal=0) == 1
    qq = torch.masked_select(qq, mask).reshape(qq.shape[0], qq.shape[1], qq.shape[2], -1)

    kk = (k.unsqueeze(-1) * k.unsqueeze(-2)).clone()
    # Select the lower triangular part
    mask = torch.tril(torch.ones_like(kk[:1, :1]), diagonal=0) == 1
    kk = torch.masked_select(kk, mask).reshape(kk.shape[0], kk.shape[1], kk.shape[2], -1)

    # Add 0 so that the dim is multiplied by 4 and stays a power of 2
    dim_q = qq.shape[-1]
    next_power_of_2 = 2**math.ceil(math.log2(dim_q))
    diff = int(next_power_of_2 - dim_q)
    taylor_q = torch.cat([torch.zeros((*q.shape[:-1], diff), device=q.device, dtype=q.dtype), qq], -1).contiguous()
    taylor_k = torch.cat([torch.zeros((*k.shape[:-1], diff), device=k.device, dtype=k.dtype), 0.5 * kk * qk_scale * qk_scale], -1).contiguous()
    if normalize:
        norm = torch.clamp_min(torch.einsum("nlhd, nlhd->nlh", taylor_q, taylor_k.cumsum(2)), 1e-6).unsqueeze(-1)
        return lightning_attn_ops(taylor_q, taylor_k / norm, v, s)
    else:
        return lightning_attn_ops(taylor_q, taylor_k, v, s)

