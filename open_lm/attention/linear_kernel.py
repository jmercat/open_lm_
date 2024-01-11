import torch

MASK = torch.tril(torch.ones(1, 1, 1024, 1024, requires_grad=False), diagonal=0) == 0


@torch.jit.script
def linear_attn_func(q, k, v, causal: bool, qk_scale: float) -> torch.Tensor:
    assert causal, "Only causal attention is supported"
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0
    lin_attention = lin_attention.masked_fill(mask, float(0.0))
    output = lin_attention @ v  # (B, nh, T, T) x (B, nh, T, h[s) -> (B, nh, T, hs)
    norm = torch.clamp_min(torch.einsum("nhld, nhld->nhl", q, k.cumsum(2)), 1e-6)
    return output / norm.unsqueeze(-1)


@torch.jit.script
def linear_quadratic_attn_func(q, k, v, causal: bool, qk_scale: float):
    lin_attention = q @ (k.transpose(-2, -1) * qk_scale)
    mask = torch.tril(torch.ones_like(lin_attention[:1, :1]), diagonal=0) == 0

    # Compute the KV matrix, namely the dot product of keys and values so
    # that we never explicitly compute the attention matrix and thus
    # decrease the complexity
    # The softmax Taylor approximation to
    # the second order makes the complexity l*d^3 instead of l*d^2
    lin_attention = lin_attention.masked_fill(mask, float(0.0))

    norm = norm + torch.einsum("nhld, nhld->nhl", q, k.cumsum(2))
    kk = torch.einsum("nhsd, nhse->nhsde", k, k).cumsum(2)
    qq = torch.einsum("nhld, nhle->nhlde", q, q).cumsum(2)
    norm = torch.clamp_min(norm + 0.5 * torch.einsum("nhlde, nhsde->nhl", qq, kk), 1e-6)  # normalization is thrown away
    output = (lin_attention + 0.5 * lin_attention * lin_attention) @ v

    return output


@torch.jit.script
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
