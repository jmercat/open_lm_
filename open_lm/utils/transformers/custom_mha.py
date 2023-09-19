from einops import rearrange
import torch
import torch.nn as nn
import math


def custom_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, activation: str = nn.Softmax(), causal: bool = True, dropout_p: float = 0.0):
    """
    Custom attention function for OpenLM.
    This is not an efficient implementation, but it is easy to understand and to modify.
    Here the activation function that is applied to the attention matrix can be changed.

    Args:
        q: Queries tensor of shape [batchsize, seqlen, n_heads, head_dim]
        k: Keys tensor of shape [batchsize, seqlen, n_heads, head_dim]
        v: Values tensor of shape [batchsize, seqlen, n_heads, head_dim]
        activation: Activation function to apply to the attention matrix
        causal: Whether to apply causal masking to the attention matrix
        dropout_p: Dropout probability to apply to the attention matrix

    Returns:
        Output tensor of shape [batchsize, seqlen, n_heads, head_dim]
    """
    # q: [batchsize, seqlen, n_heads, head_dim]
    # k: [batchsize, seqlen, n_heads, head_dim]
    # v: [batchsize, seqlen, n_heads, head_dim]
    # causal: bool
    # dropout_p: float
    # output: [batchsize, seqlen, n_heads, head_dim]
    coef = math.sqrt(q.shape[-1])
    # attn: [batchsize, n_heads, seqlen, seqlen]
    att = torch.einsum("bqhd,bkhd->bhqk", q, k) / coef
    if causal:
        mask = nn.functional.dropout(torch.ones(att.shape[-2:]), p=dropout_p, training=q.requires_grad)
        mask = ~torch.tril(mask, diagonal=1).bool()
    else:
        mask = ~nn.functional.dropout(torch.ones(att.shape[-2:]), p=dropout_p, training=q.requires_grad).bool()
    att.masked_fill_(mask, float("-inf"))
    att = activation(att)
    output = torch.einsum("bhqk,bkhd->bqhd", att, v)
    return output
