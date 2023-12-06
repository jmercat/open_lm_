import math

import torch
import xformers.ops as xops
from torch import nn

from open_lm.params import Params
from open_lm.positional_embedding import get_pos_embed


def xformers_attn(queries, keys, values, causal):
    # xformers assumes q, k, v are [batch, seq_len, heads, embed_dim]
    mask = None
    if causal:
        mask = xops.LowerTriangularMask()
    return xops.memory_efficient_attention(queries, keys, values, attn_bias=mask)


def get_attn_func(args: Params):
    if getattr(args, "attention_type", "xformers") == "xformers":
        return xformers_attn
    elif getattr(args, "attention_type", "xformers") == "flash":
        from flash_attn import flash_attn_func

        return flash_attn_func
    else:
        print(f"Unknown attention function {getattr(args, 'attention_type', 'xformers')}, using xformers")
        return xformers_attn


class CustomAttn(nn.Module):
    def __init__(self, layer_id, args: Params, divisor=1, multiplier=1):
        super().__init__()
        self.n_heads = args.n_heads
        self.head_dim = args.dim // args.n_heads
        self.multiplier = multiplier
        self.divisor = divisor
        self.in_proj = nn.Linear(args.dim, 3 * args.n_heads * self.head_dim * multiplier, bias=False)
        self.out_proj = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        self.pos_embed = get_pos_embed(args)
        self.attn_fn = get_attn_func(args)
        self.apply_qk_norm = args.apply_qk_norm
        # self.extra_kv = 8
        # self.offline_k = nn.Parameter(torch.randn(1, self.extra_kv, args.n_heads * self.head_dim))
        # self.offline_v = nn.Parameter(torch.randn(1, self.extra_kv, args.n_heads * self.head_dim))
        # self.zero_q = nn.Parameter(torch.zeros(1, self.extra_kv, args.n_heads * self.head_dim))

        # initialize weights by trunc_normal(1/sqrt(fan_in))
        std = 1.0 / math.sqrt(args.dim)
        torch.nn.init.trunc_normal_(self.in_proj.weight, std=std, a=-3 * std, b=3 * std)

        # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
        std = std / math.sqrt(2 * (layer_id + 1))
        torch.nn.init.trunc_normal_(self.out_proj.weight, std=std, a=-3 * std, b=3 * std)

        # initialize norm layers for queries and keys if needed
        self.q_norm = (
            args.norm_type(
                args.n_heads * self.head_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            args.norm_type(
                args.n_heads * self.head_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, causal=True, past_key_value=None, use_cache=False):
        # batchsize = x.shape[0]
        # if x.dtype != self.offline_k.dtype or self.offline_k.shape[0] != x.shape[0]:
        #     self.offline_k = self.offline_k.to(x.dtype).expand(batchsize, self.extra_kv, self.n_heads * self.head_dim).contiguous()
        #     self.offline_v = self.offline_v.to(x.dtype).expand(batchsize, self.extra_kv, self.n_heads * self.head_dim).contiguous()
        #     self.zero_q = self.zero_q.to(x.dtype).expand(batchsize, self.extra_kv, self.n_heads * self.head_dim).contiguous()

        if self.multiplier > 1:
            queries, keys, vals = self.in_proj(x).chunk(3, dim=-1)
            k_len = keys.shape[1]
            batch_size, q_len, dim = queries.shape
            queries = queries.reshape(batch_size, q_len * self.multiplier, self.n_heads * self.head_dim)
            keys = keys.reshape(batch_size, k_len * self.multiplier, self.n_heads * self.head_dim)
            vals = vals.reshape(batch_size, k_len * self.multiplier, self.n_heads * self.head_dim)
        elif self.divisor > 1:
            queries, keys, vals = self.in_proj(x[:, ::self.divisor]).chunk(3, dim=-1)
        else:
            queries, keys, vals = self.in_proj(x).chunk(3, dim=-1)

        batchsize, q_len, dim = queries.shape

        # # add extra kv
        # keys = torch.cat([self.offline_k, keys], dim=1).contiguous()
        # vals = torch.cat([self.offline_v, vals], dim=1).contiguous()
        # queries = torch.cat([self.zero_q, queries], dim=1).contiguous()

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        # queries = queries.view(batchsize, q_len + self.extra_kv, self.n_heads, self.head_dim)
        # keys = keys.view(batchsize, q_len + self.extra_kv, self.n_heads, self.head_dim)
        # vals = vals.view(batchsize, q_len + self.extra_kv, self.n_heads, self.head_dim)

        queries = queries.view(batchsize, q_len, self.n_heads, self.head_dim)
        keys = keys.view(batchsize, q_len, self.n_heads, self.head_dim)
        vals = vals.view(batchsize, q_len, self.n_heads, self.head_dim)

        past_length = 0 if past_key_value is None else past_key_value[0].shape[1]
        queries, keys, vals = self.pos_embed(queries, keys, vals, offset=past_length)

        if past_key_value is not None and use_cache:
            keys = torch.cat([past_key_value[0], keys], dim=1)
            vals = torch.cat([past_key_value[1], vals], dim=1)

        if use_cache:
            past_key_value = (keys, vals)

        # If queries have shape [batch, 1, heads, dim] it means there is only one query in the sequence.
        # In this case, there is no notion of causal masking, so we can just set causal to False.
        # This is actually needed to get the desired behavior with some implementations of attn_fn with causal masking (e.g. xformers).
        output = self.attn_fn(
            queries,
            keys,
            vals,
            causal=(causal and queries.shape[1] > 1),
        )
        # output = output[:, -q_len:]

        output = output.view(batchsize, q_len, -1)

        return self.out_proj(output), past_key_value
