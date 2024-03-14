import math

import torch
from torch import nn

from open_lm.params import Params
from open_lm.positional_embedding import get_pos_embed
from open_lm.attention.utils import get_attn_func
from open_lm.norms import get_norm_class
from open_lm.attention.attention_logger import AttentionLoggerSingleton


class CustomAttn(nn.Module):
    def __init__(self, layer_id, args: Params):
        super().__init__()
        self.n_heads = args.n_heads
        self.head_dim = args.head_dim
        self.n_heads_kv = args.n_heads_kv
        self.in_proj = nn.Linear(args.dim, (args.n_heads + 2 * self.n_heads_kv) * self.head_dim, bias=False)
        self.out_proj = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        self.pos_embed = get_pos_embed(args)
        self.attn_fn = get_attn_func(
            args.attn_params.name,
            args.attn_params.activation,
            args.attn_params.seq_scalar,
            args.attn_params.seq_scalar_alpha,
        )
        self.apply_qk_norm = args.apply_qk_norm

        # initialize norm layers for queries and keys if needed
        NormClass = get_norm_class(args.norm_name)
        self.q_norm = (
            NormClass(
                args.n_heads * self.head_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            NormClass(
                args.n_heads * self.head_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )

        self.layer_id = layer_id
        self.dim = args.dim
        self.reset_parameters()

    def reset_parameters(self):
        # initialize weights by trunc_normal(1/sqrt(fan_in))
        std = 1.0 / math.sqrt(self.dim)
        torch.nn.init.trunc_normal_(self.in_proj.weight, std=std, a=-3 * std, b=3 * std)
        # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
        std = std / math.sqrt(2 * (self.layer_id + 1))
        torch.nn.init.trunc_normal_(self.out_proj.weight, std=std, a=-3 * std, b=3 * std)

    def repeat_kv(self, hidden_states, n_rep):
        if n_rep==1:
            return hidden_states
        hidden_states2 = hidden_states.transpose(1, 2)
        batch, num_key_value_heads, slen, head_dim = hidden_states2.shape
        hidden_states2 = hidden_states2[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states2.reshape(batch, num_key_value_heads * n_rep, slen, head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, is_causal=True, past_key_value=None, use_cache=False):
        batchsize, q_len, _ = x.shape
        queries, keys, vals = self.in_proj(x).split([self.n_heads * self.head_dim, self.n_heads_kv * self.head_dim, self.n_heads_kv * self.head_dim], dim=-1)

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        queries = queries.view(batchsize, q_len, self.n_heads, self.head_dim)
        keys = keys.view(batchsize, q_len, self.n_heads_kv, self.head_dim)
        vals = vals.view(batchsize, q_len, self.n_heads_kv, self.head_dim)

        past_length = 0 if past_key_value is None else past_key_value[0].shape[1]
        queries, keys, vals = self.pos_embed(queries, keys, vals, offset=past_length)

        keys = self.repeat_kv(keys, n_rep=self.n_heads // self.n_heads_kv)
        vals = self.repeat_kv(vals, n_rep=self.n_heads // self.n_heads_kv)

        if past_key_value is not None and use_cache:
            keys = torch.cat([past_key_value[0], keys], dim=1)
            vals = torch.cat([past_key_value[1], vals], dim=1)

        if use_cache:
            past_key_value = [keys, vals]

        logger = AttentionLoggerSingleton()
        logger.log_attention(self.layer_id, queries, keys, vals)

        output = self.attn_fn(
            queries,
            keys,
            vals,
            is_causal=is_causal,
        )

        output = output.view(batchsize, q_len, -1)

        return self.out_proj(output), past_key_value

