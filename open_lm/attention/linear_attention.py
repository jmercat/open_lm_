import math
from typing import Tuple

import torch
import torch.nn as nn

from open_lm.params import Params
from open_lm.positional_embedding import get_pos_embed
import torch.nn.functional as F
from open_lm.attention.triton_linear_kernel import triton_linear_attn_func
from open_lm.attention.linear_kernel import linear_attn_func, loop_linear_attn_func


def get_attn_func(args: Params, projection_factor=1.0):
    if getattr(args, "attention_type", "xformers") == "linear":
        return linear_attn_func, do_forward_chunk_linear
    elif getattr(args, "attention_type", "xformers") == "loop_linear":
        return loop_linear_attn_func, do_forward_chunk_loop
    elif getattr(args, "attention_type", "xformers") == "fast_linear":
        assert projection_factor == 1, "fast_linear attention only supports projection_factor=1"
        return triton_linear_attn_func, do_forward_chunk_triton
    else:
        raise ValueError(f"Unknown attention function {getattr(args, 'attention_type', 'xformers')}")


class LinearAttn(nn.Module):
    def __init__(self, layer_id, args: Params, projection_factor=1.0):
        super().__init__()
        self.params = args
        self.n_heads = args.n_heads
        self.head_dim = args.dim // args.n_heads
        self.projection_factor = projection_factor
        self.in_proj = nn.Linear(args.dim, 3 * args.n_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        args2 = Params(
            dim=args.dim * projection_factor,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            positional_embedding_type=args.positional_embedding_type,
        )
        self.pos_embed = get_pos_embed(args2)
        self.linear_attn_fn, self.do_forward_chunk = get_attn_func(args, projection_factor)
        self.apply_qk_norm = args.apply_qk_norm

        # self._totrain_head_norm = args.norm_type(
            # self.head_dim,
            # eps=args.norm_eps,
        # )
        self._totrain_gn = nn.GroupNorm(num_groups=args.n_heads, num_channels=args.n_heads * self.head_dim, affine=False)


        self._totrain_embed = nn.Linear(
            args.n_heads * self.head_dim,
            args.n_heads * int(projection_factor * self.head_dim),
        )
        # self._totrain_q_embed = nn.Linear(
        #     args.n_heads * self.head_dim,
        #     args.n_heads * int(projection_factor * self.head_dim),
        # )
        self.mask = None

        # initialize weights by trunc_normal(1/sqrt(fan_in))
        std = 1.0 / math.sqrt(args.dim)
        torch.nn.init.trunc_normal_(self.in_proj.weight, std=std, a=-3 * std, b=3 * std)
        # initialize weights of the residual to a small value (0.1 * std)
        # torch.nn.init.trunc_normal_(self._totrain_q_embed.weight, std=0.1 * std, a=-0.3 * std, b=0.3 * std)
        # torch.nn.init.trunc_normal_(self._totrain_k_embed.weight, std=0.1 * std, a=-0.3 * std, b=0.3 * std)

        # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
        std = std / math.sqrt(2 * (layer_id + 1))
        torch.nn.init.trunc_normal_(self.out_proj.weight, std=std, a=-3 * std, b=3 * std)

        # initialize norm layers for queries and keys if needed
        self._totrain_q_norm = (
            args.norm_type(
                self.n_heads * int(projection_factor * self.head_dim),
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self._totrain_k_norm = (
            args.norm_type(
                self.n_heads * int(projection_factor * self.head_dim),
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self.qk_scale = 1.0 / math.sqrt(self.head_dim)

    def _set_mask(self, seqlen: int, device):
        if self.mask is None or self.mask.shape[-1] < seqlen:
            self.mask = torch.tril(torch.ones(1, 1, seqlen, seqlen, requires_grad=False), diagonal=0).to(device)

    def _get_qkv(self, x: torch.Tensor, offset: int = 0):
        batchsize, seqlen, _ = x.shape
        queries, keys, vals = self.in_proj(x).chunk(3, dim=-1)

        vals = vals.view(batchsize, seqlen, self.n_heads, self.head_dim)

        queries = F.relu(self._totrain_embed(queries.view(batchsize, seqlen, self.n_heads* int(self.head_dim * self.projection_factor))))
        keys = F.relu(self._totrain_embed(keys.view(batchsize, seqlen, self.n_heads* int(self.head_dim * self.projection_factor))))
 

        # queries = (
        #     1 + self._totrain_q_embed(queries.view(batchsize, seqlen, self.n_heads * self.head_dim))
        # ) * queries.view(batchsize, seqlen, self.n_heads * self.head_dim)
        # keys = (1 + self._totrain_k_embed(keys.view(batchsize, seqlen, self.n_heads * self.head_dim))) * keys.view(
        #     batchsize, seqlen, self.n_heads * self.head_dim
        # )
        # queries = self._totrain_q_norm(queries).view(
        #     batchsize, seqlen,attn_embed self.n_heads * int(self.head_dim * self.projection_factor)
        # )
        # keys = self._totrain_k_norm(keys).view(
        #     batchsize, seqlen, self.n_heads * int(self.head_dim * self.projection_factor)
        # )

        queries, keys, vals = self.pos_embed(
            queries.view(batchsize, seqlen, self.n_heads, int(self.head_dim * self.projection_factor)),
            keys.view(batchsize, seqlen, self.n_heads, int(self.head_dim * self.projection_factor)),
            vals.view(batchsize, seqlen, self.n_heads, self.head_dim),
            offset=offset,
        )
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2) * self.qk_scale
        vals = vals.transpose(1, 2)
        return queries, keys, vals

    def _output(self, output: torch.Tensor):
        output = output.permute(0, 2, 1, 3)
        batchsize, seqlen = output.shape[:2]
        normed = self._totrain_gn(
            output.reshape(batchsize * seqlen, self.head_dim * self.n_heads)
        )
        # normed = self._totrain_head_norm(output)
        normed = normed.view(batchsize, seqlen, self.head_dim * self.n_heads)

        # out proj
        # print(normed.dtype, self.out_proj.weight.dtype)
        output = self.out_proj(normed)

        return output

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        past_key_value=None,
        use_cache=False,
    ):
        """
        x: [B, T, D]
        causal: bool must be True
        past_key_value: None or tuple of (state, offset), this is a 
        """
        if past_key_value is None and not use_cache:
            output = self.forward_parallel(x, causal)
            kv_past = None
        elif past_key_value is None and use_cache:
            output, kv_past = self.forward_chunk(x, causal, None, 0)
            past_key_value = (kv_past, x.shape[1])
        elif past_key_value is not None and use_cache and x.shape[1] == 1:
            output, kv_past = self.forward_recurrent(x, causal, past_key_value[0], past_key_value[1])
            past_key_value = (kv_past, past_key_value[1] + 1)
        elif past_key_value is not None and not use_cache:
            output, kv_past = self.forward_chunk(x, causal, past_key_value[0], past_key_value[1])
            past_key_value = (kv_past, past_key_value[1] + x.shape[1])
        else:
            raise ValueError("Invalid combination of past_key_value and use_cache")
        return output, past_key_value

    def forward_parallel(self, x: torch.Tensor, causal):
        # seqlen = x.shape[1]
        # self._set_mask(seqlen, x.device)
        queries, keys, vals = self._get_qkv(x)

        output = self.linear_attn_fn(queries, keys, vals, causal, 1.0)
        # lin_attention = (queries @ keys.transpose(-2, -1))
        # lin_attention = lin_attention.masked_fill(self.mask[:, :, :seqlen, :seqlen] == 0, float(0.0))
        # output = lin_attention @ vals # (B, nh, T, T) x (B, nh, T, h[s) -> (B, nh, T, hs)
        return self._output(output)

    def forward_recurrent(
        self,
        x: torch.Tensor,
        causal: bool,
        s: torch.Tensor,
        offset: int,
    ):
        """
        x: [B, 1, D]
        s: [B, head, h_dim, h_dim]
        offset: int sequence offset
        """
        if s is None:
            s = torch.zeros(
                x.shape[0],
                self.n_heads,
                self.head_dim,
                self.head_dim,
                device=x.device,
                dtype=x.dtype,
            )
        one = x.shape[1]
        assert one == 1
        queries, keys, vals = self._get_qkv(x, offset)

        output, s_n = do_forward_recurrent(queries, keys, vals, s)

        return self._output(output), s_n

    def forward_chunk(
        self,
        x: torch.Tensor,
        causal: bool,
        s: torch.Tensor,
        offset: int,
    ):
        """
        x: [B, chunk, D]
        s: [B, head, h_dim, h_dim]
        offset: int sequence offset
        """
        if s is None:
            s = torch.zeros(
                x.shape[0],
                self.n_heads,
                self.head_dim,
                self.head_dim,
                device=x.device,
                dtype=x.dtype,
            )
        # chunk = x.shape[1]
        # self._set_mask(chunk, x.device)
        queries, keys, vals = self._get_qkv(x, offset)

        output, s_n = self.do_forward_chunk(queries, keys, vals, s, causal, 1.0)

        return self._output(output), s_n

@torch.jit.script
def do_forward_recurrent(queries, keys, vals, s)-> Tuple[torch.Tensor, torch.Tensor]:
    s_n = s + keys.transpose(-1, -2) @ vals
    output = queries @ s_n
    return output, s_n

@torch.jit.script
def do_forward_chunk_linear(queries, keys, vals, s, causal: bool, qk_scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    s_n = s + keys.transpose(-1, -2) @ vals
    output = linear_attn_func(queries, keys, vals, causal, qk_scale)
    output = output + (queries @ s)
    return output, s_n

@torch.jit.script
def do_forward_chunk_loop(queries, keys, vals, s, causal: bool, qk_scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    s_n = s + keys.transpose(-1, -2) @ vals
    output = linear_attn_func(queries, keys, vals, causal, qk_scale)
    output = output + (queries @ s)
    return output, s_n

@torch.jit.script
def do_forward_chunk_triton(queries, keys, vals, s, causal: bool, qk_scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    s_n = s + keys.transpose(-1, -2) @ vals
    output = triton_linear_attn_func(queries, keys, vals, causal, qk_scale)
    output = output + (queries @ s)
    return output, s_n

