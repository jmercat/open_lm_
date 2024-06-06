import math
from typing import Tuple

import torch
import torch.nn as nn

from open_lm.params import Params
from open_lm.positional_embedding import get_pos_embed
import torch.nn.functional as F
from open_lm.attention.utils import get_linear_attn_func
from open_lm.attention.utils import BiasLayer
from open_lm.norms import get_norm_class

def get_kernel_activation(name):
    if name == "relu":
        return F.relu
    elif name == "gelu":
        return F.gelu
    elif name == "none":
        return lambda x: x
    elif name == "one_plus_elu":
        return lambda x: 1.0 + F.elu(x)
    else:
        raise ValueError(f"Invalid kernel activation function: {name}")


class LinearAttn(nn.Module):
    def __init__(self, layer_id, args: Params, projection_factor=1.0):
        super().__init__()
        self.params = args
        self.n_heads = args.n_heads
        self.n_heads_kv = args.n_heads_kv
        self.qk_head_dim = args.qk_head_dim
        self.linear_embed = not args.no_linear_embed
        self.qk_in_head_dim = args.qk_head_dim
        self.v_head_dim = args.v_head_dim
        self.kernel_activation = get_kernel_activation(args.kernel_activation)

        if self.linear_embed:
            self.qk_in_head_dim = args.dim // args.n_heads
            self.in_proj = nn.Linear(args.dim, (args.n_heads * self.qk_in_head_dim + self.n_heads_kv * self.qk_in_head_dim + self.n_heads_kv * self.v_head_dim), bias=False)
        else:
            self._totrain_in_proj = nn.Linear(args.dim, (args.n_heads * self.qk_in_head_dim + self.n_heads_kv * self.qk_in_head_dim + self.n_heads_kv * self.v_head_dim), bias=False)

        self.projection_factor = projection_factor
        self.out_proj = nn.Linear(args.n_heads * self.v_head_dim, args.dim, bias=False)
        gate_use_bias = True if args.gate_type in ["v2", "v3", "v4"] else False
        gate_input_dim = self.v_head_dim * self.n_heads + args.dim if args.gate_type == "v4" else args.dim

        if args.gate_type != "none":
            self.out_gate = nn.Linear(gate_input_dim, args.dim, bias=gate_use_bias)
            self.gate_act = nn.Sigmoid()

        self.use_dd = args.attn_params.name in ["linear_dd_attn", "lightning_dd_attn", "linear_gla_attn"]
        self.is_gla = "gla" in args.attn_params.name
        if self.use_dd:
            output_dim = self.n_heads * self.qk_head_dim if self.is_gla else self.n_heads
            self.dynamic_decay = nn.Linear(args.dim, output_dim, bias=True)
            self.dd_activation = lambda x: -F.logsigmoid(x)
            # self.dd_activation = nn.Softplus()
            
        args2 = Params(
            dim=int(self.qk_head_dim * self.n_heads * projection_factor),
            qk_head_dim=int(projection_factor * self.qk_head_dim),
            v_head_dim=args.v_head_dim,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            positional_embedding_type=args.positional_embedding_type,
            rotary_base_frequency=args.rotary_base_frequency,
        )
        self.pos_embed = get_pos_embed(args2)
        # If depth is None set to None to use default value, if <= 0 set to scaled layer_id
        if args.decay_depth is None:
            depth = None
        else:
            depth = args.decay_depth if args.decay_depth >= 0 else max(layer_id // 4, 4)
        self.linear_attn_fn, self.do_forward_chunk, self.do_forward_recurrent = get_linear_attn_func(args, projection_factor, depth=depth, start=args.decay_start, normalize=args.no_linear_groupnorm)
        self.apply_qk_norm = args.apply_qk_norm
        self.qk_norm_type = args.qk_norm_type

        self.use_groupnorm = not args.no_linear_groupnorm
        self.gate_type = args.gate_type
        if self.use_groupnorm:
            self._totrain_gn = nn.GroupNorm(num_groups=args.n_heads, num_channels=args.n_heads * self.v_head_dim, affine=False)

        if self.linear_embed:
            self._totrain_embed = nn.Linear(
                args.n_heads * self.qk_in_head_dim,
                args.n_heads * int(projection_factor * self.qk_head_dim),
            )

        if args.n_heads != args.n_heads_kv:
            self._totrain_embed_kv = nn.Linear(
                args.n_heads_kv * self.qk_in_head_dim,
                args.n_heads_kv * int(projection_factor * self.qk_head_dim),
            )

        self.mask = None

        # initialize weights by trunc_normal(1/sqrt(fan_in))
        std = 1.0 / math.sqrt(args.dim)
        if self.linear_embed:
            torch.nn.init.trunc_normal_(self.in_proj.weight, std=std, a=-3 * std, b=3 * std)
        else:
            torch.nn.init.trunc_normal_(self._totrain_in_proj.weight, std=std, a=-3 * std, b=3 * std)
        # initialize weights of the residual to a small value (0.1 * std)
        # torch.nn.init.trunc_normal_(self._totrain_q_embed.weight, std=0.1 * std, a=-0.3 * std, b=0.3 * std)
        # torch.nn.init.trunc_normal_(self._totrain_k_embed.weight, std=0.1 * std, a=-0.3 * std, b=0.3 * std)

        # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
        std = std / math.sqrt(2 * (layer_id + 1))
        torch.nn.init.trunc_normal_(self.out_proj.weight, std=std, a=-3 * std, b=3 * std)
        
        if self.qk_norm_type == "after":
            norm_dim = self.n_heads * self.qk_head_dim
        else:
            norm_dim = self.n_heads * self.qk_in_head_dim
        

        # initialize norm layers for queries and keys if needed
        NormClass = get_norm_class(args.norm_name)
        self._totrain_q_norm = (
            NormClass(
                norm_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self._totrain_k_norm = (
            NormClass(
                norm_dim,
                eps=args.norm_eps,
            )
            if self.apply_qk_norm
            else nn.Identity()
        )
        self.qk_scale = 1.0 / math.sqrt(self.qk_head_dim)

    def repeat_kv(self, hidden_states, n_rep):
        if n_rep==1:
            return hidden_states
        hidden_states2 = hidden_states.transpose(1, 2)
        batch, num_key_value_heads, slen, head_dim = hidden_states2.shape
        hidden_states2 = hidden_states2[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states2.reshape(batch, num_key_value_heads * n_rep, slen, head_dim).transpose(1, 2)

    def _set_mask(self, seqlen: int, device):
        if self.mask is None or self.mask.shape[-1] < seqlen:
            self.mask = torch.tril(torch.ones(1, 1, seqlen, seqlen, requires_grad=False), diagonal=0).to(device)

    def _get_qkv(self, x: torch.Tensor, offset: int = 0):
        batchsize, seqlen, _ = x.shape
        if self.linear_embed:
            queries, keys, vals = self.in_proj(x).split([self.n_heads * self.qk_in_head_dim, self.n_heads_kv * self.qk_in_head_dim, self.n_heads_kv * self.v_head_dim], dim=-1)
        else:
            queries, keys, vals = self._totrain_in_proj(x).split([self.n_heads * self.qk_in_head_dim, self.n_heads_kv * self.qk_in_head_dim, self.n_heads_kv * self.v_head_dim], dim=-1)
        vals = vals.view(batchsize, seqlen, self.n_heads_kv, self.v_head_dim)
        if self.qk_norm_type == "before":
            queries = self._totrain_q_norm(queries)
            keys = self._totrain_k_norm(keys)

        if self.linear_embed:
            queries = self.kernel_activation(self._totrain_embed(queries.view(batchsize, seqlen, self.n_heads * self.qk_in_head_dim))).view(batchsize, seqlen, self.n_heads, int(self.qk_head_dim * self.projection_factor))
            if self.n_heads != self.n_heads_kv:
                keys = self.kernel_activation(self._totrain_embed_kv(keys.view(batchsize, seqlen, self.n_heads_kv * self.qk_in_head_dim))).view(batchsize, seqlen, self.n_heads_kv, int(self.qk_head_dim * self.projection_factor))
            else:
                keys = self.kernel_activation(self._totrain_embed(keys.view(batchsize, seqlen, self.n_heads_kv * self.qk_in_head_dim))).view(batchsize, seqlen, self.n_heads_kv, int(self.qk_head_dim * self.projection_factor))
        else:
            queries = self.kernel_activation(queries.view(batchsize, seqlen, self.n_heads, self.qk_head_dim))
            keys = self.kernel_activation(keys.view(batchsize, seqlen, self.n_heads_kv, self.qk_head_dim))

        keys = self.repeat_kv(keys, n_rep=self.n_heads // self.n_heads_kv)
        vals = self.repeat_kv(vals, n_rep=self.n_heads // self.n_heads_kv)

        if self.qk_norm_type == "after":
            queries = self._totrain_q_norm(queries.view(batchsize, seqlen, self.n_heads * int(self.qk_head_dim * self.projection_factor))).view(batchsize, seqlen, self.n_heads, int(self.qk_head_dim * self.projection_factor))
            keys = self._totrain_k_norm(keys.reshape(batchsize, seqlen, self.n_heads * int(self.qk_head_dim * self.projection_factor))).view(batchsize, seqlen, self.n_heads, int(self.qk_head_dim * self.projection_factor))

        queries, keys, vals = self.pos_embed(
            queries,
            keys,
            vals,
            offset=offset,
        )

        queries = queries.transpose(1, 2).contiguous()
        keys = keys.transpose(1, 2).contiguous()
        vals = vals.transpose(1, 2).contiguous()
        return queries, keys, vals

    def _output(self, output: torch.Tensor, gate_input: torch.Tensor = None):
        output = output.transpose(1, 2).contiguous()
        batchsize, seqlen = output.shape[:2]
        assert self.gate_type in ["none", "v1", "v2", "v3", "v4"]

        if self.gate_type in ["v4"]:
            output = output.reshape(batchsize, seqlen, self.v_head_dim * self.n_heads)
            gate_input = torch.cat([output, gate_input], dim=-1)

        if self.gate_type in ["v2", "v4"]:
            gate = self.gate_act(self.out_gate(gate_input))
            output = output.reshape(batchsize, seqlen, self.v_head_dim * self.n_heads)
            output = output * gate

        if self.use_groupnorm:
            output = self._totrain_gn(
                output.reshape(batchsize * seqlen, self.v_head_dim * self.n_heads)
            )

        if self.gate_type in ["v1", "v3"]:
            gate = self.gate_act(self.out_gate(gate_input))
            output = output * gate

        output = output.view(batchsize, seqlen, self.v_head_dim * self.n_heads)

        output = self.out_proj(output)

        return output

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        past_key_value=None,
        use_cache=False,
    ):
        """
        x: [B, T, D]
        causal: bool must be True
        past_key_value: None or tuple of (state, offset), this is a hack to repurpose the key_value cache for recurrent inference
        use_cache: bool toggle the usage of the past_key_value input state
        """
        if past_key_value is None and not use_cache:
            output = self.forward_parallel(x, is_causal)
            kv_past = None
        elif past_key_value is None and use_cache:
            output, s = self.forward_chunk(x, is_causal, None, 0)
            past_key_value = (s, x.shape[1])
        elif past_key_value is not None and use_cache and x.shape[1] == 1:
            output, s = self.forward_recurrent(x, is_causal, past_key_value[0], past_key_value[1])
            past_key_value = (s, past_key_value[1] + 1)
        elif past_key_value is not None and use_cache:
            assert x.shape[0] == past_key_value[0].shape[0]
            output, s = self.forward_chunk(x, is_causal, past_key_value[0], past_key_value[1])
            past_key_value = (s, past_key_value[1] + x.shape[1])
        else:
            raise ValueError(f"Invalid combination of past_key_value (Is None: {past_key_value is None}) and use_cache ({use_cache}), for x.shape[1] = {x.shape[1]}")
        return output, past_key_value

    def forward_parallel(self, x: torch.Tensor, causal):
        # seqlen = x.shape[1]
        # self._set_mask(seqlen, x.device)
        queries, keys, vals = self._get_qkv(x)
         
        if self.use_dd:
            dd = self.dd_activation(self.dynamic_decay(x))
            if self.is_gla:
                dd = dd.reshape(x.shape[0], x.shape[1], self.n_heads, self.qk_head_dim)
            dd = dd.transpose(1, 2)
            output = self.linear_attn_fn(queries, keys, vals, causal, self.qk_scale, decay=dd)
        else:
            output = self.linear_attn_fn(queries, keys, vals, causal, self.qk_scale)
        # lin_attention = (queries @ keys.transpose(-2, -1))
        # lin_attention = lin_attention.masked_fill(self.mask[:, :, :seqlen, :seqlen] == 0, float(0.0))
        # output = lin_attention @ vals # (B, nh, T, T) x (B, nh, T, h[s) -> (B, nh, T, hs)
        return self._output(output, x)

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
                self.qk_head_dim,
                self.v_head_dim,
                device=x.device,
                dtype=x.dtype,
            )
        one = x.shape[1]
        assert one == 1
        queries, keys, vals = self._get_qkv(x, offset)

        output, s_n = self.do_forward_recurrent(queries, keys, vals, s, qk_scale=self.qk_scale)
        return self._output(output, x), s_n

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
                self.qk_head_dim,
                self.v_head_dim,
                device=x.device,
                dtype=x.dtype,
            )
        # chunk = x.shape[1]
        # self._set_mask(chunk, x.device)
        queries, keys, vals = self._get_qkv(x, offset)
        # TODO: fix forward chunk
        # output, s_n = self.do_forward_chunk(queries, keys, vals, s, causal=causal, qk_scale=1.0)
        out = []
        for i in range(x.shape[1]):
            output, s = self.do_forward_recurrent(queries[:, :, i:i+1], keys[:, :, i:i+1], vals[:, :, i:i+1], s, qk_scale=self.qk_scale)
            out.append(output)

        output = torch.cat(out, dim=2)
        return self._output(output, x), s
