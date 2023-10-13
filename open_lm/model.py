import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import xformers.ops as xops
from einops import repeat
from flash_attn import flash_attn_func
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from torch.utils.checkpoint import checkpoint

from open_lm.norms import get_norm_class
from open_lm.positional_embedding.head_rotary import HeadRotaryWithCast
from open_lm.positional_embedding.rotary import RotaryWithCast
from open_lm.positional_embedding.rotary_track import RotaryTrackWithCast
from open_lm.positional_embedding.xpos import XPosWithCast
from open_lm.positional_embedding.xpos_track import XPosTrackWithCast
from open_lm.utils.transformers.custom_mha import custom_attn_func

# from openclip
_MODEL_CONFIG_PATHS = [Path(__file__).parent / f"model_configs/"]
_MODEL_CONFIGS = {}  # directory (model_name: config) of model architecture configs


def _natural_key(string_):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", string_.lower())]


def _rescan_model_configs():
    global _MODEL_CONFIGS

    config_ext = (".json",)
    config_files = []
    for config_path in _MODEL_CONFIG_PATHS:
        if config_path.is_file() and config_path.suffix in config_ext:
            config_files.append(config_path)
        elif config_path.is_dir():
            for ext in config_ext:
                config_files.extend(config_path.glob(f"*{ext}"))

    for cf in config_files:
        with open(cf, "r") as f:
            model_cfg = json.load(f)
            _MODEL_CONFIGS[cf.stem] = model_cfg

    _MODEL_CONFIGS = {
        k: v
        for k, v in sorted(_MODEL_CONFIGS.items(), key=lambda x: _natural_key(x[0]))
    }


_rescan_model_configs()  # initial populate of model config registry


# args and default params follow llama (except with LayerNorm instead of RmsNorm)
@dataclass
class Params:
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    vocab_size: int = -1
    norm_eps: float = 1e-5
    seq_len: int = 2048
    post_embed_norm: bool = False
    weight_tying: bool = False
    norm_type: nn.Module = nn.LayerNorm
    apply_qk_norm: bool = False
    ffn_type: str = "swiglu"
    attention_dropout: float = 0.1
    positional_embedding_type: str = "rotary"
    attention_type: str = "xformers"


def xformers_attn(queries, keys, values, causal, dropout_p=0.0):
    # xformers assumes q, k, v are [batch, seq_len, heads, embed_dim]
    mask = None
    if causal:
        mask = xops.LowerTriangularMask()
    return xops.memory_efficient_attention(queries, keys, values, attn_bias=mask, p=dropout_p)


class CustomAttn(nn.Module):
    def __init__(self, layer_id, args: Params):
        super().__init__()
        self.n_heads = args.n_heads
        self.head_dim = args.dim // args.n_heads
        self.in_proj = nn.Linear(args.dim, 3 * args.n_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        self.dropout = args.attention_dropout
        self.track_pos = args.positional_embedding_type.endswith("_track")

        if args.positional_embedding_type == "rotary":
            self.pos_embed = RotaryWithCast(self.head_dim, args.n_heads, args.seq_len)
        elif args.positional_embedding_type == "old_rotary":
            self.pos_embed = HeadRotaryWithCast(self.head_dim, args.seq_len) 
        elif args.positional_embedding_type == "xpos":
            self.pos_embed = XPosWithCast(self.head_dim, args.n_heads, scale_base=args.seq_len)
        elif args.positional_embedding_type == "rotary_track":
            self.pos_embed = RotaryTrackWithCast(self.head_dim, args.seq_len)
            assert args.attention_type == "flash" or args.attention_type == "xformers", "Rotary track position embedding only works with flash or xformers attention"
        elif args.positional_embedding_type == "xpos_track":
            self.pos_embed = XPosTrackWithCast(self.head_dim, args.n_heads, scale_base=args.seq_len)
            assert args.attention_type == "flash" or args.attention_type == "xformers", "Xpos track position embedding only works with flash or xformers attention"
        else:
            raise RuntimeError(f"Unknown positional embedding type {args.positional_embedding_type}")

        if args.attention_type == "flash":
            # import flash_attn here to avoid having to install it if not using it
            from flash_attn import flash_attn_func
            self.attn_fn = flash_attn_func
        elif args.attention_type == "xformers":
            self.attn_fn = xformers_attn
        elif args.attention_type == "relu":
            # When adding custom activation functions, 
            # make sure that the causal masking that sets some values to -inf
            # is handled correctly by the activation function
            # (e.g. relu, sigmoid, softmax all handle this correctly (0 at -inf) but tanh does not)
            self.attn_fn = partial(custom_attn_func, activation=nn.ReLU())
        elif args.attention_type == "sigmoid":
            self.attn_fn = partial(custom_attn_func, activation=nn.Sigmoid())
        elif args.attention_type == "softmax":
            self.attn_fn = partial(custom_attn_func, activation=nn.Softmax()) 
        else:
            print(f"Unknown attention type {args.attention_type}; defaulting to xformers")
            self.attn_fn = xformers_attn
    
        self.apply_qk_norm = args.apply_qk_norm

        # initialize weights by trunc_normal(1/sqrt(fan_in))
        std = 1.0 / math.sqrt(args.dim)
        torch.nn.init.trunc_normal_(self.in_proj.weight, std=std, a=-3 * std, b=3 * std)
        # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
        std = std / math.sqrt(2 * (layer_id + 1))
        torch.nn.init.trunc_normal_(
            self.out_proj.weight, std=std, a=-3 * std, b=3 * std
        )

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

    def forward(self, x: torch.Tensor, positions: torch.Tensor=None, is_causal=True):
        assert positions is not None or not self.track_pos, "Positional embedding with position tracking requires position tensor"
        batchsize, seqlen, _ = x.shape
        queries, keys, vals = self.in_proj(x).chunk(3, dim=-1)

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        queries = queries.view(batchsize, seqlen, self.n_heads, self.head_dim)
        keys = keys.view(batchsize, seqlen, self.n_heads, self.head_dim)
        vals = vals.view(batchsize, seqlen, self.n_heads, self.head_dim)
        if self.track_pos:
            positions = repeat(positions, "b s -> b s h ()", h=self.n_heads).type_as(vals).detach()[:, :vals.shape[1]]
            vals = torch.cat([vals, positions], dim=-1)
            queries = torch.cat([queries, torch.zeros(batchsize, seqlen, self.n_heads, 1, device=queries.device)], dim=-1)
            keys = torch.cat([keys, torch.zeros(batchsize, seqlen, self.n_heads, 1, device=keys.device)], dim=-1)
            queries, keys, vals = self.pos_embed(queries, keys, vals, positions=positions)
            try:
                output = self.attn_fn(queries, keys, vals, causal=is_causal, dropout_p=self.dropout)
            except:
                output = self.attn_fn(queries.type(torch.bfloat16), keys.type(torch.bfloat16), vals.type(torch.bfloat16), causal=is_causal, dropout_p=self.dropout).type_as(vals)
            # There could be a finer tracking of position, but this is the simplest
            # One could also try to weight the position in the same way that out_proj weights the heads.
            positions = output[..., -1].mean(-1)
            output = output[..., :-1].contiguous()
        else:
            queries, keys, vals = self.pos_embed(queries, keys, vals)
            try:
                output = self.attn_fn(queries, keys, vals, causal=is_causal, dropout_p=self.dropout)
            except:
                output = self.attn_fn(queries.type(torch.bfloat16), keys.type(torch.bfloat16), vals.type(torch.bfloat16), causal=is_causal, dropout_p=self.dropout).type_as(vals)     

        output = output.view(batchsize, seqlen, -1)

        if self.track_pos:
            return self.out_proj(output), positions
        else:
            return self.out_proj(output)


class Block(nn.Module):
    def __init__(self, layer_id, args: Params):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.track_pos = args.positional_embedding_type.endswith("_track")
        self.attention = CustomAttn(layer_id, args)

        if args.ffn_type == "swiglu":
            # this follows llama / lit llama -- go to multiple of 256
            hidden_dim = 256 * ((int(2 * 4 * args.dim / 3) + 256 - 1) // 256)
            self.feed_forward = xops.SwiGLU(args.dim, hidden_dim, args.dim, bias=False)
        elif args.ffn_type == "gelu":
            # Follows mosaic mpt7b, but without a bias.
            hidden_dim = args.dim * 4
            self._ff_w1 = nn.Linear(args.dim, hidden_dim, bias=False)
            self._ff_w2 = nn.Linear(hidden_dim, args.dim, bias=False)
            self.feed_forward = nn.Sequential(
                self._ff_w1, nn.GELU(approximate="none"), self._ff_w2
            )
        self.layer_id = layer_id
        self.attention_norm = args.norm_type(
            args.dim,
            eps=args.norm_eps,
        )
        self.ffn_norm = args.norm_type(
            args.dim,
            eps=args.norm_eps,
        )
        self.attention.seq_len = args.seq_len

        if args.ffn_type == "swiglu":
            # initialize weights trunc_normal(1/sqrt(fan_in))
            std = 1.0 / math.sqrt(args.dim)
            torch.nn.init.trunc_normal_(
                self.feed_forward.w12.weight, std=std, a=-3 * std, b=3 * std
            )
            # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
            std = 1.0 / math.sqrt(hidden_dim)
            std = std / math.sqrt(2 * (layer_id + 1))
            torch.nn.init.trunc_normal_(
                self.feed_forward.w3.weight, std=std, a=-3 * std, b=3 * std
            )
        elif args.ffn_type == "gelu":
            std = 1.0 / math.sqrt(args.dim)
            torch.nn.init.trunc_normal_(self._ff_w1.weight, std=std, a=-3 * std, b=3 * std)

            std = (1.0 / math.sqrt(hidden_dim))
            std = std / math.sqrt(2 * (layer_id + 1))
            torch.nn.init.trunc_normal_(self._ff_w2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x, position=None):
        assert position is not None or not self.track_pos, "Positional embedding with position tracking requires position tensor"
        if self.track_pos:
            h, pos = self.attention(self.attention_norm(x), position, is_causal=True)
            # There is a residual connection on h so we need to average the position
            pos = (pos + position)/2
        else:
            h = self.attention(self.attention_norm(x), is_causal=True)
        h = x + h
        out = h + self.feed_forward(self.ffn_norm(h))
        if self.track_pos:
            return out, pos
        else:
            return out

class Transformer(nn.Module, PyTorchModelHubMixin):
    def __init__(self, params):
        super().__init__()
        # for convenience we often share param names with llama
        self.params = params
        self.vocab_size = params.vocab_size
        self.n_layers = params.n_layers
        self.seq_len = params.seq_len
        self.post_embed_norm = (
            params.norm_type(
                params.dim,
                eps=params.norm_eps,
            )
            if params.post_embed_norm
            else nn.Identity()
        )
        self.weight_tying = params.weight_tying

        self.tok_embeddings = nn.Embedding(params.vocab_size, params.dim)
        
        self.track_pos = params.positional_embedding_type.endswith("_track")
        if self.track_pos:
            initial_pos = torch.arange(0, params.seq_len).unsqueeze(0).float()/params.seq_len
            self.register_buffer("initial_pos", initial_pos)

        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(Block(layer_id, params))

        # get class for normalization layers
        self.norm = params.norm_type(
            params.dim,
            eps=params.norm_eps,
        )
        self.output = nn.Linear(params.dim, params.vocab_size, bias=False)
        if self.weight_tying:
            self.tok_embeddings.weight = self.output.weight
        self.grad_checkpointing = False

        # initialize weight 1/sqrt(dim)
        # this is 1/fan_in for output, as is default, and Maciej Kilian tried another option
        # for the embed layer (from RWKV paper) but this was better.
        std = 1.0 / math.sqrt(params.dim)
        torch.nn.init.trunc_normal_(self.output.weight, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.trunc_normal_(
            self.tok_embeddings.weight, std=std, a=-3 * std, b=3 * std
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    def forward(self, input):
        x = self.tok_embeddings(input)
        x = self.post_embed_norm(x)

        if self.track_pos:
            pos = self.initial_pos.clone().repeat(x.shape[0], 1)[:, :x.shape[1]]
            for layer in self.layers:
                if self.grad_checkpointing:
                    x, pos = checkpoint(layer, x, pos.detach())
                else:
                    x, pos = layer(x, pos.detach())
        else:
            for layer in self.layers:
                if self.grad_checkpointing:
                    x = checkpoint(layer, x)
                else:
                    x = layer(x)

        x = self.norm(x)
        output = self.output(x)
        # follow llama in casting this to float.
        return output.float(), x

    def get_input_embeddings(self):
        return self.tok_embeddings

    def get_output_embeddings(self):
        return self.output


def create_params(args):
    cfg = deepcopy(_MODEL_CONFIGS[args.model])
    return Params(
        dim=cfg["hidden_dim"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        seq_len=cfg["seq_len"],
        vocab_size=cfg["vocab_size"],
        post_embed_norm=cfg["post_embed_norm"],
        weight_tying=cfg["weight_tying"],
        norm_type=get_norm_class(args.model_norm),
        apply_qk_norm=args.qk_norm,
        ffn_type=args.ffn_type,
        attention_dropout=args.attention_dropout,
        positional_embedding_type=cfg["positional_embedding_type"],
        attention_type=cfg["attention_type"]
    )


def create_model(args):
    return Transformer(create_params(args))
