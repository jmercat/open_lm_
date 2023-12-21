import math

import torch
import xformers.ops as xops
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from torch.utils.checkpoint import checkpoint

from open_lm.params import Params, create_params
from open_lm.attention.custom_attention import CustomAttn
from open_lm.attention.linear_attention import LinearAttn

from mamba_ssm import MambaLMHeadModel
class Block(nn.Module):
    def __init__(self, layer_id, args: Params, divisor=1, multiplier=1):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention_type = args.attention_type

        if args.attention_type in ["xformers", "flash"]:
            self.attention = CustomAttn(layer_id, args, divisor=divisor, multiplier=multiplier)
        elif args.attention_type in ["fast_linear", "loop_linear", "linear"]:
            self.attention = LinearAttn(layer_id, args)

        if args.ffn_type == "swiglu":
            # this follows llama / lit llama -- go to multiple of 256
            hidden_dim = 256 * ((int(2 * 4 * args.dim / 3) + 256 - 1) // 256)
            self.feed_forward = xops.SwiGLU(args.dim, hidden_dim, args.dim, bias=False)
        elif args.ffn_type == "gelu":
            # Follows mosaic mpt7b, but without a bias.
            hidden_dim = args.dim * 4
            self._ff_w1 = nn.Linear(args.dim, hidden_dim, bias=False)
            self._ff_w2 = nn.Linear(hidden_dim, args.dim, bias=False)
            self.feed_forward = nn.Sequential(self._ff_w1, nn.GELU(approximate="none"), self._ff_w2)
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
            torch.nn.init.trunc_normal_(self.feed_forward.w12.weight, std=std, a=-3 * std, b=3 * std)
            # scale init by depth as in https://arxiv.org/abs/1908.11365 -- worked slightly better.
            std = 1.0 / math.sqrt(hidden_dim)
            std = std / math.sqrt(2 * (layer_id + 1))
            torch.nn.init.trunc_normal_(self.feed_forward.w3.weight, std=std, a=-3 * std, b=3 * std)
        elif args.ffn_type == "gelu":
            std = 1.0 / math.sqrt(args.dim)
            torch.nn.init.trunc_normal_(self._ff_w1.weight, std=std, a=-3 * std, b=3 * std)

            std = 1.0 / math.sqrt(hidden_dim)
            std = std / math.sqrt(2 * (layer_id + 1))
            torch.nn.init.trunc_normal_(self._ff_w2.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x, past_key_value=None, use_cache=False):
        h, past_key_value = self.attention(
            self.attention_norm(x),
            causal=True,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        if x.shape == h.shape:
            h = x + h
        elif x.shape[1] == h.shape[1]//2:
            h = x + h[:, ::2]
        elif x.shape[1] == h.shape[1]*2:
            h = x + h.repeat_interleave(2, dim=1)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out, past_key_value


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

        self.layers = torch.nn.ModuleList()

        # for layer_id in range(params.n_layers // 2):
        #     if layer_id % 2 == 1:
        #         print(f"divisor {layer_id}")
        #         self.layers.append(Block(layer_id, params, divisor=2))
        #     else:
        #         self.layers.append(Block(layer_id, params))
        # for layer_id in range(params.n_layers // 2, params.n_layers):
        #     if layer_id % 2 == 1:
        #         print(f"multiplier {layer_id}")
        #         self.layers.append(Block(layer_id, params, multiplier=2))
        #     else:
        #         self.layers.append(Block(layer_id, params))
                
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
        torch.nn.init.trunc_normal_(self.tok_embeddings.weight, std=std, a=-3 * std, b=3 * std)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    def forward(self, input, past_key_values=None, use_cache=False):
        x = self.tok_embeddings(input)
        x = self.post_embed_norm(x)

        if past_key_values is None:
            past_key_values = [None] * self.n_layers
        for i, layer in enumerate(self.layers):
            if self.grad_checkpointing:
                x, past_key_values[i] = checkpoint(layer, x, past_key_values[i], use_cache)
            else:
                x, past_key_values[i] = layer(x, past_key_values[i], use_cache=use_cache)
        if past_key_values[0] is None:
            past_key_values = None
        x = self.norm(x)
        output = self.output(x)
        # follow llama in casting this to float.
        return output.float(), x, past_key_values

    def get_input_embeddings(self):
        return self.tok_embeddings

    def get_output_embeddings(self):
        return self.output


def create_model(args, update_args=False):
    if 'mamba' in args.model:
        params = create_params(args)
        seq_len = params.pop('seq_len')

        model = MambaLMHeadModel(**params)

        model.vocab_size = params['vocab_size']
        model.seq_len = seq_len
        model.type = "mamba"
        if update_args:
            args.dim = params["d_model"]
            args.n_layers = params["n_layer"]
            args.seq_len = seq_len
        return model
    else:
        return Transformer(create_params(args, update_args=update_args))
