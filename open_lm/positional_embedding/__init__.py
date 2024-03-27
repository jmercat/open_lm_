from open_lm.params import Params
from open_lm.positional_embedding.head_rotary import HeadRotaryWithCast
from open_lm.positional_embedding.llama_rotary import LLaMARotaryWithCast
from open_lm.positional_embedding.rotary import RotaryWithCast
from open_lm.positional_embedding.relative_bias import RelativeBiasEncodingWithCast
from open_lm.positional_embedding.identity import IdentityWithCast


def get_pos_embed(args: Params):
    head_dim = args.qk_head_dim
    if args.positional_embedding_type == "rotary":
        return RotaryWithCast(head_dim, args.seq_len, base_frequency=args.rotary_base_frequency)
    elif args.positional_embedding_type == "llama_rotary":
        return LLaMARotaryWithCast(head_dim, args.n_heads, args.seq_len, base_frequency=args.rotary_base_frequency)
    elif args.positional_embedding_type == "head_rotary":
        return HeadRotaryWithCast(head_dim, args.seq_len, base_frequency=args.rotary_base_frequency)
    elif args.positional_embedding_type == "relative_bias":
        return RelativeBiasEncodingWithCast(head_dim, args.seq_len, base_frequency=args.rotary_base_frequency)
    elif args.positional_embedding_type == "identity":
        return IdentityWithCast()
    else:
        raise RuntimeError(f"Unknown positional embedding type {args.positional_embedding_type}")
