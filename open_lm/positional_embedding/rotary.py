# NOTE: 08/31/23, this class is copied from xformers as there is currently a bug related to which channel dim the rotary embedding is applied to.
# when the upstream issue is fixed, this file should be deleted. To track progress, see this issue: https://github.com/facebookresearch/xformers/issues/841

# taken from: https://github.com/facebookresearch/xformers/blob/748c159096d4f9fcfe3eaf22801e5aed4777210b/xformers/components/positional_embedding/rotary.py
from typing import Tuple

import torch

from open_lm.positional_embedding.utils import apply_rotary_pos_emb, precompute_freqs_cis, apply_rotary_emb


# class RotaryEmbedding(torch.nn.Module):
#     """
#     The rotary position embeddings from RoFormer_ (Su et. al).
#     A crucial insight from the method is that the query and keys are
#     transformed by rotation matrices which depend on the relative positions.

#     Other implementations are available in the Rotary Transformer repo_ and in
#     GPT-NeoX_, GPT-NeoX was an inspiration

#     .. _RoFormer: https://arxiv.org/abs/2104.09864
#     .. _repo: https://github.com/ZhuiyiTechnology/roformer
#     .. _GPT-NeoX: https://github.com/EleutherAI/gpt-neox


#     .. warning: Please note that this embedding is not registered on purpose, as it is transformative
#         (it does not create the embedding dimension) and will likely be picked up (imported) on a ad-hoc basis
#     """

#     def __init__(self, dim_model: int, *_, **__):
#         super().__init__()
#         # Generate and save the inverse frequency buffer (non trainable)
#         inv_freq = 1.0 / (10_000 ** (torch.arange(0, dim_model, 2)[: (dim_model // 2)].float() / dim_model))
#         self.register_buffer("inv_freq", inv_freq)

#         self._seq_len_cached = None
#         self._cos_cached = None
#         self._sin_cached = None

#     def _update_cos_sin_tables(self, x, seq_dimension=1):
#         seq_len = x.shape[seq_dimension]

#         # Reset the tables if the sequence length has changed,
#         # or if we're on a new device (possibly due to tracing for instance)
#         if (
#             seq_len != self._seq_len_cached
#             or self._cos_cached.device != x.device
#             or self._cos_cached.dtype != x.dtype
#         ):
#             self._seq_len_cached = seq_len
#             t = torch.arange(
#                 x.shape[seq_dimension], device=x.device, dtype=torch.float32
#             )
#             freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(x.dtype))
#             emb = torch.cat((freqs, freqs), dim=-1).to(x.device)

#             self._cos_cached = emb.cos()[None, :, None, :].to(x.dtype)
#             self._sin_cached = emb.sin()[None, :, None, :].to(x.dtype)

#         return self._cos_cached, self._sin_cached

#     def forward(
#         self, q: torch.Tensor, k: torch.Tensor
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         self._cos_cached, self._sin_cached = self._update_cos_sin_tables(
#             k
#         )

#         return (
#             apply_rotary_pos_emb(q, self._cos_cached, self._sin_cached, torch.ones_like(self._cos_cached)),
#             apply_rotary_pos_emb(k, self._cos_cached, self._sin_cached, torch.ones_like(self._sin_cached)),
#         )
    

# class RotaryWithCast(RotaryEmbedding):
#     def forward(self, q, k, v):
#         q, k = super().forward(q, k)
#         return q.to(v.dtype), k.to(v.dtype), v

class RotaryEmbedding(torch.nn.Module):
    """
    The rotary position embeddings from RoFormer_ (Su et. al).
    A crucial insight from the method is that the query and keys are
    transformed by rotation matrices which depend on the relative positions.

    Other implementations are available in the Rotary Transformer repo_ and in
    GPT-NeoX_, GPT-NeoX was an inspiration

    .. _RoFormer: https://arxiv.org/abs/2104.09864
    .. _repo: https://github.com/ZhuiyiTechnology/roformer
    .. _GPT-NeoX: https://github.com/EleutherAI/gpt-neox


    .. warning: Please note that this embedding is not registered on purpose, as it is transformative
        (it does not create the embedding dimension) and will likely be picked up (imported) on a ad-hoc basis
    """

    def __init__(self, head_dim: int, num_heads: int, seq_len: int, *_, **__):
        super().__init__()
        # Generate and save the inverse frequency buffer (non trainable)
        self.freqs_cis = precompute_freqs_cis(
            # Note that self.params.max_seq_len is multiplied by 2 because the token limit for the Llama 2 generation of models is 4096. 
            # Adding this multiplier instead of using 4096 directly allows for dynamism of token lengths while training or fine-tuning.
            head_dim, seq_len * 2
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        seq_len = q.shape[1]
        self.freqs_cis = self.freqs_cis.to(q.device)
        freqs_cis = self.freqs_cis[start_pos: start_pos+seq_len]

        return apply_rotary_emb(q, k, freqs_cis)
           

class RotaryWithCast(RotaryEmbedding):
    def forward(self, q, k, v):
        q, k = super().forward(q, k)
        return q.to(v.dtype), k.to(v.dtype), v