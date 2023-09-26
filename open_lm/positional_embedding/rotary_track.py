# NOTE: 08/31/23, this class is copied from xformers as there is currently a bug related to which channel dim the rotary embedding is applied to.
# when the upstream issue is fixed, this file should be deleted. To track progress, see this issue: https://github.com/facebookresearch/xformers/issues/841

# taken from: https://github.com/facebookresearch/xformers/blob/748c159096d4f9fcfe3eaf22801e5aed4777210b/xformers/components/positional_embedding/rotary.py
from typing import Tuple

import torch

from open_lm.positional_embedding.utils import apply_rotary_pos_emb
from open_lm.positional_embedding.rotary import RotaryEmbedding


class RotaryEmbeddingTrack(RotaryEmbedding):
    """
    Variation of the rotary position embeddings from RoFormer_ (Su et. al).

    This version differs from the original in that it uses a custom positon vector 
    instead of assuming that the position is the same as the index of the token.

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

    def _update_cos_sin_tables(self, x, seq_dimension=1):
        seq_len = x.shape[seq_dimension]

        # Reset the tables if the sequence length has changed,
        # or if we're on a new device (possibly due to tracing for instance)
        if (
            seq_len != self._seq_len_cached
            or self._cos_cached.device != x.device
            or self._cos_cached.dtype != x.dtype
        ):
            self._seq_len_cached = seq_len
            t = torch.arange(
                x.shape[seq_dimension], device=x.device, dtype=torch.float32
            )
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(x.dtype))
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)

            self._cos_cached = emb.cos()[None, :, None, :].to(x.dtype)
            self._sin_cached = emb.sin()[None, :, None, :].to(x.dtype)
            # Adding 0 because q, k, are padded with 0s
            # such that they are the same dimension as v 
            # that is concatenated with the positions
            self._cos_cached = torch.cat([self._cos_cached, torch.zeros_like(self._cos_cached[..., -1:])], dim=-1).contiguous()
            self._sin_cached = torch.cat([self._sin_cached, torch.zeros_like(self._sin_cached[..., -1:])], dim=-1).contiguous()

        return self._cos_cached, self._sin_cached
    
    def get_fractional_positions(self, positions, num_heads):
        batch, seq_len = positions.shape[:2]
        cos_dim = self._cos_cached.shape[-1]
        positions_seq = positions.float()*(seq_len-1)
        positions_c = torch.ceil(positions_seq).expand(batch, seq_len, num_heads, cos_dim)
        positions_f = torch.floor(positions_seq).expand(batch, seq_len, num_heads, cos_dim)
        # Gather the cos and sin values for the positions and interpolate for the float positions
        cos_positions_c = torch.gather(self._cos_cached.expand(batch, seq_len, num_heads, cos_dim), 1, positions_c.to(torch.long))
        sin_positions_c = torch.gather(self._sin_cached.expand(batch, seq_len, num_heads, cos_dim), 1, positions_c.to(torch.long))
        cos_positions_f = torch.gather(self._cos_cached.expand(batch, seq_len, num_heads, cos_dim), 1, positions_f.to(torch.long))
        sin_positions_f = torch.gather(self._sin_cached.expand(batch, seq_len, num_heads, cos_dim), 1, positions_f.to(torch.long))
        cos_positions = cos_positions_c + (positions_seq - positions_f) * (cos_positions_f - cos_positions_c)
        sin_positions = sin_positions_c + (positions_seq - positions_f) * (sin_positions_f - sin_positions_c)
        
        return cos_positions, sin_positions


    def forward(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the rotary embedding to the queries and keys
        Args:
            q: The queries tensor of shape [batch_size, seq_len, num_heads, head_dim]
            k: The keys tensor of shape [batch_size, seq_len, num_heads, head_dim]
            positions: The positions tensor of shape [batch_size, seq_len]
        """
        self._cos_cached, self._sin_cached = self._update_cos_sin_tables(
            k
        )

        cos_positions, sin_positions = self.get_fractional_positions(positions, k.shape[2])
        
        return (
            apply_rotary_pos_emb(q, cos_positions, sin_positions, torch.ones_like(self._cos_cached)),
            apply_rotary_pos_emb(k, cos_positions, sin_positions, torch.ones_like(self._sin_cached)),
        )

class RotaryTrackWithCast(RotaryEmbeddingTrack):
    def forward(self, q, k, v, positions):
        q, k = super().forward(q, k, positions)
        return q.to(v.dtype), k.to(v.dtype), v