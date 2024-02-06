from typing import Tuple

import torch


class RelativeBiasEncoding(torch.nn.Module):
    """
    A new relative bias position embeddings from Jean Mercat.
    """

    def __init__(self, dim_model: int, seq_len: int, base_frequency: int = 1_000_000, *_, **__):
        super().__init__()
        # Generate and save the inverse frequency buffer (non trainable)
        self.inv_freq = 1.0 / base_frequency
        self.offset = torch.pi / 16
        self.amplitude = dim_model

        self._cos_cached_k = None
        self._sin_cached_k = None
        self._cos_cached_q = None
        self._sin_cached_q = None
        self._seq_len_cached = 0
        self._update_cos_sin_tables(seq_len)

    def _update_cos_sin_tables(self, seq_len: int = None, device: torch.device = None, dtype: torch.dtype = None):
        # If no seq_len is provided, use the cached one
        # If the seq_len is smaller than the cached one it is included in the cached one so no need to update
        if seq_len is None or seq_len < self._seq_len_cached:
            seq_len = self._seq_len_cached

        # Reset the tables if the sequence length has increased,
        # or if we're on a new device (possibly due to tracing for instance)
        if seq_len > self._seq_len_cached or self._cos_cached_k.device != device or self._cos_cached_k.dtype != dtype:
            self._seq_len_cached = seq_len
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            self._cos_cached_k = torch.cos(t * self.inv_freq).reshape(1, -1, 1, 1) * self.amplitude
            self._sin_cached_k = torch.sin(t * self.inv_freq).reshape(1, -1, 1, 1) * self.amplitude
            self._cos_cached_q = torch.cos(t * self.inv_freq + self.offset).reshape(1, -1, 1, 1) * self.amplitude
            self._sin_cached_q = torch.sin(t * self.inv_freq + self.offset).reshape(1, -1, 1, 1) * self.amplitude

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        self._update_cos_sin_tables(
            k.shape[1] + offset, device=k.device, dtype=k.dtype
        )
        batch, seq_len, head_dim, _ = q.shape
        amplitude_qk = torch.sigmoid((q[..., -2:]*k[..., -2:]).sum(dim=-1, keepdim=True))
        # amplitude_qk = 10
        cos_q = self._cos_cached_q[:, offset:offset + q.shape[1]].expand(batch, seq_len, head_dim, 1) * amplitude_qk
        sin_q = self._sin_cached_q[:, offset:offset + q.shape[1]].expand(batch, seq_len, head_dim, 1) * amplitude_qk
        cos_k = self._cos_cached_k[:, offset:offset + k.shape[1]].expand(batch, seq_len, head_dim, 1) * amplitude_qk
        sin_k = self._cos_cached_k[:, offset:offset + k.shape[1]].expand(batch, seq_len, head_dim, 1) * amplitude_qk
        q = torch.cat([q[..., :-2], cos_q, sin_q], dim=-1)
        k = torch.cat([k[..., :-2], cos_k, sin_k], dim=-1)

        return q, k


class RelativeBiasEncodingWithCast(RelativeBiasEncoding):
    def forward(self, q, k, v, offset: int = 0):
        q, k = super().forward(q, k, offset)
        return q.to(v.dtype), k.to(v.dtype), v
