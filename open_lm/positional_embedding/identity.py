from typing import Tuple

import torch


class Identity(torch.nn.Identity):
    """
    No positional embedding
    """
    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return q, k


class IdentityWithCast(Identity):
    def forward(self, q, k, v, offset: int = 0):
        q, k = super().forward(q, k, offset)
        return q.to(v.dtype), k.to(v.dtype), v
