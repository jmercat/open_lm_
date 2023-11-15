import torch
from torch import Tensor
from torch.nn import CrossEntropyLoss


class CrossEntropyLossWithZLoss(CrossEntropyLoss):
    def __init__(
        self,
        eps: float = 1e-4,
        weight: Tensor = None,
        size_average=None,
        ignore_index: int = -100,
        reduce=None,
        reduction: str = "mean",
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(weight, size_average, ignore_index, reduce, reduction, label_smoothing)
        self.eps = eps

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return super().forward(input, target) + self.eps * torch.square(torch.logsumexp(input, dim=-1)).mean()


# def get_sequence_positions(target: Tensor, eos: int = 0) -> Tensor:
#     eos_idx = torch.argwhere(target == eos)
#     positions = torch.arange(target.shape[1], device=target.device).unsqueeze(0).repeat(target.shape[0], 1)
#     positions = positions - eos_idx[..., None].clamp(max=positions).squeeze(-1)
#     positions[target == eos] = 0
#     return positions

# class TimeWeightedCrossEntropyLoss(CrossEntropyLoss):
#     def __init__(
#         self,
#         beta: float = 0.99,
#         endofsequence: int = 0,
#         size_average=None,
#         ignore_index: int = -100,
#         reduce=None,
#         reduction: str = "mean",
#         label_smoothing: float = 0,
#     ) -> None:
#         super().__init__(size_average, ignore_index, reduce=False, reduction, label_smoothing)
#         self.eos = endofsequence
#         self.beta = beta
#         self.weights = None

#     def forward(self, input: Tensor, target: Tensor) -> Tensor:
#         if self.weights is None:
#             self.weights = torch.ones_like(input[:1], dtype=torch.float32)
#         eos_idx = torch.argwhere(target == self.eos)
        
#         # Compute positions
#         positions = get_sequence_positions(target, eos=self.eos)

#         cross_entropy = super().forward(input, target)
#         # Compute the average cross entropy at each position
        
