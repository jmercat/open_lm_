import torch
from torch import Tensor
from torch.nn import CrossEntropyLoss
from torch.nn.parameter import Parameter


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

    def get_state(self):
        return None

def get_real_sequence_indices(x, eos_id):
    # NOTE: this is a bit of a hack, but we need to get the indices of the real sequence
    # (i.e. excluding the eos in the middle of the sequences) to compute the loss. 
    # We do this by finding the index of the distance to the previous eos token.
    
    eos_idx = torch.argwhere(x == eos_id)
    positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0).repeat(x.shape[0], 1)
    for (i, j) in eos_idx:
        if j < x.shape[1] - 1:
            # The eos token is the last token of the sequence, so we subtract the position after the next token
            positions[i, j + 1:] = positions[i, j + 1:] - positions[i, j + 1]

    return x, positions


class TimeWeightedCrossEntropyLoss(CrossEntropyLoss):
    """
    This loss weights the loss at each position along the sequence by the inverse of the average loss at that position.
    The idea is to not penalize the model too much for making mistakes at the beginning of the sequence, where the model has no context to work with.
    """
    def __init__(
        self,
        seq_len: int,
        beta: float = 0.99,
        endofsequence: int = 0,
        size_average=None,
        ignore_index: int = -100,
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(size_average, ignore_index, reduction="none", label_smoothing=label_smoothing)
        self.eos = endofsequence
        self.beta = beta
        self.seq_len = seq_len
        self.register_buffer("weights", torch.zeros(seq_len, requires_grad=False, dtype=torch.float32)/seq_len)

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        self.reduction = "none"
        cross_entropy = super().forward(logits , target).reshape(-1, self.seq_len)
        logits = logits.reshape(-1, self.seq_len, logits.shape[-1])
        target = target.reshape(-1, self.seq_len)

        # Compute positions of the real sequence, i.e. the distance to the previous eos token
        _, positions = get_real_sequence_indices(target, eos_id=self.eos)

        # Compute the average cross entropy at each position
        weight_sequence = torch.zeros_like(logits[:, :, 0])
        weight_sequence = torch.scatter_reduce(input=weight_sequence, src=cross_entropy, index=positions, dim=1, reduce="mean")

        # The weight is the inverse of the normalized average loss at each position
        weight_sequence_mask = weight_sequence != 0
        mask_sum = weight_sequence_mask.sum(0)
        weight_sequence = 1.0 / (weight_sequence.clamp(min=1e-1, max=1e3) * mask_sum.unsqueeze(0))
        weight_sequence_sum = weight_sequence[weight_sequence_mask].sum()
        weight_sequence /= weight_sequence_sum
        weight_sequence = (weight_sequence * weight_sequence_mask).sum(0)
        weight_sequence = torch.where(mask_sum == 0, self.weights, weight_sequence)

        # Update the weights as the exponential moving average of the weights of the current sequence and normalize
        self.weights = self.beta * self.weights + (1 - self.beta) * weight_sequence.detach()
        self.weights = self.weights / self.weights.sum()

        # # Compute the loss with the new weights along the sequence dimension
        # positions[:, 0] = 1  # We still want to predict the first token
        # cross_entropy = torch.where(positions == 0, 0, cross_entropy)
        # loss = (cross_entropy.mean(0) * self.weights).sum()
        loss = cross_entropy.mean()
        return loss

    def get_state(self):
        return self.weights.detach().cpu().numpy()


class TimeWeightedCrossEntropyWithZLoss(TimeWeightedCrossEntropyLoss):
    def __init__(
        self,
        seq_len: int,
        eps: float = 1e-4,
        beta: float = 0.99,
        endofsequence: int = 0,
        size_average=None,
        ignore_index: int = -100,
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(seq_len, beta, endofsequence, size_average, ignore_index, label_smoothing)
        self.eps = eps

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        return super().forward(logits, target) + self.eps * torch.square(torch.logsumexp(logits, dim=-1)).mean()
    
