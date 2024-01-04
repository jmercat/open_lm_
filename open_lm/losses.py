import torch
from torch import Tensor
from torch.nn import CrossEntropyLoss
from torch.nn.parameter import Parameter


class SequenceTrackCrossEntropyZLoss(CrossEntropyLoss):
    def __init__(
        self,
        seq_len: int,
        beta: float = 0.999,
        endofsequence: int = 0,
        eps: float = 1e-4,
        weight: Tensor = None,
        size_average=None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(weight=weight, size_average=size_average, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
        self.eps = eps
        self.seq_len = seq_len
        self.beta = beta        
        self.eos = endofsequence
        self.register_buffer("mean_loss", torch.zeros(seq_len, requires_grad=False, dtype=torch.float32)/seq_len)
        self.mean_seq_len = 0
        self.full_seq_ratio = 0

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        self.reduction = "none"
        cross_entropy = super().forward(logits , target).reshape(-1, self.seq_len)
        logits = logits.reshape(-1, self.seq_len, logits.shape[-1])
        target = target.reshape(-1, self.seq_len)

        # Compute positions of the real sequence, i.e. the distance to the previous eos token
        _, positions = get_real_sequence_indices(target, eos_id=self.eos)

        is_full = positions[:, -1] == positions.shape[1] - 1
        if self.full_seq_ratio == 0:
            self.full_seq_ratio = is_full.float().mean()
        else:
            self.full_seq_ratio = self.beta * self.full_seq_ratio + (1 - self.beta) * is_full.float().mean()

        mean_seq_len = positions[:, -1].float().mean()
        if self.mean_seq_len == 0:
            self.mean_seq_len = mean_seq_len
        else:
            self.mean_seq_len = self.beta * self.mean_seq_len + (1 - self.beta) * mean_seq_len

        # Compute the average cross entropy at each position
        loss_sequence = torch.zeros_like(logits[:, :, 0])
        loss_sequence = torch.scatter_reduce(input=loss_sequence.to(cross_entropy.dtype), src=cross_entropy, index=positions, dim=1, reduce="mean")

        loss_sequence_mask = loss_sequence != 0
        mask_sum = loss_sequence_mask.sum(0)
        loss_sequence_sum = loss_sequence[loss_sequence_mask].sum()
        loss_sequence /= loss_sequence_sum
        loss_sequence = (loss_sequence * loss_sequence_mask).sum(0)
        loss_sequence = torch.where(mask_sum == 0, self.mean_loss, loss_sequence)

        # Update the mean loss as the exponential moving average and normalize
        self.mean_loss = self.beta * self.mean_loss + (1 - self.beta) * loss_sequence.detach()
        self.mean_loss = self.mean_loss / self.mean_loss.sum()

        return cross_entropy.mean() + self.eps * torch.square(torch.logsumexp(logits, dim=-1)).mean()

    def get_state(self):
        return {"sequence": self.mean_loss.detach().cpu().numpy(), "seq_len": self.mean_seq_len, "percent_of full sequence": self.full_seq_ratio}



class CrossEntropyLossWithZLoss(CrossEntropyLoss):
    def __init__(
        self,
        eps: float = 1e-4,
        weight: Tensor = None,
        size_average=None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(weight=weight, size_average=size_average, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
        self.eps = eps

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return super().forward(input, target) + self.eps * torch.square(torch.logsumexp(input, dim=-1)).mean()

    def get_state(self):
        return {}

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
        weight: Tensor = None,
        size_average=None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0,
    ) -> None:
        super().__init__(weight=weight, size_average=size_average, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
        self.seq_len = seq_len
        self.beta = beta        
        self.eos = endofsequence
        self.register_buffer("mean_loss", torch.ones(seq_len, requires_grad=False, dtype=torch.float32)/seq_len)
        self.mean_seq_len = 0
        self.full_seq_ratio = 0

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        self.reduction = "none"
        cross_entropy = super().forward(logits , target).reshape(-1, self.seq_len)
        logits = logits.reshape(-1, self.seq_len, logits.shape[-1])
        target = target.reshape(-1, self.seq_len)

        # Compute positions of the real sequence, i.e. the distance to the previous eos token
        _, positions = get_real_sequence_indices(target, eos_id=self.eos)

        is_full = positions[:, -1] == positions.shape[1] - 1
        if self.full_seq_ratio == 0:
            self.full_seq_ratio = is_full.float().mean()
        else:
            self.full_seq_ratio = self.beta * self.full_seq_ratio + (1 - self.beta) * is_full.float().mean()

        mean_seq_len = positions.float().mean() * 2
        if self.mean_seq_len == 0:
            self.mean_seq_len = mean_seq_len
        else:
            self.mean_seq_len = self.beta * self.mean_seq_len + (1 - self.beta) * mean_seq_len

        # Compute the average cross entropy at each position
        loss_sequence = torch.zeros_like(logits[:, :, 0])
        loss_sequence = torch.scatter_reduce(input=loss_sequence, src=cross_entropy, index=positions, dim=1, reduce="mean")

        loss_sequence_mask = loss_sequence != 0
        mask_sum = loss_sequence_mask.sum(0)
        loss_sequence_sum = loss_sequence[loss_sequence_mask].sum()
        loss_sequence /= loss_sequence_sum
        loss_sequence = (loss_sequence * loss_sequence_mask).sum(0)
        loss_sequence = torch.where(mask_sum == 0, self.mean_loss, loss_sequence)

        # Update the mean loss as the exponential moving average and normalize
        self.mean_loss = self.beta * self.mean_loss + (1 - self.beta) * loss_sequence.detach()
        self.mean_loss = self.mean_loss / self.mean_loss.sum()

        loss_weight = 1. / self.mean_loss.detach()
        loss_weight = loss_weight / loss_weight.sum()

        positions[:, 0] = 1
        cross_entropy[positions==0] = 0
        return (cross_entropy.mean(0) * loss_weight).sum()

    def get_state(self):
        return {"sequence": self.mean_loss.detach().cpu().numpy(), "seq_len": self.mean_seq_len, "percent_of full sequence": self.full_seq_ratio}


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
