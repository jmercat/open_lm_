import numpy as np


def assign_learning_rate(optimizer, new_lr):
    for param_group in optimizer.param_groups:
        param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length


def const_lr(optimizer, base_lr, warmup_length, steps):
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
        else:
            lr = base_lr
        assign_learning_rate(optimizer, lr)
        return lr
    return _lr_adjuster


def const_lr_cooldown(optimizer, base_lr, warmup_length, steps, cooldown_steps, cooldown_power=1.0, cooldown_end_lr=0.):
    def _lr_adjuster(step):
        start_cooldown_step = steps - cooldown_steps
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
        else:
            if step < start_cooldown_step:
                lr = base_lr
            else:
                e = step - start_cooldown_step
                es = steps - start_cooldown_step
                # linear decay if power == 1; polynomial decay otherwise;
                decay = (1 - (e/es)) ** cooldown_power
                lr = decay * (base_lr - cooldown_end_lr) + cooldown_end_lr
        assign_learning_rate(optimizer, lr)
        return lr
    return _lr_adjuster


def cosine_lr(optimizer, base_lr, warmup_length, steps, min_lr, force_min_lr):
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
        else:
            e = step - warmup_length
            es = steps - warmup_length
            lr = min_lr + 0.5 * (1 + np.cos(np.pi * e / es)) * (base_lr - min_lr)
            lr = max(lr, force_min_lr)
        assign_learning_rate(optimizer, lr)
        return lr
    return _lr_adjuster

def random_cosine_lr(optimizer, base_lr, warmup_length, steps, min_lr, force_min_lr):
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
        else:
            e = step - warmup_length
            es = steps - warmup_length
            r = np.random.lognormal(0, 0.5)
            lr = min_lr + 0.5 * (1 + np.cos(np.pi * e / es)) * (base_lr - min_lr) * r
            lr = max(lr, force_min_lr)
        assign_learning_rate(optimizer, lr)
        return lr
    return _lr_adjuster

class sequence_length_scheduler_accum:
    def __init__(self, base_seq_len, warmup_length, steps, min_seq_len, accumulation_steps):
        assert base_seq_len % min_seq_len == 0, "base_seq_len must be a multiple of min_seq_len"

        self.chunk_size = (base_seq_len - min_seq_len) // accumulation_steps
        self.num_chunks = (base_seq_len - min_seq_len) // self.chunk_size
        self.add_chunk_every = (steps - warmup_length) // self.num_chunks
        self.min_seq_len = min_seq_len
        self.accumulation_steps = accumulation_steps
        self.warmup_length = warmup_length

    def __call__(self, step):
        if step < self.warmup_length:
            seq_len = self.min_seq_len
            accumulation_steps = 1
        # elif (step - self.warmup_length)%chunk_size == chunk_size - 1:
        else:
            number_of_chunks = (step - self.warmup_length + 1)//self.add_chunk_every
            accumulation_steps = min(number_of_chunks + 1, self.accumulation_steps)
            seq_len = self.min_seq_len + number_of_chunks * self.chunk_size
        return seq_len, accumulation_steps, 1
    

class sequence_length_scheduler_batch:
    def __init__(self, base_seq_len, warmup_length, steps, min_seq_len, accumulation_steps):
        assert base_seq_len % min_seq_len == 0, "base_seq_len must be a multiple of min_seq_len"
        self.chunk_size = base_seq_len // min_seq_len
        self.num_chunks = base_seq_len // self.chunk_size
        self.add_chunk_every = (steps - warmup_length) // self.num_chunks
        self.min_seq_len = min_seq_len
        self.warmup_length = warmup_length
        self.base_seq_len = base_seq_len
        self.accumulation_steps = accumulation_steps

    def __call__(self, step):
        if step < self.warmup_length:
            seq_len = self.min_seq_len
            accumulate_batches = 1
            accumulation_steps = 1
        # elif (step - self.warmup_length)%chunk_size == chunk_size - 1:
        else:
            number_of_chunks = (step - self.warmup_length + 1)//self.add_chunk_every
            seq_len = min(self.min_seq_len + number_of_chunks * self.chunk_size, self.base_seq_len)
            accumulate_batches = self.base_seq_len // seq_len
            accumulation_steps = max((self.accumulation_steps*seq_len)//self.base_seq_len, 1)
        return seq_len, accumulation_steps, accumulate_batches


def identity_sequence_length_scheduler(base_seq_len, accumulation_steps):
    def _seq_len_adjuster(step):
        return base_seq_len, accumulation_steps, 1
    return _seq_len_adjuster