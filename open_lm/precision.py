import torch
from contextlib import suppress
from functools import partial


def get_autocast(precision):
    if precision == 'amp':
        return torch.cuda.amp.autocast
    elif precision == 'amp_bfloat16' or precision == 'amp_bf16':
        # amp_bfloat16 is more stable than amp float16 for clip training
        return lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)
    elif precision == "fp8":
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe
        fp8_recipe = recipe.DelayedScaling(margin=0, interval=1, fp8_format=recipe.Format.E4M3)
        return partial(te.fp8_autocast, enabled=True, fp8_recipe=fp8_recipe)
    else:
        return suppress