from dataclasses import fields
from typing import List

from transformers import PretrainedConfig

from open_lm.model import Params


class OpenLMConfig(PretrainedConfig):
    model_type = "openlm"

    def __init__(self, params: Params, **kwargs):
        # Used by huggingface transformers
        super().__init__(**kwargs)
        if "weight_tying" in kwargs:
            self.tie_word_embeddings = kwargs["weight_tying"]
        else:
            self.tie_word_embeddings = params.weight_tying
        for field in fields(Params):
            setattr(self, field.name, getattr(params, field.name))


class MambaConfig(PretrainedConfig):
    model_type = "mamba"

    def __init__(self, params: dict, **kwargs):
        # Used by huggingface transformers
        super().__init__(**kwargs)
        self.tie_word_embeddings = False
        for field in ["d_model", "n_layer", "vocab_size", "seq_len"]:
            setattr(self, field, params.get(field))

    def to_dict(self):
        return {
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "vocab_size": self.vocab_size,
        }