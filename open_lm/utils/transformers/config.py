from transformers import PretrainedConfig
from typing import List


class OpenLMConfig(PretrainedConfig):
    model_type = "openlm"
    def __init__(
        self,
        hidden_dim: int = 768, 
        n_layers: int = 12,
        n_heads: int = 12,
        seq_len: int = 2048,
        vocab_size: int = 50304,
        post_embed_norm: bool = False,
        weight_tying: bool = False,
        attention_dropout: float = 0.0,
        qk_norm: bool = False,
        model_norm: str = "default_layer_norm",
        attention_type: str = "xformers",
        positional_embedding_type: str = "rotary",
        **kwargs
    ):
        # Used by huggingface transformers
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.post_embed_norm = post_embed_norm
        self.weight_tying = weight_tying
        self.tie_word_embeddings = weight_tying
        self.attention_dropout = attention_dropout
        self.qk_norm = qk_norm
        self.model_norm = model_norm
        self.attention_type = attention_type
        self.positional_embedding_type = positional_embedding_type



if __name__ == '__main__':
    config = {
        "hidden_dim": 768,
        "n_layers": 12,
        "n_heads": 12,
        "seq_len": 2048,
        "vocab_size": 50304,
        "pre_ln": False,
        "pos_embed_type": "rope",
        "weight_tying": False,
        "attn_type": "xformers"
    }
    openlm_config = OpenLMConfig(config)
    openlm_config.save_pretrained("open_lm_config")

