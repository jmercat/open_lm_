import torch
from open_lm.model import Params, Transformer


def test_create_giant_model():
    # Creates a model with >1T params, which would require >4TB RAM naively, but should work with meta device.
    with torch.device("meta"):
        model = Transformer(Params(dim=10240, n_layers=1024, n_heads=100, vocab_size=32000))
        print(f"Model (has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters):")
