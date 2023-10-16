"""
This script converts the weights from LLAMA to OpenLM.

Usage: `python convert_llama_to_openlm.py <llama_weight_path> <openlm_weight_path>`

State dict of two frameworks:

```
LLAMA:
layers.0.attention.wq.weight torch.Size([4096, 4096])
layers.0.attention.wk.weight torch.Size([4096, 4096])
layers.0.attention.wv.weight torch.Size([4096, 4096])
layers.0.attention.wo.weight torch.Size([4096, 4096])
layers.0.feed_forward.w1.weight torch.Size([11008, 4096])
layers.0.feed_forward.w2.weight torch.Size([4096, 11008])
layers.0.feed_forward.w3.weight torch.Size([11008, 4096])
layers.0.attention_norm.weight torch.Size([4096])
layers.0.ffn_norm.weight torch.Size([4096])
================================================================================
OpenLM:
layers.0.attention.in_proj.weight torch.Size([12288, 4096])
layers.0.attention.out_proj.weight torch.Size([4096, 4096])
layers.0.attention.pos_embed.inv_freq torch.Size([64])
layers.0.feed_forward.w12.weight torch.Size([22016, 4096])
layers.0.feed_forward.w3.weight torch.Size([4096, 11008])
layers.0.attention_norm.weight torch.Size([4096])
layers.0.attention_norm.bias torch.Size([4096])
layers.0.ffn_norm.weight torch.Size([4096])
layers.0.ffn_norm.bias torch.Size([4096])
```

Convertion rule for each layer:

```
layers.0.attention.wq.weight torch.Size([4096, 4096])
layers.0.attention.wk.weight torch.Size([4096, 4096])
layers.0.attention.wv.weight torch.Size([4096, 4096])
-- concat -->
layers.0.attention.in_proj.weight torch.Size([12288, 4096])
================================================================================
layers.0.attention.wo.weight torch.Size([4096, 4096])
-- assign -->
layers.0.attention.out_proj.weight torch.Size([4096, 4096])
================================================================================
layers.0.feed_forward.w1.weight torch.Size([11008, 4096])
layers.0.feed_forward.w3.weight torch.Size([11008, 4096])
-- concat -->
layers.0.feed_forward.w12.weight torch.Size([22016, 4096])
================================================================================
layers.0.feed_forward.w2.weight torch.Size([4096, 11008])
-- assign -->
layers.0.feed_forward.w3.weight torch.Size([4096, 11008])
================================================================================
rope.freqs torch.Size([64])
-- assign -->
layers.0.attention.pos_embed.inv_freq torch.Size([64])
================================================================================
copy layers.0.attention_norm.weight, layers.0.ffn_norm.weight
================================================================================
set layers.0.attention_norm.bias, layers.0.ffn_norm.bias as zero
```

Other convertion:

```
Convert bf16 to fp32
Remove rope.freqs
Copy tok_embeddings.weight, norm.weight, output.weight
Set norm.bias as zero 
```
"""


import torch
import sys


def convert(llama_state_dict: dict) -> dict:
    openlm_state_dict = {}

    n_layer = len(
        set([key.split(".")[1] for key in llama_state_dict if "layers." in key])
    )
    print(f"n_layer: {n_layer}")

    for key in ["tok_embeddings.weight", "norm.weight", "output.weight"]:
        value = llama_state_dict[key].to(torch.float32)
        assert key not in openlm_state_dict
        openlm_state_dict[key] = value

    # assert "norm.bias" not in openlm_state_dict
    # openlm_state_dict["norm.bias"] = torch.zeros_like(
    #     llama_state_dict["norm.weight"]
    # ).to(torch.float32)

    for i in range(n_layer):
        src_key_1, src_key_2, src_key_3 = (
            f"layers.{i}.attention.wq.weight",
            f"layers.{i}.attention.wk.weight",
            f"layers.{i}.attention.wv.weight",
        )
        tgt_key = f"layers.{i}.attention.in_proj.weight"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = torch.cat(
            [
                llama_state_dict[src_key_1],
                llama_state_dict[src_key_2],
                llama_state_dict[src_key_3],
            ],
            dim=0,
        ).to(torch.float32)

        src_key = f"layers.{i}.attention.wo.weight"
        tgt_key = f"layers.{i}.attention.out_proj.weight"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = llama_state_dict[src_key].to(torch.float32)

        src_key_1, src_key_2 = (
            f"layers.{i}.feed_forward.w1.weight",
            f"layers.{i}.feed_forward.w3.weight",
        )
        tgt_key = f"layers.{i}.feed_forward.w12.weight"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = torch.cat(
            [llama_state_dict[src_key_1], llama_state_dict[src_key_2]], dim=0
        ).to(torch.float32)

        src_key = f"layers.{i}.feed_forward.w2.weight"
        tgt_key = f"layers.{i}.feed_forward.w3.weight"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = llama_state_dict[src_key].to(torch.float32)

        tgt_key = f"layers.{i}.attention.pos_embed.inv_freq"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = llama_state_dict["rope.freqs"].to(torch.float32)

        tgt_key = f"layers.{i}.attention_norm.weight"
        assert tgt_key not in openlm_state_dict
        openlm_state_dict[tgt_key] = llama_state_dict[tgt_key].to(torch.float32)
        # assert tgt_key.replace("weight", "bias") not in openlm_state_dict
        # openlm_state_dict[tgt_key.replace("weight", "bias")] = torch.zeros_like(
        #     llama_state_dict[tgt_key]
        # ).to(torch.float32)

        tgt_key = f"layers.{i}.ffn_norm.weight"
        assert tgt_key not in openlm_state_dict 
        openlm_state_dict[tgt_key] = llama_state_dict[tgt_key].to(torch.float32)
        # assert tgt_key.replace("weight", "bias") not in openlm_state_dict
        # openlm_state_dict[tgt_key.replace("weight", "bias")] = torch.zeros_like(
        #     llama_state_dict[tgt_key]
        # ).to(torch.float32)

    return openlm_state_dict


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python convert_llama_to_openlm.py <llama_weight_path> <openlm_weight_path>"
        )
        exit(1)
    llama_state_dict = torch.load(sys.argv[1])
    openlm_state_dict = {"state_dict": convert(llama_state_dict)}
    torch.save(openlm_state_dict, sys.argv[2])
