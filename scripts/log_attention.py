import argparse

import torch
import yaml

from open_lm.attention.attention_logger import AttentionLoggerSingleton
from open_lm.evaluate import evaluate
from open_lm.params import add_training_args, add_model_args, create_params
from open_lm.model import Transformer
from open_lm.data import get_dataset_fn



parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint")
parser.add_argument("--params", type=str, help="Path to the params file")
parser.add_argument("--input-shard", type=str)
parser.add_argument("--device", default="cuda", type=str)
parser.add_argument("--tokenizer", default="EleutherAI/gpt-neox-20b", type=str)
parser.add_argument("--vocab-size", default=50432, type=int)
parser.add_argument("--seq-len", default=2048, type=int)
parser.add_argument("--batch-size", default=1, type=int)
parser.add_argument("--num-batch-limit", default=5, type=int)

add_model_args(parser)
add_training_args(parser)
args = parser.parse_args()
base_name = args.checkpoint.split("/")[-1].split(".")[0]
logger = AttentionLoggerSingleton(log_file=f"attention_logs/attention_qkv_log_{base_name}.json")

# Update the config to use batch size, avoid wandb failure, set validation set, and set precision to float32
with open(args.params, "r") as f:
    params = yaml.safe_load(f)
for arg in vars(args):
    if arg in params:
        # Try to cast params[arg] to the type of args.arg
        if params[arg] == "None":
            new_arg = None
        else:
            try:
                type_cast = type(getattr(args, arg))
                new_arg = type_cast(params[arg])
            except:
                new_arg = params[arg]

        setattr(args, arg, new_arg)

args.val_data = [args.input_shard]
args.per_gpu_val_batch_size = args.batch_size
args.world_size = 1
args.rank = 0
args.distributed = False
args.wandb = False
args.save_to_disk = False
args.train_data_upsampling_factors = None
args.val_num_samples = 0
args.train_num_samples = 0

model = Transformer(create_params(args)).to(args.device)
checkpoint = torch.load(args.checkpoint)
state_dict = checkpoint["state_dict"]
state_dict = {x.replace("module.", ""): y for x, y in state_dict.items()}
# for k in list(state_dict.keys()):
#     if k.endswith("attention.bias") or k.endswith("inv_freq"):
#         del state_dict[k]
model.load_state_dict(state_dict, strict=not args.load_not_strict)

data = {"val": get_dataset_fn(args.dataset_type)(
        args, is_train=False, tokenizer=args.tokenizer, data_key=args.data_key
    )
}
data["val"].dataloader.num_batches = args.num_batch_limit
evaluate(model, data, 0, args, None)

logger.save_to_disk()
