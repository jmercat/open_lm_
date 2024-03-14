import argparse

from open_lm.attention.attention_logger import AttentionLoggerSingleton
from open_lm.evaluate import evaluate
from open_lm.params import add_training_args, add_model_args, create_params
from open_lm.model import Transformer
from open_lm.data import get_dataset_fn

logger = AttentionLoggerSingleton(log_file="attention_logs/attention_qkv_log_test.json")


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint")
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
args.val_data = [args.input_shard]
args.per_gpu_val_batch_size = args.batch_size
args.world_size = 1
args.rank = 0
args.distributed = False
args.wandb = False
args.save_to_disk = False

model = Transformer(create_params(args)).to(args.device)

data = {"val": get_dataset_fn(args.dataset_type)(
        args, is_train=False, tokenizer=args.tokenizer, data_key="json"
    )
}
data["val"].dataloader.num_batches = args.num_batch_limit
evaluate(model, data, 0, args, None)

logger.save_to_disk()
