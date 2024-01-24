import argparse
import builtins as __builtin__
import json
import os
import subprocess
import time
import uuid
from collections import defaultdict
from datetime import datetime
from typing import List
import shutil

import pytz
import torch
import yaml
from composer.loggers import InMemoryLogger, LoggerDestination
from composer.trainer import Trainer
from composer.utils import dist, get_device, reproducibility
from llmfoundry.utils.builders import build_icl_evaluators, build_logger
from omegaconf import OmegaConf as om
from open_lm.attention import ATTN_ACTIVATIONS, ATTN_SEQ_SCALARS
from open_lm.data import get_data
from open_lm.distributed import broadcast_object, init_distributed_device, is_master
from open_lm.model import create_params
from open_lm.main import load_model
from open_lm.params import add_model_args, add_training_args
from open_lm.evaluate import evaluate_loop
from open_lm.file_utils import remote_sync
from open_lm.utils.llm_foundry_wrapper import SimpleComposerOpenLMCausalLM
from open_lm.utils.transformers.hf_config import OpenLMConfig
from open_lm.utils.transformers.hf_model import OpenLMforCausalLM
from pytz import timezone
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTNeoXTokenizerFast, LlamaTokenizerFast

builtin_print = __builtin__.print


def setup_for_distributed(is_master):
    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def check_and_download_data():
    if not os.path.exists("local_data"):
        current_dir = os.path.dirname(os.path.realpath(__file__))

        if os.path.exists(f"{current_dir}/local_dir"):
            shutil.copytree(f"{current_dir}/local_dir", "local_dir")
        else:
            print("local_data folder does not exist. Running bash script...")
            script_path = os.path.join(current_dir, "download_eval_data.sh")

            subprocess.call([script_path])
            print("Done downloading data.")


@torch.no_grad()
def evaluate(model, tokenizer, cfg):
    cfg.dist_timeout = cfg.get("dist_timeout", 600.0)

    reproducibility.seed_all(cfg.seed)
    dist.initialize_dist(get_device(None), timeout=cfg.dist_timeout)
    setup_for_distributed(dist.get_global_rank() == 0)

    # Check if the data is downloaded, if not, download it.
    check_and_download_data()

    composer_model = SimpleComposerOpenLMCausalLM(model, tokenizer)

    icl_tasks_w_categories = list(
        filter(lambda x: 0 if "has_categories" not in x else x["has_categories"], cfg.icl_tasks)
    )
    icl_tasks_w_categories = list(map(lambda x: x["label"], icl_tasks_w_categories))

    evaluators, logger_keys = build_icl_evaluators(
        cfg.icl_tasks, tokenizer, cfg.max_seq_len, cfg.device_eval_batch_size
    )
    in_memory_logger = InMemoryLogger()  # track metrics in the in_memory_logger
    loggers: List[LoggerDestination] = [
        build_logger(name, logger_cfg) for name, logger_cfg in (cfg.get("loggers") or {}).items()
    ]
    loggers.append(in_memory_logger)

    fsdp_config = None
    fsdp_config = om.to_container(fsdp_config, resolve=True) if fsdp_config is not None else None

    load_path = cfg.get("load_path", None)

    trainer = Trainer(
        model=composer_model,
        loggers=loggers,
        precision=cfg.precision,
        fsdp_config=fsdp_config,  # type: ignore
        load_path=load_path,
        load_weights_only=True,
        progress_bar=False,
        log_to_console=True,
        dist_timeout=cfg.dist_timeout,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    a = time.time()
    trainer.eval(eval_dataloader=evaluators)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    b = time.time()

    print(f"Ran eval in: {b-a} seconds")

    performance_on_tasks = defaultdict(list)
    for key in logger_keys:
        if key in in_memory_logger.data:
            result = in_memory_logger.data[key][0][1].item()
            flag = True
            if len(icl_tasks_w_categories) > 0:
                for task in icl_tasks_w_categories:
                    if task in key:
                        performance_on_tasks[task].append(result)
                        flag = False
            if flag:
                performance_on_tasks[key].append(result)

    report_results = {}
    for task in performance_on_tasks:
        result = sum(performance_on_tasks[task]) / len(performance_on_tasks[task])
        if len(task.split("/")) > 1:
            label = task.split("/")[1]
            report_results[label] = result
        else:
            report_results[task] = result
    print(report_results)
    return report_results


def main():
    """
    Usage:
    python eval_openlm_ckpt.py --checkpoint <path_to_openlm_checkpoint>  --model <name_of_model_config> --eval-yaml <path_to_eval_yaml> --tokenizer <tokenizer_name_or_path>
    example:
    cd eval
    python eval_openlm_ckpt.py --checkpoint ../checkpoints/llama2_7b.pt --model llama2_7b.json --eval-yaml in_memory_hf_eval.yaml --tokenizer <path_to_tokenizer>
    multi-gpu example:
    cd eval
    torchrun --nproc_per_node 3 eval_openlm_ckpt.py --checkpoint ../checkpoints/llama2_7b.pt --model llama2_7b.json --eval-yaml in_memory_hf_eval.yaml --tokenizer <path_to_tokenizer>

    torchrun --nproc_per_node 3 eval_openlm_ckpt.py --checkpoint checkpoint.pt --config params.txt
    """
    parser = argparse.ArgumentParser()
    # Arguments for loading the model
    add_model_args(parser)
    add_training_args(parser)
        
    # Argument for uploading results

    parser.add_argument("--checkpoint", default=None, type=str, help="Path to checkpoint to evaluate.")
    parser.add_argument("--eval-yaml", type=str, default="light.yaml")
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neox-20b")
    parser.add_argument("--config", default=None, type=str)
    parser.add_argument("--hf-cache-dir", default=None)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--donot-compute-perplexity", action="store_true")

    args = parser.parse_args()
    if args.config is not None:
        assert args.hf_model is None, (
            "If you are using a config file, "
            "you are trying to evaluate open_lm model. Please remove hf-model argument."
        )

        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        for k, v in config.items():
            if v == "None":
                v = None

            # we changed args
            if k == "batch_size":
                k = "per_gpu_batch_size"
            if k == "val_batch_size":
                k = "per_gpu_val_batch_size"
            if k == "val_data" and args.val_data != None:
                continue
            setattr(args, k, v)
    else:
        # Most probably evaling a hf-model.

        assert args.hf_model, (
            "If you are not using a config file, you might want to evaluate a Hugginface model, "
            "so please provide hf-model argument."
        )
        # Computing perplexity for HF model doesn't make sense.
        args.donot_compute_perplexity = True

        # Setting those params as they are needed to distributed evals
        # and they are supposed to come from config file.
        args.dist_backend = "nccl"
        args.dist_url = "env://"
        args.no_set_device_rank = False
        args.model = args.hf_model
    with open(args.eval_yaml) as f:
        eval_cfg = om.load(f)
    args.remote_sync = None
    args.resume = args.checkpoint
    # args.output_file = "/opt/ml/results/eval_results.json"
    if args.output_file.startswith("s3://"):
        args.remote_sync = args.output_file
        args.remote_sync_protocol = "s3"
        output_file = "tmp/eval_results.json"
    else:
        output_file = args.output_file
    directory = os.path.dirname(output_file)
    if directory != "" and not os.path.exists(directory):
        os.makedirs(directory)

    print(args)

    print("Loading model into the right classes")
    if args.hf_model is not None:
        eval_model = AutoModelForCausalLM.from_pretrained(args.hf_model, cache_dir=args.hf_cache_dir)
    else:
        params = create_params(args)
        eval_model = OpenLMforCausalLM(OpenLMConfig(params))

    if "gpt-neox-20b" in args.tokenizer:
        tokenizer = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")
    elif "llama" in args.tokenizer:
        tokenizer = LlamaTokenizerFast.from_pretrained(args.tokenizer)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, cache_dir=args.hf_cache_dir)

    if args.checkpoint is not None:
        print("Loading checkpoint , required = True from disk")
        # checkpoint = torch.load(args.checkpoint)

        # state_dict = checkpoint["state_dict"]
        # state_dict = {x.replace("module.", ""): y for x, y in state_dict.items()}
        # eval_model.model.load_state_dict(state_dict)
        load_model(args, eval_model.model)

        # HF model loaded with from_pretrained is by default in eval mode.
        # https://github.com/huggingface/transformers/blob/ebfdb9ca62205279d5019ef1403877461b3b2da4/src/transformers/modeling_utils.py#L2500
        eval_model.model.eval()

    device = init_distributed_device(args)
    eval_model = eval_model.to(device)
    eval_metrics = {}
    if not args.donot_compute_perplexity:
        args.per_gpu_val_batch_size = args.per_gpu_batch_size // args.accum_freq
        val_data, val_data_key = args.val_data, args.val_data_key
        setattr(args, "val_data", [val_data])
        setattr(args, "val_data_key", [val_data_key])
        data = get_data(args, epoch=0, tokenizer=None, skip_train=True)
        results = evaluate_loop(eval_model.model, data["val_list"], 0, args, None)
        perplexity_val = results[0]["loss"]
        eval_metrics["perplexity"] = perplexity_val

    icl_results = evaluate(eval_model, tokenizer, eval_cfg)
    eval_metrics["icl"] = icl_results

    date_format = "%Y_%m_%d-%H_%M_%S"
    date = datetime.now(tz=pytz.utc)
    date = date.astimezone(timezone("US/Pacific"))
    date = date.strftime(date_format)

    output = {
        "name": str(args.eval_yaml)[:-5],
        "uuid": str(uuid.uuid4()),
        "model": args.model,
        "creation_date": date,
        "eval_metrics": eval_metrics,
    }

    # print output in a nice table
    print("Eval Results")
    print()
    print(f"| {'Name'} | {'UUID'} | {'Model'} | {'Creation Date'} |")
    print(f"| {'-'*20} | {'-'*36} | {'-'*20} | {'-'*20} |")
    print(f"| {output['name']} | {output['uuid']} | {output['model']} | {output['creation_date']} |")
    print()
    print("Eval Metrics")
    print()
    
    names = "|"
    values = "|"
    for metric in output["eval_metrics"]:
        names += f" {metric} |"
        values += f" {output['eval_metrics'][metric]} |"
        print()

    with open(output_file, "w") as f:
        json.dump(output, f, indent=4)

    if args.remote_sync is not None:
        remote_sync(args.output_file, args.remote_sync, args.remote_sync_protocol)
    return output


if __name__ == "__main__":
    main()
