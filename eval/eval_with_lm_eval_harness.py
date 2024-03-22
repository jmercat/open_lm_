import argparse
import builtins as __builtin__
import json
import os
from pprint import pprint
import subprocess
import uuid
from datetime import datetime
from typing import List
import shutil
import torch.distributed as dist

import pytz
import torch
from lm_eval import evaluator, utils as lm_eval_utils
from lm_eval.tasks import TaskManager
from open_lm.file_utils import remote_sync
from pytz import timezone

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
def evaluate(args):
    pprint(args)

    harness_model = "open_lm"
    temp_config_file_path = None
    if args.config.startswith("s3://"):
        temp_file_dir = "eval/sagemaker_scripts"
        temp_config_file_path = f"{temp_file_dir}/{args.model}.json"
        remote_sync(args.config, temp_config_file_path, "s3")
        args.config = temp_config_file_path

    model_args = f"pretrained={args.model},checkpoint={args.checkpoint},tokenizer={args.tokenizer},config_file={args.config}"
    if args.model.startswith("mamba"):
        harness_model = "mamba_open_lm"

    print(f"model_args: {model_args}")  
    task_manager = TaskManager()
    task_list = args.tasks.split(",")
    task_names = task_manager.match_tasks(task_list)
    for task in [task for task in task_list if task not in task_names]:
        if os.path.isfile(task):
            config = lm_eval_utils.load_yaml_config(task)
            task_names.append(config)
    task_missing = [
        task for task in task_list if task not in task_names and "*" not in task
    ]  # we don't want errors if a wildcard ("*") task name was used

    if task_missing:
        missing = ", ".join(task_missing)
        print(
            f"Tasks were not found: {missing}\n"
            f"{lm_eval_utils.SPACING}Try `lm-eval --tasks list` for list of available tasks",
        )
        raise ValueError(
            f"Tasks not found: {missing}. Try `lm-eval --tasks list` for list of available tasks, or '--verbosity DEBUG' to troubleshoot task registration issues."
        )
    
    evaluate_args = {
        "model": harness_model,
        "model_args": model_args,
        "tasks": task_names,
        "batch_size": args.batch_size,
        "device": args.device,
        "task_manager": task_manager,
        "random_seed": 0,
        "numpy_random_seed": 1234,
        "torch_random_seed": 1234,
    }
    if args.gen_kwargs:
        evaluate_args["gen_kwargs"] = args.gen_kwargs

    results = evaluator.simple_evaluate(
        **evaluate_args,
    )

    if temp_config_file_path is not None:
        os.remove(temp_config_file_path)

    return results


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
    # Argument for uploading results

    parser.add_argument("--checkpoint", default=None, type=str, help="Path to checkpoint to evaluate.")
    parser.add_argument("--tasks", type=str, default="hellaswag,arc_easy,arc_challenge,mmlu,winogrande,piqa")
    parser.add_argument("--tokenizer", type=str, default="EleutherAI/gpt-neox-20b")
    parser.add_argument("--config", default=None, type=str)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--model", type=str, default="open_lm_1b")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g. cuda, cuda:0, cpu).")
    parser.add_argument("--gen_kwargs", type=str, default=None)
    args = parser.parse_args()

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

    eval_metrics = {}

    icl_results = evaluate(args)

    if icl_results is not None:
        eval_metrics = icl_results['results']

        date_format = "%Y_%m_%d-%H_%M_%S"
        date = datetime.now(tz=pytz.utc)
        date = date.astimezone(timezone("US/Pacific"))
        date = date.strftime(date_format)

        output = {
            "uuid": str(uuid.uuid4()),
            "model": args.model,
            "checkpoint": args.checkpoint,
            "creation_date": date,
            "eval_metrics": eval_metrics,
        }

        # print output in a nice table
        print("Eval Results")
        print()
        print(f"| {'UUID'} | {'Model'} | {'Checkpoint'} |")
        print(f"| {'-'*36} | {'-'*20} | {'-'*100} |")
        print(f"| {output['uuid']} | {output['model']:<20} | {output['checkpoint']:<100} |")
        print()
        print("Eval Metrics")
        print()
        

        for metric in output["eval_metrics"]:
            print(f"| {metric} |")
            print(f"| {str(output['eval_metrics'][metric])} |")
            print()

        with open(output_file, "w") as f:
            json.dump(output, f, indent=4)

        if args.remote_sync is not None:
            remote_sync(output_file, args.remote_sync, args.remote_sync_protocol)
        return output


if __name__ == "__main__":
    main()
