from launch_on_sagemaker import main
import argparse
import os
import subprocess
import yaml
from open_lm.params import _MODEL_CONFIGS


def get_last_checkpoint(s3_path, profile=None):
    if profile not in [None, "", "default"]:
        profile = f"--profile {profile}"
    else:
        profile = ""
    # Get list of files in s3_path starting with epoch_
    files = subprocess.run(
        f"aws {profile} s3 ls {s3_path}checkpoints/ | awk '{{print $4}}' | grep epoch_",
        shell=True,
        capture_output=True,
    )
    files = files.stdout.decode("utf-8").split("\n")
    files = [f for f in files if f != ""]
    files = [f.split("epoch_")[1].split(".pt")[0] for f in files]
    files = [int(f) for f in files]
    epoch = max(files)
    return f"{s3_path}checkpoints/epoch_{epoch}.pt"


def main_wrapper():
    """
    This function prepares args and files and calls launch_on_sagemaker main.
    Args:
        model-s3-path: S3 path to model should be in the form
        s3://tri-ml-datasets/openlm/linear/experiments/directory/
            It expects the directory structure to contain:
            -checkpoints/
            -epoch_{n}.pt
            ...
            -params.txt
        batch-size: Batch size
    """
    # Parse args a first time before main parses it again
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default="default", help="Profile name")
    parser.add_argument("--model-s3-path", type=str, required=True, help="S3 path to model")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--entry-point", default="eval/eval_openlm_new.py", help="Entry point to run")
    parser.add_argument("--eval-size", default="light", choices=["light", "medium", "heavy", "hs", "hs20"], help="Eval size")
    parser.add_argument("--tokenizer", default="EleutherAI/gpt-neox-20b", help="Tokenizer")
    parser.add_argument("--cfg-path", default=None, help="Path to config")
    parser.add_argument("--output-dir", default="s3://tri-ml-datasets/openlm/eval/", help="Output file")
    parser.add_argument("--epoch", default=-1, help="Epoch to evaluate")
    parser.add_argument("--compute-perplexity", default=False, action="store_true", help="Compute perplexity eval")
    parser.add_argument("--eval", default="foundry", choices=["foundry", "harness"], help="Eval Framework")
    parser.add_argument("--tasks", type=str, default="hellaswag,arc_easy,arc_challenge,mmlu,winogrande,piqa")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--gen-len", type=int, default=2048)
    namespace, args = parser.parse_known_args()
    batch_size = namespace.batch_size

    if namespace.model_s3_path[-1] != "/":
        namespace.model_s3_path += "/"
    
    model_name = namespace.model_s3_path.split("/")[-2]
    params_name = f"{model_name}_params.yaml"
    config_name = f"{model_name}_config.yaml"
    # Create directory and download config
    os.system(
        f"mkdir -p sagemaker_tmp/",
    )

    os.system(
        f"mkdir -p eval/sagemaker_scripts/model_configs/"
    )
    os.system(
        f"mkdir -p eval/sagemaker_scripts/configs/"
    )

    os.system(
        f"aws s3 cp {namespace.model_s3_path}params.txt sagemaker_tmp/ --profile {namespace.profile}",
    )
    os.system(f"mv sagemaker_tmp/params.txt eval/sagemaker_scripts/model_configs/{params_name}")

    # Update the config to use batch size, avoid wandb failure, set validation set, and set precision to float32
    with open(f"eval/sagemaker_scripts/model_configs/{params_name}", "r") as f:
        params = yaml.safe_load(f)
    params.update(
        {
            "batch_size": batch_size,
            "val_batch_size": batch_size,
            "global_batch_size": batch_size,
            "global_val_batch_size": batch_size,
            "fsdp_amp": False,
            "precision": "float32",
            "val_data": "/opt/ml/code/training/eval_data/open_lm_val/shard_00000000.tar",
            "val_data_key": "json",
            "wandb": False,
            "config": f"eval/sagemaker_scripts/model_configs/{params_name}",
            "seq_len": 2048,
            "load_not_strict": False,
        }
    )
    if namespace.model is None:
        namespace.model = params["model"]

    model_params = _MODEL_CONFIGS[namespace.model]

    for k, v in model_params.items():
        params[k] = model_params[k]

    with open(f"./eval/sagemaker_scripts/model_configs/{params_name}", "w") as f:
        yaml.dump(params, f)

    with open(f"./eval/sagemaker_scripts/configs/{config_name}", "w") as f:
        if namespace.output_dir[-1] != "/":
            namespace.output_dir += "/"
        config = {
            "tokenizer": namespace.tokenizer,
            "config": f"eval/sagemaker_scripts/model_configs/{params_name}",
            "output-file": f"{namespace.output_dir}{model_name}_{namespace.eval_size}.json",
        }

        if namespace.eval == "harness":
            config["tasks"] = namespace.tasks
            config["batch_size"] = namespace.batch_size
            config["model"] = namespace.model
            config["gen_len"] = namespace.gen_len

        elif namespace.eval == "foundry":
            config["eval-yaml"] = f"eval/{namespace.eval_size}.yaml"
        else:
            raise ValueError(f"Eval framework {namespace.eval} not recognized")

        if namespace.epoch == -1:
            config["checkpoint"] = get_last_checkpoint(namespace.model_s3_path, namespace.profile)
        else:
            config["checkpoint"] = f"{namespace.model_s3_path}checkpoints/epoch_{namespace.epoch}.pt"
        if namespace.compute_perplexity:
            config["compute-perplexity"] = ""
        yaml.dump(config, f)

    # # Update eval config batch size
    # with open(f"eval/{namespace.eval_size}.yaml", "r") as f:
    #     eval_config = yaml.safe_load(f)

    # original_batch_size = eval_config["batch_size"]
    # eval_config["batch_size"] = batch_size

    # with open(f"eval/{namespace.eval_size}.yaml", "w") as f:
    #     yaml.dump(eval_config, f)

    # update args
    args.extend(
        [
            "--entry-point",
            namespace.entry_point,
            "--cfg-path",
            f"eval/sagemaker_scripts/configs/{config_name}",
            "--profile",
            namespace.profile,
        ]
    )

    main(args)

    # # Set eval config back to original batch size
    # eval_config["batch_size"] = original_batch_size
    # with open(f"eval/{namespace.eval_size}.yaml", "w") as f:
    #     yaml.dump(eval_config, f)


if __name__ == "__main__":
    main_wrapper()
