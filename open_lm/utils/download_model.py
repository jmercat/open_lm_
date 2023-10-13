import wandb
import argparse
import subprocess
import json
import os

def download_checkpoint(path="./checkpoints/auto-download/"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-name", type=str, default="")
    parser.add_argument("--wandb-id", type=str, default="")
    parser.add_argument("--epoch", type=int, default=1)
    args, others = parser.parse_known_args()

    wandb_name = args.wandb_name
    epoch = args.epoch

    wandb_api = wandb.Api()
    if args.wandb_id == "":
        runs = wandb_api.runs(path="tri/lm1", filters={"Display_name": wandb_name})
        if runs.length is None:
            raise RuntimeError(f"No runs found with name {wandb_name}")
        elif runs.length > 1:
            print(f"Multiple runs found with name {wandb_name}, using the most recent one ({runs[0].id})")
        run = runs[0]
    elif args.wandb_name == "":
        assert args.wandb_id != "", "Must specify either wandb-name or wandb-id"
        run = wandb_api.run(args.wandb_id)
    s3_path = "/".join(run.config["sagemaker_submit_directory"].split("/")[:-3])
    s3_path = s3_path + "/checkpoint" + f"/{run.config['name']}" 
    print(f"Downloading checkpoint from {s3_path}")
    print(f"aws s3 sync {s3_path + '/checkpoints/'} {path} --exclude \"*\" --include \"epoch_{epoch}.pt\"")
    subprocess.run(f"aws s3 sync {s3_path + '/checkpoints/'} {path} --exclude \"*\" --include \"epoch_{epoch}.pt\"", shell=True)
    subprocess.run(f"aws s3 sync {s3_path}/ {path} --exclude \"*\" --include \"params.txt\"", shell=True)
            
    assert("--resume" not in others), "Resume should not be specified in the command line arguments, it is automatically set."
    others.append("--resume")
    others.append(path + f"epoch_{epoch}.pt")
    print(f"Resuming from {path + f'epoch_{epoch}.pt'}")

    model_args = json.load(open("open_lm/model_configs/open_lm_160m.json", "r"))
    for key, value in model_args.items():
        if key == "hidden_dim":
            run_key = "dim"
            print(run.config.keys())
        else:
            run_key = key
            
        if run_key in run.config:
            model_args[key] = run.config[run_key]
        elif run_key.replace("_", "-") in run.config:
            model_args[key] = run.config[run_key.replace("_", "-")]
        elif run_key.replace("-", "_") in run.config:
            model_args[key] = run.config[run_key.replace("-", "_")]
        else:
            print(f"Key {key} not found in run config, using the value from the model config.")
            model_args[key] = json.load(open(os.path.join("open_lm", "model_configs", run.config["model"]+".json"), "r"))[key]

    json.dump(model_args, open("open_lm/model_configs/downloaded_config.json", "w"))

    assert("--model" not in others), "Model should not be specified in the command line arguments, it is automatically set."
    others.append("--model")
    others.append("downloaded_config")

    assert(" --model-norm" not in others), "Model norm should not be specified in the command line arguments, it is automatically set."
    others.append("--model-norm")
    others.append(run.config["model_norm"])

    assert("--val-data" in others), "Validation data should be specified in the command line arguments."

    return others
