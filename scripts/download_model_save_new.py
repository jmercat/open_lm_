import wandb
import argparse
import subprocess
import json
import os


def download_checkpoint():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-name", type=str, default="")
    parser.add_argument("--wandb-id", type=str, default="")
    parser.add_argument("--epoch", type=int, default=-1)
    parser.add_argument("--output", type=str, default="./checkpoints/auto-download/")
    args, others = parser.parse_known_args()

    wandb_name = args.wandb_name
    epoch = args.epoch

    wandb_api = wandb.Api()
    if args.wandb_id == "":
        runs = wandb_api.runs(path="tri/lm1", filters={"Display_name": wandb_name})
        if runs.length is None:
            raise RuntimeError(f"No runs found with name {wandb_name}")
        elif runs.length > 1:
            print(
                f"Multiple runs found with name {wandb_name}, using the most recent one ({runs[0].id})"
            )
        run = runs[0]
    elif args.wandb_name == "":
        assert args.wandb_id != "", "Must specify either wandb-name or wandb-id"
        run = wandb_api.run(args.wandb_id)
    s3_path = run.config["remote_sync"]
    name = run.config["name"]
    s3_path = f"{s3_path}{name}/"

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    if epoch == -1:
        # Get list of files in s3_path starting with epoch_
        files = subprocess.run(
            f"aws s3 ls {s3_path}checkpoints/ | awk '{{print $4}}' | grep epoch_",
            shell=True,
            capture_output=True,
        )
        files = files.stdout.decode("utf-8").split("\n")
        files = [f for f in files if f != ""]
        files = [f.split("epoch_")[1].split(".pt")[0] for f in files]
        files = [int(f) for f in files]
        epoch = max(files)
    
    print(f"Downloading checkpoint from {s3_path}epoch_{epoch}.pt")

    print(
        f"aws s3 sync {s3_path + 'checkpoints/'} {args.output} --exclude \"*\" --include \"epoch_{epoch}.pt\""
    )
    subprocess.run(
        f"aws s3 sync {s3_path + 'checkpoints/'} {args.output} --exclude \"*\" --include \"epoch_{epoch}.pt\"",
        shell=True,
    )
    subprocess.run(
        f'aws s3 sync {s3_path}/{args.output} --exclude "*" --include "params.txt"',
        shell=True,
    )

    assert (
        "--resume" not in others
    ), "Resume should not be specified in the command line arguments, it is automatically set."
    others.append("--resume")
    others.append(args.output + f"epoch_{epoch}.pt")
    print(f"Downloading from {args.output + f'epoch_{epoch}.pt'}")

    model_args = json.load(
        open(f"open_lm/model_configs/{run.config['model']}.json", "r")
    )
    for key, value in model_args.items():
        if key == "hidden_dim":
            run_key = "dim"
            print(run.config.keys())
        else:
            run_key = key
        try:
            model_args[key] = run.config[run_key]
        except:
            print(
                f"Key {key} not found in run config, using the value from the model config."
            )
            model_args[key] = json.load(
                open(
                    os.path.join(
                        "open_lm", "model_configs", run.config["model"] + ".json"
                    ),
                    "r",
                )
            )[key]

    json.dump(model_args, open("open_lm/model_configs/downloaded_config.json", "w"))

    assert (
        "--model" not in others
    ), "Model should not be specified in the command line arguments, it is automatically set."
    others.append("--model")
    others.append("downloaded_config")

    assert (
        " --model-norm" not in others
    ), "Model norm should not be specified in the command line arguments, it is automatically set."
    others.append("--model-norm")
    others.append(run.config["model_norm"])

    return others


if __name__ == "__main__":
    download_checkpoint()
