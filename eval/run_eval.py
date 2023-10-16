import glob
import json
import os

import datasets
import transformers
from accelerate import Accelerator
from kiji.eval.lm_eval.arguments import EvalArguments
from kiji.eval.lm_eval.evaluator import Evaluator
from kiji.eval.lm_eval.tasks import ALL_TASKS, BBH_TASKS, MMLU_TASKS
from kiji.eval.utils import MultiChoice, ResultsDB, process_task_names
from transformers import (GPTNeoXTokenizerFast,
                          HfArgumentParser)

from scripts.inference import get_generator
from open_lm.utils.download_model import download_checkpoint

results, gens_and_refs = {}, {}


def parse_args(args=None):
    parser = HfArgumentParser(EvalArguments)

    # Model arguments
    parser.add_argument(
        "--model",
        default="",
        help="Model to evaluate, provide a repo name in Hugging Face hub or a local path",
    )
    parser.add_argument('--params', default="")
    parser.add_argument('--wandb-dir', default="")
    parser.add_argument('--max-gen-len', default=200)
    parser.add_argument('--top-p', default=0.95)
    parser.add_argument(
        "--revision",
        default=None,
        help="Model revision to use",
    )
    parser.add_argument(
        "--use_auth_token",
        action="store_true",
        help="Use the token generated when running `huggingface-cli login` (necessary for private model).",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Use a model with custom code, this requires executing code by the author of the model.",
    )
    parser.add_argument(
        "--large_model",
        action="store_true",
        help="Use model parallelism for larger models. Do NOT use if accelerate is being used.",
    )
    parser.add_argument(
        "--seq2seq",
        action="store_true",
        help="Use seq2seq model instead of causal LM",
    )   

    # Task arguments
    parser.add_argument(
        "--tasks",
        default=None,
        choices=MultiChoice(ALL_TASKS),
        help=f"Evaluation tasks from {ALL_TASKS}",
    )
    parser.add_argument(
        "--prompt_version",
        default=None,
        type=int,
        help="Select between different versions of prompts",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for evaluation on each worker, can be larger for HumanEval",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        help="Model precision, from: fp32, fp16 or bf16",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of samples to solve and evaluate from the benchmark",
    )

    # Generation/logging arguments
    parser.add_argument(
        "--postprocess",
        action="store_false",
        help="Postprocess model outputs before execution, always on except during generation tests",
    )
    parser.add_argument(
        "--allow_code_execution",
        action="store_true",
        help="Allow code evaluation to execute external/untrusted Python code on your machine",
    )
    parser.add_argument(
        "--generation_only",
        action="store_true",
        help="Do code generation but no evaluation",
    )
    parser.add_argument(
        "--load_generations_path",
        type=str,
        default=None,
        help="Path of file with previously generated solutions, if provided generation is skipped and only evaluation is done",
    )
    parser.add_argument(
        "--no_save",
        action="store_true",
        help="If set to true, will not save generations.json and references.json",
    )
    parser.add_argument(
        "--save-dir", type=str, default="./results", help="Path to save the results"
    )

    # Leaderboard arguments
    parser.add_argument(
        "--leaderboard_upload",
        action="store_true",
        help="If set to true, upload score to LM leaderboard.",
    )
    parser.add_argument(
        "--leaderboard_name",
        type=str,
        default=None,
        help="Name to use in LM leaderboard. Defaults to HF model name",
    )
    parser.add_argument(
        "--leaderboard_overwrite",
        action="store_true",
        help="Overwrite the model's existing scores in the leaderboard.",
    )
    return parser.parse_args(args)


def main_process_print(message, accelerator):
    if accelerator.is_main_process:
        print(message)


def save_files(args, task, generations, references):
    if args.no_save:
        return
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    save_generations_path = f"{args.save_dir}/{task}_generations.json"
    with open(save_generations_path, "w") as fp:
        json.dump(generations, fp)
        print(f"generations were saved at {save_generations_path}")
    save_references_path = f"{args.save_dir}/{task}_references.json"
    with open(save_references_path, "w") as fp:
        json.dump(references, fp)
        print(f"references were saved at {save_references_path}")


def run_generation(args, task_names, accelerator, evaluator):
    for task in task_names:
        generations, references = evaluator.generate_text(task)
        gens_and_refs[task] = (generations, references)
        if accelerator.is_main_process:
            save_files(args, task, generations, references)


def aggregate_results(args, results):
    mmlu_scores = []
    for mmlu_task in MMLU_TASKS:
        if f"mmlu-{mmlu_task}" in results:
            mmlu_scores.append(results[f"mmlu-{mmlu_task}"])
    if len(mmlu_scores) == len(MMLU_TASKS):
        results["mmlu"] = sum(mmlu_scores) / len(mmlu_scores)

    bbh_scores = []
    for bbh_task in BBH_TASKS:
        if f"bbh-{bbh_task}" in results:
            bbh_scores.append(results[f"bbh-{bbh_task}"])
    if len(bbh_scores) == len(BBH_TASKS):
        results["bbh"] = sum(bbh_scores) / len(bbh_scores)
    return results


def score_upload(args, json_results):  # noqa: C901
    results_dict = json.loads(json_results)

    # Set model_name
    if args.leaderboard_name is None:
        model_name = results_dict["config"]["model"]
    else:
        model_name = args.leaderboard_name

    # Create results_to_log
    results_to_log = {"model_name": model_name}
    results_to_log["name_for_search"] = model_name.split("/")[-1]
    if "humaneval" in results_dict:
        results_to_log["humaneval"] = results_dict["humaneval"]["pass@1"]
    if "mbpp" in results_dict:
        results_to_log["mbpp"] = results_dict["mbpp"]["pass@1"]
    if "mmlu" in results_dict:
        results_to_log["mmlu"] = results_dict["mmlu"]
    if "bbh" in results_dict:
        results_to_log["bbh"] = results_dict["bbh"]
    if "arc" in results_dict:
        results_to_log["arc"] = results_dict["arc"]
    if "gsm8k" in results_dict:
        results_to_log["gsm8k"] = results_dict["gsm8k"]
    if "jcommonsenseqa" in results_dict:
        results_to_log["jcommonsenseqa"] = results_dict["jcommonsenseqa"]
    if "jnli" in results_dict:
        results_to_log["jnli"] = results_dict["jnli"]
    if "jmarc" in results_dict:
        results_to_log["jmarc"] = results_dict["jmarc"]

    # Update/upload to DB
    results_db = ResultsDB()
    model_entry = results_db.find(model_name)
    if model_entry is None:
        out_id = results_db.add(results_to_log)
    else:
        out_id = results_db.update(results_to_log, args.leaderboard_overwrite)
    print(f"{out_id} updated/uploaded to database.")
    print(f"Updated entry: {results_db.find(model_name)}")


def main():  # noqa: C901
    try:
        arg_dict = download_checkpoint()
        args = parse_args(arg_dict)
        args.wandb_dir = ""
        args.model = "./checkpoints/auto-download/epoch_{args.epoch}.pt"
    except:
        args = parse_args()

    if args.wandb_dir != "":
        if args.params == "":
            args.params = os.path.join(args.wandb_dir, "params.txt")
        if args.model == "":
            chkpt_dir = os.path.join(args.wandb_dir, "checkpoints", "epoch_*.pt")
            list_of_files = glob.glob(chkpt_dir)
            latest_file = max(list_of_files, key=os.path.getctime)
            args.model = latest_file
    
    assert args.params != "", "Must provide params file or a wandb directory."
    assert args.model != "", "Must provide checkpoint file or a wandb directory."

    model = get_generator(args.model, args.params)
    model.eval()

    transformers.logging.set_verbosity_error()
    datasets.logging.set_verbosity_error()

    task_names = process_task_names(args.tasks, ALL_TASKS)

    accelerator = Accelerator()
    main_process_print(f"Selected Tasks: {task_names}", accelerator)

    tokenizer = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")

    tokenizer.pad_token = tokenizer.eos_token
    evaluator = Evaluator(accelerator, model, tokenizer, args)
    run_generation(args, task_names, accelerator, evaluator)

    if args.generation_only:
        return

    if accelerator.is_main_process:
        results = {}
        for task in task_names:
            results[task] = evaluator.evaluate(
                task, gens_and_refs[task][0], gens_and_refs[task][1]
            )
        results = aggregate_results(args, results)
        results["config"] = {
            "model": args.model,
            "lora_weights": None,
            "precision": args.precision,
            "do_sample": args.do_sample,
            "temperature": args.temperature,
            "n_samples": args.n_samples,
        }
        dumped = json.dumps(results, indent=2)
        print(dumped)

        with open(f"{args.save_dir}/evaluation_results.json", "a") as f:
            f.write(dumped + "\n")
        if args.leaderboard_upload:
            score_upload(args, dumped)


if __name__ == "__main__":
    main()
    # args = parse_args()
    # with open("results/evaluation_results.json", "r") as f:
    #     results = json.load(f)
    #     score_upload(args, json.dumps(results))
