import argparse
import json
import time
import sys
from typing import List
import builtins as __builtin__

import torch
from composer.loggers import InMemoryLogger, LoggerDestination
from composer.trainer import Trainer
from composer.utils import dist, get_device, reproducibility
from omegaconf import OmegaConf as om
from open_lm.utils.transformers.hf_model import OpenLMforCausalLM
from open_lm.utils.transformers.hf_config import OpenLMConfig
from open_lm.utils.llm_foundry_wrapper import SimpleComposerOpenLMCausalLM
from transformers import LlamaTokenizer

from llmfoundry.utils.builders import build_icl_evaluators, build_logger
from open_lm.model import Params
from open_lm.norms import get_norm_class


builtin_print = __builtin__.print


def setup_for_distributed(is_master):
    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def evaluate(model, tokenizer, cfg):
    cfg.dist_timeout = cfg.get('dist_timeout', 600.0)

    reproducibility.seed_all(cfg.seed)
    dist.initialize_dist(get_device(None), timeout=cfg.dist_timeout)
    setup_for_distributed(dist.get_global_rank() == 0)

    composer_model = SimpleComposerOpenLMCausalLM(model, tokenizer)

    evaluators, logger_keys = build_icl_evaluators(cfg.icl_tasks, tokenizer,
                                                   cfg.max_seq_len,
                                                   cfg.device_eval_batch_size)

    in_memory_logger = InMemoryLogger()  # track metrics in the in_memory_logger
    loggers: List[LoggerDestination] = [
        build_logger(name, logger_cfg)
        for name, logger_cfg in (cfg.get('loggers') or {}).items()
    ]
    loggers.append(in_memory_logger)

    fsdp_config = cfg.get('fsdp_config', None)
    fsdp_config = om.to_container(
        fsdp_config, resolve=True) if fsdp_config is not None else None

    load_path = cfg.get('load_path', None)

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

    print(f'Ran eval in: {b-a} seconds')

    for key in logger_keys:
        if key in in_memory_logger.data:
            result = in_memory_logger.data[key][0][1].item()
            print(f'{key}: {result}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint')
    parser.add_argument('--model-config')
    parser.add_argument('--eval-yaml')
    args = parser.parse_args()
    with open(args.eval_yaml) as f:
        eval_cfg = om.load(f)

    print(f"Loading checkpoint {args.checkpoint} from disk")
    checkpoint = torch.load(args.checkpoint)
    with open(args.model_config, 'r') as f:
        model_cfg = json.load(f)

    

    print("Loading model into the right classes")
    params = Params()
    for att in params.__dict__.keys():
        if att in model_cfg:
            setattr(params, att, model_cfg[att])
        elif att == "dim":
            setattr(params, att, model_cfg["hidden_dim"])
        elif att == "apply_qk_norm":
            setattr(params, att, model_cfg["qk_norm"])
        elif att == "norm_type":
            setattr(params, att, get_norm_class(model_cfg["model_norm"]))
        else:
            print(f"Warning: {att} not in model config")
    open_lm = OpenLMforCausalLM(OpenLMConfig(params))
    tokenizer = LlamaTokenizer.from_pretrained("/media/jeanmercat/471dbe07-0fd5-429a-b5d9-63c4eb5824b4/Code/Megatron-DeepSpeed/checkpoints/llama2/llama-2-7b")

    state_dict = checkpoint["state_dict"]
    state_dict = {x.replace("module.", ""): y for x, y in state_dict.items()}
    open_lm.model.load_state_dict(state_dict, strict=False)
    open_lm.model.eval()

    evaluate(open_lm, tokenizer, eval_cfg)


if __name__ == '__main__':
    main()
