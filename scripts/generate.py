"""Script to generate text from a trained model using HuggingFace wrappers."""

import argparse
import json
import builtins as __builtin__

import torch

from composer.utils import dist, get_device
from open_lm.utils.transformers.hf_model import OpenLMforCausalLM
from open_lm.utils.transformers.hf_config import OpenLMConfig
from open_lm.utils.llm_foundry_wrapper import SimpleComposerOpenLMCausalLM
from open_lm.params import add_model_args, create_params
from transformers import GPTNeoXTokenizerFast, GenerationConfig
import timeit
import wikipedia


builtin_print = __builtin__.print


@torch.inference_mode()
def run_model(open_lm: OpenLMforCausalLM, tokenizer, args):
    dist.initialize_dist(get_device(None), timeout=600)
    if args.input_text == "random":
        wikipedia.set_lang("en")
        rand_page = None
        while rand_page is None:
            rand_page_title = wikipedia.random(pages=1)
            try:
                rand_page = wikipedia.page(rand_page_title)
            except:
                continue
            content = rand_page.content
            content_tokenized = tokenizer(content)
            content_len = len(content_tokenized["input_ids"])
            if content_len <= args.chunk_len:
                rand_page = None  # If the page is too short, try again
        chunk_len = args.chunk_len
        random_index = int((content_len - chunk_len) * torch.rand(1))
        content_tokenized["input_ids"] = content_tokenized["input_ids"][
            random_index : random_index + chunk_len
        ]
        content_tokenized["input_ids"] = content_tokenized["input_ids"][
            random_index : random_index + chunk_len
        ]
        input = content_tokenized
    else:
        input = tokenizer(args.input_text)
    input = {k: torch.tensor(v).unsqueeze(0).cuda() for k, v in input.items()}
    composer_model = SimpleComposerOpenLMCausalLM(open_lm, tokenizer)
    composer_model = composer_model.cuda()

    generate_args = {
        "do_sample": args.temperature > 0,
        "pad_token_id": 50282,
        "max_new_tokens": args.max_gen_len,
        "use_cache": args.use_cache,
    }
    # If these are set when temperature is 0, they will trigger a warning and be ignored
    if args.temperature > 0:
        generate_args["temperature"] = args.temperature
        generate_args["top_p"] = args.top_p

    output = composer_model.generate(
        input["input_ids"],
        **generate_args,
    )
    output = tokenizer.decode(output[0].cpu().numpy())
    print("-" * 50)
    print("\t\t Model output:")
    print("-" * 50)
    print(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--model", type=str, default="open_lm_1b", help="Name of the model to use"
    )

    parser.add_argument("--input-text", required=True)
    parser.add_argument("--max-gen-len", default=200, type=int)
    parser.add_argument("--temperature", default=0.8, type=float)
    parser.add_argument("--top-p", default=0.95, type=float)
    parser.add_argument("--use-cache", default=False, action="store_true")
    parser.add_argument("--tokenizer", default="EleutherAI/gpt-neox-20b", type=str)

    add_model_args(parser)
    args = parser.parse_args()

    print("Loading model into the right classes...")
    open_lm = OpenLMforCausalLM(OpenLMConfig(create_params(args)))

    if "gpt-neox-20b" in args.tokenizer:
        tokenizer = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")
    elif "llama" in args.tokenizer:
        tokenizer = LlamaTokenizerFast.from_pretrained(args.tokenizer)
    else:
        raise ValueError(f"Unknown tokenizer {args.tokenizer}")
    if args.checkpoint is not None:
        print("Loading checkpoint from disk...")
        checkpoint = torch.load(args.checkpoint)
        state_dict = checkpoint["state_dict"]
        state_dict = {x.replace("module.", ""): y for x, y in state_dict.items()}
        open_lm.model.load_state_dict(state_dict)
    open_lm.model.eval()

    num_gen = 1
    gen_time = timeit.timeit(
        lambda: run_model(open_lm, tokenizer, args), number=num_gen
    )
    gen_time = timeit.timeit(
        lambda: run_model(open_lm, tokenizer, args), number=num_gen
    )
    print(f"Average time per generation: {gen_time / num_gen}")

    context_len = [
        # 128,
        # 256,
        # 512,
        1024,
        # 1536,
    ]  # , 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    gen_len = [
        # 128,
        # 256,
        # 512,
        1024,
        # 1536,
    ]  # , 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    # context_len = [2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    # gen_len = [2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    test_generate_speed(open_lm, tokenizer, args, context_len, gen_len, num_repeat=1)


def test_generate_speed(model, tokenizer, args, context_len, gen_len, num_repeat=10):
    compute_times = []
    context_lengthes = []
    gen_lengthes = []
    for cont_len in context_len:
        for g_len in gen_len:
            if cont_len + g_len > model.model.seq_len:
                continue
            # try:
            args.input_texs = "random"
            args.chunk_len = cont_len
            args.max_gen_len = g_len
            gen_time = timeit.timeit(
                lambda: run_model(model, tokenizer, args), number=num_repeat
            )
            gen_time = timeit.timeit(
                lambda: run_model(model, tokenizer, args), number=num_repeat
            )
            compute_times.append(gen_time / num_repeat)
            context_lengthes.append(cont_len)
            gen_lengthes.append(g_len)
            print(
                f"Average time per generation: {gen_time / num_repeat}, (context_len, gen_len) = ({cont_len}, {g_len})"
            )
            # except Exception as e:
            #     compute_times.append("Failed")
            #     context_lengthes.append(cont_len)
            #     gen_lengthes.append(g_len)
            #     print(f"Failed to generate with context_len = {cont_len}, gen_len = {g_len}")
            #     print(e)

    # Print the results in a nice table
    print("Context length | Generation length | Time per generation")
    print("--------------------------------------------------------")
    for c_time, cont_len, g_len in zip(compute_times, context_lengthes, gen_lengthes):
        print(f"{cont_len:<14} | {g_len:<17} | {c_time:<20}")
    print("--------------------------------------------------------")


if __name__ == "__main__":
    main()
