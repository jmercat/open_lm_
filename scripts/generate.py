"""Script to generate text from a trained model using HuggingFace wrappers."""

import argparse
import builtins as __builtin__

import torch

from composer.utils import dist, get_device
from open_lm.utils.transformers.hf_model import OpenLMforCausalLM
from open_lm.utils.transformers.hf_config import OpenLMConfig
from open_lm.utils.llm_foundry_wrapper import SimpleComposerOpenLMCausalLM
from open_lm.params import add_model_args, create_params
from transformers import GPTNeoXTokenizerFast, LlamaTokenizerFast
import timeit
import wikipedia


builtin_print = __builtin__.print


@torch.inference_mode()
def run_model(open_lm: OpenLMforCausalLM, tokenizer, args, use_cache=None):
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
        content_tokenized["input_ids"] = content_tokenized["input_ids"][random_index : random_index + chunk_len]
        content_tokenized["input_ids"] = content_tokenized["input_ids"][random_index : random_index + chunk_len]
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
    parser.add_argument("--model", type=str, default="open_lm_1b", help="Name of the model to use")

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
        # Remove attention bias if it exists.
        # It is just a trick to make the model causal and not actually a learned parameter
        for k in list(state_dict.keys()):
            if k.endswith("attention.bias"):
                del state_dict[k]
        open_lm.model.load_state_dict(state_dict)
    open_lm.model.eval()

    num_gen = 1
    gen_time = timeit.timeit(lambda: run_model(open_lm, tokenizer, args), number=num_gen)
    gen_time = timeit.timeit(lambda: run_model(open_lm, tokenizer, args), number=num_gen)
    print(f"Average time per generation: {gen_time / num_gen}")

    context_len = [
        # 128,
        # 256,
        512,
        1024,
        1536,
    ]  # , 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    gen_len = [
        # 128,
        # 256,
        512,
        1024,
        1536,
    ]  # , 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632]
    test_generate_speed(open_lm, tokenizer, args, context_len, gen_len, num_repeat=1)


def test_generate_speed(model, tokenizer, args, context_len, gen_len, num_repeat=10):
    compute_times_with_cache = []
    compute_times_without_cache = []
    context_lengthes = []
    gen_lengthes = []
    for cont_len in context_len:
        for g_len in gen_len:
            if cont_len + g_len > model.model.seq_len:
                continue
            args.input_text = "random"
            args.chunk_len = cont_len
            args.max_gen_len = g_len
            args.use_cache = True
            gen_time_with_cache = timeit.timeit(lambda: run_model(model, tokenizer, args), number=num_repeat)
            args.use_cache = False
            gen_time_without_cache = timeit.timeit(lambda: run_model(model, tokenizer, args), number=num_repeat)
            compute_times_with_cache.append(gen_time_with_cache / num_repeat)
            compute_times_without_cache.append(gen_time_without_cache / num_repeat)
            context_lengthes.append(cont_len)
            gen_lengthes.append(g_len)
            time_gain = (gen_time_without_cache - gen_time_with_cache) / gen_time_without_cache * 100
            print(
                f"{cont_len:<14} | {g_len:<17} | {compute_times_with_cache[-1]:<20} | {compute_times_without_cache[-1]:<20} | {time_gain:<20.2f}"
            )
    # Print the results in a nice table
    print("Context length | Generation length | Time with cache | Time without cache | Time gain (%)")
    print("--------------------------------------------------------------------------------------------")
    for c_time_with_cache, c_time_without_cache, cont_len, g_len in zip(
        compute_times_with_cache, compute_times_without_cache, context_lengthes, gen_lengthes
    ):
        time_gain = (c_time_without_cache - c_time_with_cache) / c_time_without_cache * 100
        print(
            f"{cont_len:<14} | {g_len:<17} | {c_time_with_cache:<16.4f} | {c_time_without_cache:<19.4f} | {time_gain:<15.2f}"
        )
    print("--------------------------------------------------------------------------------------------")


if __name__ == "__main__":
    main()
