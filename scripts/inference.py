# Thanks to Gabriel for this code.
import argparse
import yaml
from yaml import Loader
from dataclasses import dataclass
from typing import List
import os

import torch
from transformers import GPTNeoXTokenizerFast, LlamaTokenizerFast, AutoTokenizer

from open_lm.model import Transformer, create_model
import glob


class Generator:
    def __init__(self, model: Transformer):
        self.model = model
        # self.tokenizer = GPTNeoXTokenizerFast.from_pretrained("EleutherAI/gpt-neox-20b")
        # self.tokenizer = LlamaTokenizerFast.from_pretrained("hf-internal-testing/llama-tokenizer")
        path = "/media/jeanmercat/471dbe07-0fd5-429a-b5d9-63c4eb5824b4/Code/Megatron-DeepSpeed/checkpoints/llama2/llama-2-7b-hf/"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        breakpoint()
        self.pad_token_id = self.tokenizer.pad_token_id
        self.seq_len = 4096

    @torch.inference_mode()
    def generate(
        self,
        prompts: List[str] = None,
        input_ids: torch.LongTensor = None,
        num_return_sequences: int = 1,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_new_tokens: int = 20,
        top_k: int = 0,
        return_str: bool = False,
        **kwargs,
    ) -> List[str]:
        assert top_k <= 1, "top_k > 1 not supported"

        if input_ids is None:
            assert input_ids is None, "Must provide input_ids or prompts but not both."
            prompt_tokens = [self.tokenizer.encode(x) for x in prompts]
        else:
            assert prompts is None, "Must provide input_ids or prompts but not both."
            prompt_tokens = input_ids

        bsz = len(prompt_tokens)

        min_prompt_size = min([len(t) for t in prompt_tokens])
        max_prompt_size = max([len(t) for t in prompt_tokens])

        total_len = min(self.seq_len, max_new_tokens + max_prompt_size)

        tokens = torch.full((bsz, total_len), self.pad_token_id).cuda().long()
        for k, t in enumerate(prompt_tokens):
            tokens[k, : len(t)] = torch.tensor(t).long()
        input_text_mask = tokens != self.pad_token_id
        start_pos = min_prompt_size
        prev_pos = 0
        for cur_pos in range(start_pos, total_len):
            last_logits = self.model(tokens[:, prev_pos:cur_pos].clone())[0][:, -1, :]
            if do_sample and temperature > 0:
                probs = torch.softmax(last_logits / temperature, dim=-1)
                next_token = sample_top_p(probs, top_p)
            else:
                next_token = torch.argmax(last_logits, dim=-1)
            next_token = next_token.reshape(-1)
            # only replace token if prompt has already been generated
            next_token = torch.where(
                input_text_mask[:, cur_pos], tokens[:, cur_pos], next_token
            )
            tokens[:, cur_pos] = next_token

            # TODO: enable caching again for inference
            # prev_pos = cur_pos

        if return_str:
            decoded = []
            for i, t in enumerate(tokens.tolist()):
                t = t[: len(prompt_tokens[i]) + max_new_tokens]
                decoded_i = self.tokenizer.decode(t)

                decoded = []
                for t in decoded_i:
                    decoded.append(t)
            return decoded
        else:
            return tokens

    def eval(self):
        return self

    def cuda(self):
        self.model.cuda()
        return self

    def cpu(self):
        self.model.cpu()
        return self

    def to(self, device):
        self.model.to(device)
        return self


def sample_top_p(probs, p):
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    next_token = torch.multinomial(probs_sort, num_samples=1)
    next_token = torch.gather(probs_idx, -1, next_token)
    return next_token

class ModelArgs:
    def __init__(self, path: str):
        with open(path, "r") as f:
            params = yaml.load(f, Loader=Loader)
        for k, v in params.items():
            setattr(self, k, v)  

def get_generator(checkpoint: str, params: str):
    print(f"Loading checkpoint {checkpoint} from disk")
    checkpoint = torch.load(checkpoint)
    print("Loading model into the right classes")
    open_lm = create_model(ModelArgs(params))

    state_dict = checkpoint["state_dict"]
    state_dict = {x.replace("module.", ""): y for x, y in state_dict.items()}
    open_lm.load_state_dict(state_dict)
    open_lm
    generator = Generator(open_lm)
    return generator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default="")
    parser.add_argument('--params', default="")
    parser.add_argument('--log-dir', default="")
    # parser.add_argument('--input-text', required=True)
    parser.add_argument('--max-gen-len', default=200)
    parser.add_argument('--temperature', default=0.0)
    parser.add_argument('--top-p', default=0.95)

    args = parser.parse_args()

    if args.log_dir != "":
        if args.params == "":
            args.params = os.path.join(args.log_dir, "params.txt")
        if args.checkpoint == "":
            chkpt_dir = os.path.join(args.log_dir, "checkpoints", "epoch_*.pt")
            list_of_files = glob.glob(chkpt_dir)
            latest_file = max(list_of_files, key=os.path.getctime)
            args.checkpoint = latest_file
    
    assert args.params != "", "Must provide params file or a log directory."
    assert args.checkpoint != "", "Must provide checkpoint file or a log directory."

    generator = get_generator(args.checkpoint, args.params)
    generator.eval().cuda()
    input_text = [
        """Question:
A kitchen is shown followed by various ingredients and a woman speaking to the camera. She begins showing the ingredients and putting them into a hot boiling pot and stirring around. she
a) shows off the oven and begins assembling the cookies in the oven by pushing a button on the oven.
b) continues mixing up more ingredients and then puts them all together in a bowl, serving the dish and sprinkling olive oil around it.
c) shows raising and lowering the pot until adding more water and corn syrup.
d) places an omelette onto the screen and puts it in the oven to bake.
Answer:"""
    ]
    output = generator.generate(input_text, do_sample=False, max_gen_len=int(args.max_gen_len), top_p=float(args.top_p), temperature=float(args.temperature), return_str=True)
    print("".join(output))


if __name__ == '__main__':
    main()
