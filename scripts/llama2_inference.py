from transformers import AutoTokenizer
import transformers
import torch

model = "/media/jeanmercat/471dbe07-0fd5-429a-b5d9-63c4eb5824b4/Code/Megatron-DeepSpeed/checkpoints/llama2/llama-2-7b-hf/"

tokenizer = AutoTokenizer.from_pretrained(model)
pipeline = transformers.pipeline(
    "text-generation",
    model=model,
    torch_dtype=torch.float16,
    device_map="auto",
)

sequences = pipeline(
    """Question:
A kitchen is shown followed by various ingredients and a woman speaking to the camera. She begins showing the ingredients and putting them into a hot boiling pot and stirring around. she
a) shows off the oven and begins assembling the cookies in the oven by pushing a button on the oven.
b) continues mixing up more ingredients and then puts them all together in a bowl, serving the dish and sprinkling olive oil around it.
c) shows raising and lowering the pot until adding more water and corn syrup.
d) places an omelette onto the screen and puts it in the oven to bake.
Answer:""",
    do_sample=False,
    top_p=0.95,
    num_return_sequences=1,
    eos_token_id=tokenizer.eos_token_id,
    max_length=200,
    temperature=0.0,
)
for seq in sequences:
    print(f"Result: {seq['generated_text']}")