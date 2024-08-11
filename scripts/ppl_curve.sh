# TORCH_DISTRIBUTED_DEBUG="DETAIL" torchrun --nproc-per-node 3 -m scripts/ppl_eval.py \
#  --model llama2_7b_linear \
sources=(
  # "stabilityai/stablelm-2-1_6b"
  # "state-spaces/mamba-1.4b"
  # "google/gemma-2b"
  # "mistralai/Mistral-7B-v0.1"
  "meta-llama/Llama-2-7b-hf"
  # "google/gemma-7b"
)
#   "stabilityai/stablelm-3b-4e1t"
#   "state-spaces/mamba-2.8b"
#   "recursal/EagleX_1-7T_pth"
#   "mistralai/Mistral-7B-v0.1"
#   "TRI-ML/mamba-7b-rw"
# )

data_manifests=(
  "s3://tri-ml-datasets/openlm/dcnlp/datasets/c4_eval_mistral/manifest.jsonl"
  "s3://tri-ml-datasets/openlm/dcnlp/datasets/c4_eval_llama-2-7b-hf/manifest.jsonl"
  "s3://tri-ml-datasets/openlm/dcnlp/datasets/c4_eval/manifest.jsonl"
)

for source in "${sources[@]}" ; do
    CUDA_VISIBLE_DEVICES=2 python scripts/ppl_eval.py \
    --hf-model $source \
    --hf-seq-len 2048 \
    --dataset-manifest s3://tri-ml-datasets/openlm/dcnlp/datasets/c4_eval_llama-2-7b-hf/manifest.jsonl \
    --train-num-samples 10_000_000 \
    --precision "amp_bfloat16" \
    --workers 4 \
    --global-batch-size 8 \
    --log-every-n-steps 100 \
    --grad-clip-norm 1 \
    --data-key json.gz \
    --lr 3e-4 \
    --accum-freq 1 \
    --epochs 1 \
    --report-to wandb \
    --wandb-project-name open_lm \
    --name open_lm_ex_$source_$RANDOM \
    --resume latest \
    --logs logs \
    --z-loss-coefficient 1e-4 \
    --ignore-parse-errors \
    # --pretrained checkpoints/llama2_7b_supra.pt \
done


 




    