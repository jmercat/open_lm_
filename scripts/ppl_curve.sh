# TORCH_DISTRIBUTED_DEBUG="DETAIL" torchrun --nproc-per-node 3 -m scripts/ppl_eval.py \
CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 python scripts/ppl_eval.py \
 --model llama2_7b_linear \
 --dataset-manifest s3://tri-ml-datasets/openlm/dcnlp/datasets/c4_eval_llama-2-7b-hf/manifest.jsonl \
 --train-num-samples 30_000_000 \
 --precision "fp32" \
 --workers 1 \
 --global-batch-size 4 \
 --log-every-n-steps 100 \
 --grad-clip-norm 1 \
 --data-key json.gz \
 --lr 3e-4 \
 --accum-freq 1 \
 --epochs 1 \
 --report-to wandb \
 --wandb-project-name open_lm \
 --name open_lm_ex_$RANDOM \
 --resume latest \
 --logs logs \
 --z-loss-coefficient 1e-4 \
 --pretrained checkpoints/llama2_7b_supra.pt \



 




    