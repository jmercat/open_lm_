# torchrun --nproc-per-node 3 -m open_lm.main \
CUDA_LAUNCH_BLOCKING=1 python open_lm/main.py \
 --model open_lm_11m \
 --train-data "openlm_mix_tri_s3" \
 --train-data-mix-weights "0.725::0.275" \
 --train-num-samples 10000000 \
 --workers 2 \
 --precision fp8 \
 --batch-size 64 \
 --grad-checkpointing True \
 --log-every-n-steps 100 \
 --grad-clip-norm 1 \
 --data-key json \
 --lr 3e-4 \
 --accum-freq 2 \
 --attention-dropout 0.1 \
 --torchcompile False \
 --fsdp True \
 --fsdp-amp True \
 --warmup 10 \
 --wd 0.1 \
 --beta2 0.98 \
 --epochs 10 \
 --report-to wandb \
 --wandb-project-name open_lm \
 --name open_lm_ex_$RANDOM \
 --resume latest \
 --logs logs \
#  --seq-scheduler batch \
#  --min-seq-len 16 
