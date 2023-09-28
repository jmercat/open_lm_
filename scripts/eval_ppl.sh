# torchrun --nproc-per-node 3 -m scripts.eval \
for i in {10..10}
do
    echo "Running epoch $i"
    python scripts/eval_ppl.py \
    --wandb-id tri/lm1/achal-dave-openlm-2023-09-07-22-21-15-121-vglany-algo-1 \
    --epoch $i \
    --val-data ./data/shard_00000000.tar \
    --workers 2 \
    --dataset-resampled False \
    --precision amp_bfloat16 \
    --batch-size 8 \
    --data-key json \
    --attention-dropout 0.0 \
    --epochs 1 \
    --train-num-samples 1000 \
    --name open_lm_ex_$RANDOM 
done

# cd eval
# torchrun --nproc_per_node 3 eval_openlm_ckpt.py --checkpoint ../checkpoints/auto-download/epoch_1.pt --model-config ../open_lm/model_configs/downloaded_config.json --eval-yaml in_memory_hf_eval.yaml
# echo "Finished epoch $i"
  