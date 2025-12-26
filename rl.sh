#!/bin/bash
set -e

export NCCL_IB_DISABLE=1

for category in "Industrial_and_Scientific"; do
    train_file=$(ls -f ./data/Amazon18/train/${category}*.csv)
    eval_file=$(ls -f ./data/Amazon18/valid/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon18/info/${category}*.txt)

    CUDA_VISIBLE_DEVICES=1,2,3 HF_ENDPOINT=https://hf-mirror.com accelerate launch \
                                    --config_file ./config/zero2_opt.yaml \
                                    --num_processes 3 --main_process_port 29503 \
                                    rl.py \
                        --model_path /mnt/disk1/wangjiahao/rec/outputdir/Qwen/Qwen2.5-1.5B-Instruct/checkpoint-3054 \
                        --train_batch_size 64  \
                        --eval_batch_size 64 \
                        --num_train_epochs 2 \
                        --gradient_accumulation_steps 2 \
                        --train_file ${train_file} \
                        --eval_file ${eval_file} \
                        --info_file ${info_file} \
                        --category ${category} \
                        --sample_train True \
                        --eval_step 0.0999 \
                        --reward_type ranking \
                        --num_generations 16 \
                        --mask_all_zero False \
                        --dynamic_sampling False \
                        --sync_ref_model True \
                        --beam_search True \
                        --test_during_training False \
                        --temperature 1.0 \
                        --learning_rate 1e-5 \
                        --add_gt False \
                        --beta 1e-3 \
                        --dapo False \
                        --output_dir /mnt/disk1/wangjiahao/rec/outputdir/Qwen/Qwen2.5-1.5B-Instruct-rl \
                        --wandb_run_name wandb_name \
                        --sid_index_path ./data/Amazon18/Industrial_and_Scientific/Industrial_and_Scientific.index.json \
                        --item_meta_path ./data/Amazon18/Industrial_and_Scientific/Industrial_and_Scientific.item.json \
                        --logging_dir /mnt/disk1/wangjiahao/rec/outputdir/logs

done
