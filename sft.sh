#!/bin/bash
set -e

export WANDB_DISABLED=true
export NCCL_IB_DISABLE=1        # 完全禁用 IB/RoCE

export CUDA_VISIBLE_DEVICES=2,3

# Office_Products, Industrial_and_Scientific
for category in "Industrial_and_Scientific"; do
    train_file=$(ls -f ./data/Amazon18/train/${category}*11.csv)
    eval_file=$(ls -f ./data/Amazon18/valid/${category}*11.csv)
    test_file=$(ls -f ./data/Amazon18/test/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon18/info/${category}*.txt)
    echo ${train_file} ${eval_file} ${info_file} ${test_file}
    
    torchrun --nproc_per_node 2 \
            sft.py \
            --base_model /mnt/disk1/wangjiahao/qwen-sft/models/Qwen/Qwen2.5-1.5B-Instruct \
            --batch_size 64 \
            --micro_batch_size 16 \
            --train_file ${train_file} \
            --eval_file ${eval_file} \
            --output_dir /mnt/disk1/wangjiahao/rec/outputdir/Qwen/Qwen2.5-1.5B-Instruct \
            --category ${category} \
            --train_from_scratch False \
            --seed 42 \
            --sid_index_path ./data/Amazon18/Industrial_and_Scientific/Industrial_and_Scientific.index.json \
            --item_meta_path ./data/Amazon18/Industrial_and_Scientific/Industrial_and_Scientific.item.json \
            --freeze_LLM False \
            --logging_dir '/mnt/disk1/wangjiahao/rec/outputdir/logs'
done



#--wandb_project wandb_proj \
#--wandb_run_name wandb_name \
