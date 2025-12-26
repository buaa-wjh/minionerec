#!/bin/bash
set -e

export WANDB_DISABLED=true

CUDA_VISIBLE_DEVICES=1,2,3 accelerate launch --num_processes 3 amazon_text2emb.py \
    --dataset Industrial_and_Scientific \
    --root ../../data/Amazon18/Industrial_and_Scientific \
    --plm_checkpoint /mnt/disk1/wangjiahao/qwen-sft/models/Qwen/Qwen3-Embedding-4B \
    --batch_size 64


# CUDA_VISIBLE_DEVICES=1,2,3 accelerate launch --num_processes 3 amazon_text2emb.py \
    # --dataset Office_Products \
    # --root ../../data/Amazon18/train/Office_Products \
    # --plm_checkpoint /mnt/disk1/wangjiahao/qwen-sft/models/Qwen/Qwen3-Embedding-4B \
    # --batch_size 64
