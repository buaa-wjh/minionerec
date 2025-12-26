CUDA_VISIBLE_DEVICES=3 python rqvae.py \
      --data_path ../data/Amazon18/Industrial_and_Scientific/Industrial_and_Scientific.emb-qwen-td.npy \
      --ckpt_dir /mnt/disk1/wangjiahao/rec/rq-vae \
      --lr 1e-3 \
      --epochs 10000 \
      --batch_size 2048 \
      --eval_step 50
