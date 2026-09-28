#!/bin/bash
#SBATCH -p a30
#SBATCH -J dcae-lincls
#SBATCH --nodes=1             
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:4
#SBATCH -o train_lincls.log

hostname
nvidia-smi

export OMP_NUM_THREADS=8

accelerate launch \
	--multi-gpu \
	--num_machines 1 \
	--num_processes 4 \
	--dynamo_backend no \
	--mixed_precision no \
 	train_lincls.py -a 256d8x8x2048r50p2 -b 512 --workers 8 --blr 0.1 \
	--pretrained ./imagenet_256d8x8x2048r50p2/model.ckpt 

#accelerate launch \
#	--multi-gpu \
#	--num_machines 1 \
#	--num_processes 4 \
#	--dynamo_backend no \
#	--mixed_precision bf16 \
# 	train_lincls.py -a 224d14x14x768maebp2 -b 512 --size 224 --workers 8 --blr 0.1 \
#	--pretrained /public/models/mae/mae_pretrain_vit_base.pth 

