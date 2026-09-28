#!/bin/bash
#SBATCH -p a30
#SBATCH -J dcae-lincls
#SBATCH --nodes=1             
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -o test_lincls.log

hostname
nvidia-smi

export OMP_NUM_THREADS=8

accelerate launch \
	--num_machines 1 \
	--num_processes 1 \
	--dynamo_backend no \
	--mixed_precision no \
 	train_lincls.py -a 256d8x8x2048r50p2 -b 500 --workers 8 --lr 0.1 \
	--pretrained ./imagenet_256d8x8x2048r50p2/model.ckpt --resume model_best.pth.tar --evaluate

#accelerate launch \
#	--num_machines 1 \
#	--num_processes 1 \
#	--dynamo_backend no \
#	--mixed_precision bf16 \
#  	train_lincls.py -a 224d14x14x768maebp2 -b 500 --size 224 --workers 8 --blr 0.1 \
#  	--pretrained /public/models/mae/mae_pretrain_vit_base.pth --resume checkpoint.pth.tar --evaluate

