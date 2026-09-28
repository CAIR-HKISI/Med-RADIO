#!/bin/bash
#SBATCH -p a100
#SBATCH -J ls-enh-train
#SBATCH --nodes=1             
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:4
#SBATCH -o train.log

hostname
nvidia-smi

export OMP_NUM_THREADS=8

accelerate launch \
	--multi-gpu \
	--num_machines 1 \
	--num_processes 4 \
	--main_process_port 29600 \
	--dynamo_backend no \
	--mixed_precision bf16 \
	--fp8_backend te \
	--fp8_format HYBRID \
	--fp8_amax_compute_algo max \
	--fp8_amax_history_len 32 \
	train.py --size 336 --arch lingshu_patch14_336 --train_micro_batch_size_per_gpu 48 --epochs 10 #--resume

