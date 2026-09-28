#!/bin/bash
#SBATCH -p a100
#SBATCH -J ls-enh-train
#SBATCH --nodes=2             
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -o train_multi.log

export OMP_NUM_THREADS=8

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
master_port=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
node_num=${SLURM_JOB_NUM_NODES}
node_rank=${SLURM_PROCID}
gpu_per_node=1

echo node_num: $node_num
echo node_rank: $node_rank
echo master_addr: $master_addr
echo master_port: $master_port

export LAUNCHER="accelerate launch \
	--multi-gpu \
	--num_machines $node_num \
	--machine_rank $node_rank
	--num_processes $((node_num * gpu_per_node)) \
	--rdzv_backend c10d \
	--main_process_ip $master_addr \
	--main_process_port $master_port \
	--dynamo_backend no \
	--mixed_precision bf16 \
	--fp8_backend te \
	--fp8_format HYBRID \
	--fp8_amax_compute_algo max \
	--fp8_amax_history_len 32 \
	"

export SCRIPT="train.py --size 336 --arch lingshu_patch14_336 --train_micro_batch_size_per_gpu 48 --epochs 10"

export CMD="$LAUNCHER $SCRIPT"
srun $CMD

echo "Done"

