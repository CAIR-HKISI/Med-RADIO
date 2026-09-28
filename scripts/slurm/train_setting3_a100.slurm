#!/bin/bash
#SBATCH -p a100
#SBATCH -J train-setting3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:2
#SBATCH --time=48:00:00
#SBATCH -o logs/train_setting3_a100_%j.log

# Create logs directory if not exists
mkdir -p logs

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate med_encoder

export OMP_NUM_THREADS=16

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
master_port=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
node_num=${SLURM_JOB_NUM_NODES}
node_rank=${SLURM_PROCID}
gpu_per_node=2

echo "=== Training Setting 3: Joint Teachers on A100 ==="
echo node_num: $node_num
echo node_rank: $node_rank
echo master_addr: $master_addr
echo master_port: $master_port
echo gpu_per_node: $gpu_per_node

export LAUNCHER="accelerate launch \
	--num_processes 2 \
	--num_machines 1 \
	--multi_gpu \
	--dynamo_backend no \
	--mixed_precision bf16 \
	"

# A100 80GB: 2 GPUs, batch_size=256 per GPU = 512 total batch size
# Increased batch size to better utilize A100 80GB VRAM (was only using 16%)
export SCRIPT="train.py --size 224 --arch setting3_multi_medical --train_micro_batch_size_per_gpu 256 --epochs 100"

export CMD="$LAUNCHER $SCRIPT"
$CMD

echo "Training Done"
