#!/bin/bash
#SBATCH -p a100
#SBATCH -J med-encoder
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=5G
#SBATCH --gres=gpu:2

# ============================================================================
# Unified Training Script for Medical Encoder
# 
# Usage:
#   EXPERIMENT=setting1_natural_only sbatch scripts/slurm/train_unified.slurm
#   EXPERIMENT=setting2_medical_only sbatch scripts/slurm/train_unified.slurm
#   EXPERIMENT=setting3_multi_teacher sbatch scripts/slurm/train_unified.slurm
#
# Or specify experiment in command line:
#   sbatch scripts/slurm/train_unified.slurm setting1_natural_only
# ============================================================================

# Get experiment name from argument or environment variable
EXPERIMENT=${1:-${EXPERIMENT:-setting1_natural_only}}

echo "========================================="
echo "Training Medical Encoder"
echo "Experiment: $EXPERIMENT"
echo "========================================="

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate med_encoder

export OMP_NUM_THREADS=12

# Setup distributed training
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
master_port=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
node_num=${SLURM_JOB_NUM_NODES}
node_rank=${SLURM_PROCID}
gpu_per_node=2

echo "Node number: $node_num"
echo "Node rank: $node_rank"
echo "Master address: $master_addr"
echo "Master port: $master_port"
echo "GPUs per node: $gpu_per_node"

# Setup accelerate launcher
export LAUNCHER="accelerate launch \
	--multi_gpu \
	--num_machines $node_num \
	--machine_rank $node_rank \
	--num_processes $((node_num * gpu_per_node)) \
	--rdzv_backend c10d \
	--main_process_ip $master_addr \
	--main_process_port $master_port \
	--dynamo_backend no \
	--mixed_precision bf16 \
	"

# Run training with new trainer architecture
$LAUNCHER scripts/train_new.py \
	--config configs/experiment/${EXPERIMENT}.yaml \
	--workers 12

echo "========================================="
echo "Training completed!"
echo "========================================="
