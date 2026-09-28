#!/bin/bash
#SBATCH -p a100
#SBATCH -J test-dry-run
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o logs/test_dry_run_%j.log

# Lightweight dry run test with single GPU
# Tests code flow without real data

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate med_encoder

export OMP_NUM_THREADS=8

echo "=========================================="
echo "DRY RUN TEST"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Time: $(date)"
echo "=========================================="

# Run dry run test
python scripts/test_dry_run.py \
    --config configs/experiment/setting2_medical_only.yaml \
    --epochs 2 \
    --steps 5 \
    --samples 20 \
    --batch-size 4 \
    --image-size 224

echo ""
echo "=========================================="
echo "Test completed: $(date)"
echo "=========================================="
