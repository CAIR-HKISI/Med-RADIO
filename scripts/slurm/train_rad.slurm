#!/bin/bash
#SBATCH -p a100
#SBATCH -J setting3-joint
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=5G
#SBATCH --gres=gpu:2
#SBATCH -o train_setting3.log

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate med_encoder

export OMP_NUM_THREADS=12

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
master_port=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
node_num=${SLURM_JOB_NUM_NODES}
node_rank=${SLURM_PROCID}
gpu_per_node=2

echo node_num: $node_num
echo node_rank: $node_rank
echo master_addr: $master_addr
echo master_port: $master_port

export LAUNCHER="accelerate launch \
	--multi-gpu \
	--num_machines $node_num \
	--machine_rank $node_rank \
	--num_processes $((node_num * gpu_per_node)) \
	--rdzv_backend c10d \
	--main_process_ip $master_addr \
	--main_process_port $master_port \
	--dynamo_backend no \
	--mixed_precision bf16 \
	"

# Setting 3: Joint distillation with DinoV2 + DenseNet121 + ResNet50
# Total: 8 GPUs (4 nodes x 2 GPUs), global batch size = 8 x 128 = 1024
export SCRIPT="train.py --size 224 --arch setting3_multi_medical --train_micro_batch_size_per_gpu 128 --epochs 100"

export CMD="$LAUNCHER $SCRIPT"
srun $CMD

echo "Done"
