
#!/bin/bash
# TensorBoard for monitoring training experiments

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate med_encoder

# Listen on all interfaces (recommended)
# TensorBoard logs are in log_<arch> directories
tensorboard --logdir=. --host=0.0.0.0 --port=7000

# http://10.74.196.2:7000/

