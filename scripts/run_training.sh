# #!/bin/bash

# # 设置HOME（解决日志警告）
# export HOME=/path/to/workspace

# # 加载CANN环境
# source /path/to/Ascend/ascend-toolkit/set_env.sh

# # 创建日志目录
# mkdir -p /path/to/ascend/log

# # 设置日志级别（减少输出）
# export ASCEND_GLOBAL_LOG_LEVEL=3
# export ASCEND_SLOG_PRINT_TO_STDOUT=0

# # 进入项目目录
# cd /path/to/Med_RADIO || exit 1
# echo "当前目录: $(pwd)"

# # 检查配置文件是否存在
# if [ ! -f "configs/experiment/setting2_medical_only_uinmed_2.yaml" ]; then
#     echo "错误: 配置文件不存在!"
#     echo "查找配置文件..."cd 
#     find . -name "setting2_medical_only_uinmed_2.yaml" 2>/dev/null
#     exit 1
# fi

# # 屏蔽卡1，使用卡0,2,3,4,5,6,7
# export ASCEND_VISIBLE_DEVICES=4,5,6,7

# echo "使用NPU卡: $ASCEND_VISIBLE_DEVICES"

# # 验证可用卡数（应该是7）
# python -c "import torch; import torch_npu; print(f'可用NPU数量: {torch.npu.device_count()}')"

# # 运行训练
# echo "开始训练..."
# accelerate launch --multi_gpu --num_processes 4 \
#     --gpu_ids 4,5,6,7 \
#     scripts/train_v1.py \
#     --config configs/experiment/setting2_medical_only_uinmed_2.yaml


#!/bin/bash

# 设置HOME（解决日志警告）
export HOME=/path/to/workspace

# 加载CANN环境
source /path/to/Ascend/ascend-toolkit/set_env.sh

# 创建日志目录
mkdir -p /path/to/ascend/log

# 设置日志级别（减少输出）
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0

# 进入项目目录
cd /path/to/Med_RADIO || exit 1
echo "当前目录: $(pwd)"

# 检查配置文件是否存在
if [ ! -f "configs/experiment/setting2_balance_exp1_uniform.yaml" ]; then
    echo "错误: 配置文件不存在!"
    echo "查找配置文件..."
    find . -name "setting2_balance_exp1_uniform.yaml" 2>/dev/null
    exit 1
fi

# 使用全部8张NPU卡
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 # 注意：卡2被占用，已排除
echo "使用NPU卡: $ASCEND_VISIBLE_DEVICES"

# 验证可用卡数（应该是8）
python -c "import torch; import torch_npu; print(f'可用NPU数量: {torch.npu.device_count()}')"

# 运行训练
echo "开始训练..."

# ===== 实验1: Uniform 静态权重 =====
# accelerate launch --multi_gpu --num_processes 8 \
#     --gpu_ids 0,1,2,3,4,5,6,7 \
#     scripts/train_v1.py \
#     --config configs/experiment/setting2_balance_exp1_uniform.yaml \
#     --mixed-precision bf16 \
#     --num-workers 8

# ===== 实验2: Uncertainty 动态权重（从 epoch_000 恢复） =====
# accelerate launch --multi_gpu --num_processes 8 \
#     --gpu_ids 0,1,2,3,4,5,6,7 \
#     scripts/train_v1.py \
#     --config configs/experiment/setting2_balance_exp2_uncertainty.yaml \
#     --resume experiments/setting2_balance_exp2_uncertainty_20260505_135926/checkpoints/epoch_000.pt \
#     --mixed-precision bf16 \
#     --num-workers 8

# ===== 实验3: AdaLoss 动态权重（注释掉，实验1完成后切换） ===== # 2被占了，可恶
# accelerate launch --multi_gpu --num_processes 8 \
#     --gpu_ids 0,1,2,3,4,5,6,7 \
#     scripts/train_v1.py \
#     --config configs/experiment/setting2_balance_exp3_adaloss.yaml \
#     --resume experiments/setting2_balance_exp3_adaloss_20260505_135509/checkpoints/epoch_003.pt
#     --mixed-precision bf16 \
#     --num-workers 8

# ===== 实验5a: Offline 离线蒸馏（先运行预处理再启动） =====
# TORCH_DISTRIBUTED_DEBUG=DETAIL
accelerate launch --multi_gpu --num_processes 8 \
    --gpu_ids 0,1,2,3,4,5,6,7 \
    scripts/train_new_offline.py \
    --config configs/experiment/setting2_balance_exp5_offline.yaml \
    # --mixed-precision bf16 \
    --num-workers 8



# ===== 实验5b: Online 在线蒸馏对比版（沿用 uinmed_3 配置） =====
# accelerate launch --multi_gpu --num_processes 8 \
#     --gpu_ids 0,1,2,3,4,5,6,7 \
#     scripts/train_v1.py \
#     --config configs/experiment/setting2_medical_only_uinmed_3.yaml \
#     --mixed-precision bf16 \
#     --num-workers 8
