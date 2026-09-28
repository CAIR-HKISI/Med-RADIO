#!/bin/bash

# 快速处理 llava_med 和 ROCOV2 - 直接使用 find 命令

set -e

cd "$(dirname "$0")"

# echo "=========================================="
# echo "Fast Processing llava_med and ROCOV2"
# echo "=========================================="

# # ============================================
# # 1. 处理 llava_med
# # ============================================
# echo ""
# echo "========== Processing llava_med =========="

# # 步骤1: 使用已有的图片列表
# echo "Step 1: Using existing image list from llava_med..."
# LLAVA_LIST="/path/to/data_prep/file_lists/llava_med_list.txt"

# if [ ! -f "$LLAVA_LIST" ]; then
#     echo "Error: List file not found: $LLAVA_LIST"
#     exit 1
# fi

# echo "✓ llava_med list found!"
# echo "Total images: $(wc -l < $LLAVA_LIST)"

# # 步骤2: 划分train/val
# echo ""
# echo "Step 2: Splitting llava_med train/val..."
# python split_train_val.py \
#     --input_file $LLAVA_LIST \
#     --output_dir /path/to/data_prep/file_lists/split/multimodal/llava_med/ \
#     --val_ratio 0.05 \
#     --seed 42

# # 步骤3: 创建train shards
# echo ""
# echo "Step 3: Creating llava_med train shards..."
# python makeshards.py \
#     --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_train.txt \
#     --splits train \
#     --maxsize 1e9 \
#     --maxcount 100000 \
#     --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

# # 步骤4: 创建val shards
# echo ""
# echo "Step 4: Creating llava_med val shards..."
# python makeshards.py \
#     --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_val.txt \
#     --splits val \
#     --maxsize 1e9 \
#     --maxcount 100000 \
#     --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

# echo ""
# echo "✓ llava_med completed!"

# ============================================
# 2. 处理 ROCOV2
# ============================================
echo ""
echo "========== Processing ROCOV2 =========="

# 步骤1: 使用已有的图片列表
echo "Step 1: Using existing image list from ROCOV2..."
ROCO_LIST="/path/to/data_prep/file_lists/ROCOV2_list.txt"

if [ ! -f "$ROCO_LIST" ]; then
    echo "Error: List file not found: $ROCO_LIST"
    exit 1
fi

echo "✓ ROCOV2 list found!"
echo "Total images: $(wc -l < $ROCO_LIST)"

# 步骤2: 划分train/val
echo ""
echo "Step 2: Splitting ROCOV2 train/val..."
python split_train_val.py \
    --input_file $ROCO_LIST \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ \
    --val_ratio 0.05 \
    --seed 42

# 步骤3: 创建train shards
echo ""
echo "Step 3: Creating ROCOV2 train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ROCOV2_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2
# 步骤4: 创建val shards
echo ""
echo "Step 4: Creating ROCOV2 val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ROCOV2_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2
echo ""
echo "✓ ROCOV2 completed!"

echo ""
echo "=========================================="
echo "✓ All datasets processed successfully!"
echo "=========================================="
