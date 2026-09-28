#!/bin/bash

# 使用已有的list文件直接处理 llava_med 和 ROCOV2

set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "Processing llava_med and ROCOV2"
echo "Using existing list files"
echo "=========================================="

# ============================================
# 1. 处理 llava_med
# ============================================
echo ""
echo "========== Processing llava_med =========="

LLAVA_LIST="/path/to/data_prep/file_lists/llava_med_list.txt"
echo "Using existing list: $LLAVA_LIST"
echo "Total images: $(wc -l < $LLAVA_LIST)"

# 步骤1: 划分train/val
echo ""
echo "Step 1: Splitting llava_med train/val..."
python split_train_val.py \
    --input_file $LLAVA_LIST \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/llava_med/ \
    --val_ratio 0.05 \
    --seed 42

if [ $? -ne 0 ]; then
    echo "Error: Failed to split llava_med train/val"
    exit 1
fi

# 步骤2: 创建train shards
echo ""
echo "Step 2: Creating llava_med train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

if [ $? -ne 0 ]; then
    echo "Error: Failed to create llava_med train shards"
    exit 1
fi

# 步骤3: 创建val shards
echo ""
echo "Step 3: Creating llava_med val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

if [ $? -ne 0 ]; then
    echo "Error: Failed to create llava_med val shards"
    exit 1
fi

echo ""
echo "✓ llava_med completed!"

# ============================================
# 2. 处理 ROCOV2
# ============================================
echo ""
echo "========== Processing ROCOV2 =========="

ROCO_LIST="/path/to/data_prep/file_lists/ROCOV2_list.txt"
echo "Using existing list: $ROCO_LIST"
echo "Total images: $(wc -l < $ROCO_LIST)"

# 步骤1: 划分train/val
echo ""
echo "Step 1: Splitting ROCOV2 train/val..."
python split_train_val.py \
    --input_file $ROCO_LIST \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ \
    --val_ratio 0.05 \
    --seed 42

if [ $? -ne 0 ]; then
    echo "Error: Failed to split ROCOV2 train/val"
    exit 1
fi

# 步骤2: 创建train shards
echo ""
echo "Step 2: Creating ROCOV2 train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ROCOV2_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2

if [ $? -ne 0 ]; then
    echo "Error: Failed to create ROCOV2 train shards"
    exit 1
fi

# 步骤3: 创建val shards
echo ""
echo "Step 3: Creating ROCOV2 val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ROCOV2_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2

if [ $? -ne 0 ]; then
    echo "Error: Failed to create ROCOV2 val shards"
    exit 1
fi

echo ""
echo "✓ ROCOV2 completed!"

echo ""
echo "=========================================="
echo "✓ All datasets processed successfully!"
echo "=========================================="
echo "llava_med shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med/"
echo "ROCOV2 shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2/"
