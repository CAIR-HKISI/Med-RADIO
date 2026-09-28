#!/bin/bash

# 处理 llava_med 和 ROCOV2 两个已解压的图片目录

set -e  # 遇到错误就退出

cd "$(dirname "$0")"

echo "=========================================="
echo "Processing llava_med and ROCOV2 datasets"
echo "=========================================="

# ============================================
# 1. 处理 llava_med
# ============================================
echo ""
echo "========== Processing llava_med =========="

# 步骤1: 生成图片列表（从目录）
echo "Step 1: Generating image list from llava_med directory..."
python list_from_directory.py \
    --source /path/to/data_prep/multimodal/llava_med \
    --output_file /path/to/data_prep/file_lists/llava_med_list.txt \
    --modality llava_med \
    --max_workers 32

if [ $? -ne 0 ]; then
    echo "Error: Failed to generate llava_med image list"
    exit 1
fi

echo "✓ llava_med list generated!"
echo "Total images: $(wc -l < /path/to/data_prep/file_lists/llava_med_list.txt)"

# 步骤2: 划分train/val集合
echo ""
echo "Step 2: Splitting llava_med train/val sets..."
python split_train_val.py \
    --input_file /path/to/data_prep/file_lists/llava_med_list.txt \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/llava_med/ \
    --val_ratio 0.05 \
    --seed 42

if [ $? -ne 0 ]; then
    echo "Error: Failed to split llava_med train/val"
    exit 1
fi

# 步骤3: 创建train shards
echo ""
echo "Step 3: Creating llava_med train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

# 步骤4: 创建val shards
echo ""
echo "Step 4: Creating llava_med val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/llava_med/llava_med_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med

echo ""
echo "✓ llava_med completed!"

# ============================================
# 2. 处理 ROCOV2
# ============================================
echo ""
echo "========== Processing ROCOV2 =========="

# 步骤1: 生成图片列表（从目录）
echo "Step 1: Generating image list from ROCOV2 directory..."
python list_from_directory.py \
    --source /path/to/data_prep/multimodal/ROCOV2 \
    --output_file /path/to/data_prep/file_lists/ROCOV2_list.txt \
    --modality rocov2 \
    --max_workers 32

if [ $? -ne 0 ]; then
    echo "Error: Failed to generate ROCOV2 image list"
    exit 1
fi

echo "✓ ROCOV2 list generated!"
echo "Total images: $(wc -l < /path/to/data_prep/file_lists/ROCOV2_list.txt)"

# 步骤2: 划分train/val集合
echo ""
echo "Step 2: Splitting ROCOV2 train/val sets..."
python split_train_val.py \
    --input_file /path/to/data_prep/file_lists/ROCOV2_list.txt \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/ROCOV2/ \
    --val_ratio 0.05 \
    --seed 42

if [ $? -ne 0 ]; then
    echo "Error: Failed to split ROCOV2 train/val"
    exit 1
fi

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
echo "llava_med shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/llava_med/"
echo "ROCOV2 shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/ROCOV2/"
