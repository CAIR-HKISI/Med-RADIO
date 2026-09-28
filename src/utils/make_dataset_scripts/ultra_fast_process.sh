#!/bin/bash

# 超快速处理 - 使用 ls -fR 替代 find

set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "Ultra Fast Processing llava_med and ROCOV2"  
echo "Using ls -fR (much faster on network FS)"
echo "=========================================="

# ============================================
# 1. 处理 llava_med
# ============================================
echo ""
echo "========== Processing llava_med =========="

LLAVA_LIST="/path/to/data_prep/file_lists/llava_med_list.txt"
LLAVA_DIR="/path/to/data_prep/multimodal/llava_med"
mkdir -p $(dirname $LLAVA_LIST)

echo "Step 1: Scanning llava_med with ls -fR (fast, no sorting)..."
cd $LLAVA_DIR

# 使用 ls -fR1 递归列出所有文件（不排序，快很多），然后过滤图片
ls -fR1 | awk -v base="$LLAVA_DIR" '
/^$/ {next}
/:$/ {
    dir = substr($0, 1, length($0)-1)
    if (dir == ".") dir = ""
    next
}
/\.(jpg|jpeg|png|webp|bmp|tiff|tif|gif)$/i {
    if (dir == "") {
        print base "/" $0 "####llava_med"
    } else {
        print base "/" dir "/" $0 "####llava_med"
    }
}
' > $LLAVA_LIST

echo "✓ llava_med list generated!"
echo "Total images: $(wc -l < $LLAVA_LIST)"

cd - > /dev/null

# 步骤2: 划分train/val
echo ""
echo "Step 2: Splitting llava_med train/val..."
python split_train_val.py \
    --input_file $LLAVA_LIST \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/llava_med/ \
    --val_ratio 0.05 \
    --seed 42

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

ROCO_LIST="/path/to/data_prep/file_lists/rocov2_list.txt"
ROCO_DIR="/path/to/data_prep/multimodal/ROCOV2"
mkdir -p $(dirname $ROCO_LIST)

echo "Step 1: Scanning ROCOV2 with ls -fR..."
cd $ROCO_DIR

ls -fR1 | awk -v base="$ROCO_DIR" '
/^$/ {next}
/:$/ {
    dir = substr($0, 1, length($0)-1)
    if (dir == ".") dir = ""
    next
}
/\.(jpg|jpeg|png|webp|bmp|tiff|tif|gif)$/i {
    if (dir == "") {
        print base "/" $0 "####rocov2"
    } else {
        print base "/" dir "/" $0 "####rocov2"
    }
}
' > $ROCO_LIST

echo "✓ ROCOV2 list generated!"
echo "Total images: $(wc -l < $ROCO_LIST)"

cd - > /dev/null

# 步骤2: 划分train/val
echo ""
echo "Step 2: Splitting ROCOV2 train/val..."
python split_train_val.py \
    --input_file $ROCO_LIST \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/rocov2/ \
    --val_ratio 0.05 \
    --seed 42

# 步骤3: 创建train shards
echo ""
echo "Step 3: Creating ROCOV2 train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/rocov2/rocov2_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/rocov2

# 步骤4: 创建val shards
echo ""
echo "Step 4: Creating ROCOV2 val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/rocov2/rocov2_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/rocov2

echo ""
echo "✓ ROCOV2 completed!"

echo ""
echo "=========================================="
echo "✓ All datasets processed successfully!"
echo "=========================================="
