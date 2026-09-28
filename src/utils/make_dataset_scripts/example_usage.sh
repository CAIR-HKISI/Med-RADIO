#!/bin/bash

# 示例：从压缩包生成图片列表并创建shards

# 切换到脚本所在目录
cd "$(dirname "$0")"

# 步骤1: 生成图片列表（不解压）
echo "Step 1: Generating image list from archives..."

# 方式1: 直接指定压缩包路径（推荐，快速）
python list_from_archive.py \
    --source /path/to/data_prep/multimodal/pmc_oa/images.zip \
    --output_file /path/to/data_prep/file_lists/pmc_oa_list.txt \
    --modality pmc_oa \
    --max_workers 64

# 方式2: 如果有多个压缩包，用逗号分隔
# python list_from_archive.py \
#     --source /path/to/archive1.zip,/path/to/archive2.tar.gz \
#     --output_file /output/list.txt \
#     --modality dataset_name \
#     --max_workers 8

# 方式3: 指定目录（会扫描所有压缩包，较慢）
# python list_from_archive.py \
#     --source /path/to/data_prep/multimodal/pmc_oa \
#     --output_file /path/to/data_prep/file_lists/pmc_oa_list.txt \
#     --modality pmc_oa \
#     --recursive \
#     --max_workers 8

# 检查步骤1是否成功
if [ $? -ne 0 ]; then
    echo "Error: Failed to generate image list"
    exit 1
fi

echo "Image list generated successfully!"
echo "Total images: $(wc -l < /path/to/data_prep/file_lists/pmc_oa_list.txt)"

# 步骤2: 划分train/val集合
echo ""
echo "Step 2: Splitting train/val sets..."
python split_train_val.py \
    --input_file /path/to/data_prep/file_lists/pmc_oa_list.txt \
    --output_dir /path/to/data_prep/file_lists/split/multimodal/pmc_oa/ \
    --val_ratio 0.05 \
    --seed 42

# 检查步骤2是否成功
if [ $? -ne 0 ]; then
    echo "Error: Failed to split train/val"
    exit 1
fi

# 步骤3: 创建train shards
echo ""
echo "Step 3: Creating train shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/pmc_oa/pmc_oa_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/pmc_oa

# 步骤4: 创建val shards
echo ""
echo "Step 4: Creating val shards..."
python makeshards.py \
    --list_file /path/to/data_prep/file_lists/split/multimodal/pmc_oa/pmc_oa_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /path/to/data_prep/med_imagenet_v2_wds/multimodal/pmc_oa

echo ""
echo "✓ All done!"
echo "Train shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/pmc_oa/med-imagenet-train-*.tar"
echo "Val shards: /path/to/data_prep/med_imagenet_v2_wds/multimodal/pmc_oa/med-imagenet-val-*.tar"
