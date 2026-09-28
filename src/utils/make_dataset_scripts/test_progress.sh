#!/bin/bash

# 测试进度条效果

cd "$(dirname "$0")"

echo "=========================================="
echo "Testing list_from_archive.py with progress bars"
echo "=========================================="
echo ""

# 使用一个较小的测试目录
python list_from_archive.py \
    --source_dir /path/to/data_prep/multimodal/pmc_oa \
    --output_file /tmp/test_pmc_oa_list.txt \
    --modality pmc_oa \
    --max_workers 8

echo ""
echo "=========================================="
echo "Test completed!"
echo "Check output: /tmp/test_pmc_oa_list.txt"
echo "=========================================="
