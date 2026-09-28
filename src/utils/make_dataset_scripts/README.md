# 从压缩包创建WebDataset Shards - 完整流程

## 概述
这套工具可以直接从压缩文件（ZIP/TAR/RAR）中读取图片，无需完全解压，适合处理大规模数据集（如150万张图片）。

## 完整流程

```
压缩文件 → 步骤1 → 图片列表 → 步骤2 → Train/Val划分 → 步骤3&4 → WebDataset Shards
```

### 步骤1: 列出压缩包内的图片（不解压）
**脚本**: `list_from_archive.py`

```bash
python list_from_archive.py \
    --source_dir /path/to/archives \
    --output_file /path/to/output_list.txt \
    --modality dataset_name \
    --max_workers 8
```

**输出格式**:
```
/path/to/archive.zip::images/img001.jpg####dataset_name
/path/to/archive.zip::images/img002.jpg####dataset_name
```

### 步骤2: 划分Train/Val集合
**脚本**: `split_train_val.py`

```bash
python split_train_val.py \
    --input_file /path/to/output_list.txt \
    --output_dir /path/to/split \
    --val_ratio 0.01 \
    --seed 42
```

**参数说明**:
- `--val_ratio 0.01`: 验证集比例（默认1%）
- `--val_count 10000`: 或使用固定数量（优先于ratio）
- `--seed 42`: 随机种子（保证可复现）

**输出**:
- `output_list_train.txt`: 训练集列表
- `output_list_val.txt`: 验证集列表

### 步骤3&4: 创建WebDataset Shards
**脚本**: `makeshards.py`

```bash
# 创建train shards
python makeshards.py \
    --list_file /path/to/split/output_list_train.txt \
    --splits train \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /output/dir

# 创建val shards
python makeshards.py \
    --list_file /path/to/split/output_list_val.txt \
    --splits val \
    --maxsize 1e9 \
    --maxcount 100000 \
    --shards /output/dir
```

**参数说明**:
- `--maxsize 1e9`: 每个shard最大1GB
- `--maxcount 100000`: 每个shard最多10万张图片
- 图片会自动从压缩包中读取并转换为JPEG格式

## 快速开始

### 方法1: 使用一键脚本
```bash
cd /path/to/projects/med-encoder/data/med_pretrain_data/scripts
./example_usage.sh
```

### 方法2: 自定义运行
```bash
# 步骤1: 生成列表
python list_from_archive.py \
    --source_dir /data/archives \
    --output_file /data/lists/my_dataset.txt \
    --modality my_dataset \
    --max_workers 8

# 步骤2: 划分数据集
python split_train_val.py \
    --input_file /data/lists/my_dataset.txt \
    --output_dir /data/lists/split \
    --val_count 15000

# 步骤3: 创建shards
python makeshards.py \
    --list_file /data/lists/split/my_dataset_train.txt \
    --splits train \
    --shards /data/shards

python makeshards.py \
    --list_file /data/lists/split/my_dataset_val.txt \
    --splits val \
    --shards /data/shards
```

## 关键特性

### ✅ 优势
- 无需完全解压，节省磁盘空间
- 支持多种压缩格式（ZIP, TAR, TAR.GZ, TAR.BZ2, RAR）
- 多线程并行处理，速度快
- 按需读取，内存效率高
- 自动转换为JPEG格式
- 支持灵活的train/val划分

### 📊 Val集划分策略
- **按比例**: `--val_ratio 0.01` (默认1%)
- **固定数量**: `--val_count 15000` (适合大数据集)
- **随机种子**: `--seed 42` (保证可复现)

### 🎯 适用场景
- ✅ 大规模数据集（百万级）
- ✅ 已打包的压缩数据
- ✅ 磁盘空间有限
- ✅ 需要快速迭代

## 示例：处理150万张图片

```bash
# 假设数据在 /data/pmc_oa/images.zip (150万张图)

# 1. 快速列出所有图片（约5-10分钟）
python list_from_archive.py \
    --source_dir /data/pmc_oa \
    --output_file /data/lists/pmc_oa.txt \
    --modality pmc_oa \
    --max_workers 16

# 2. 划分数据集（1%验证集 = 1.5万张）
python split_train_val.py \
    --input_file /data/lists/pmc_oa.txt \
    --output_dir /data/lists/split \
    --val_ratio 0.01

# 结果：
# - Train: 1,485,000 张 (99%)
# - Val:     15,000 张 (1%)

# 3. 创建shards（直接从zip读取，无需解压）
python makeshards.py \
    --list_file /data/lists/split/pmc_oa_train.txt \
    --splits train \
    --shards /data/shards/pmc_oa

python makeshards.py \
    --list_file /data/lists/split/pmc_oa_val.txt \
    --splits val \
    --shards /data/shards/pmc_oa
```

## 输出结果

```
/data/shards/pmc_oa/
├── med-imagenet-train-000000.tar  # 约1GB或10万张图
├── med-imagenet-train-000001.tar
├── ...
├── med-imagenet-val-000000.tar
└── med-imagenet-val-000001.tar
```

## 故障排查

### Q: 如果压缩包损坏怎么办？
A: 脚本会跳过无法读取的文件并打印错误信息

### Q: Val集数量如何确定？
A: 
- 小数据集(<10万): 10-20%
- 中等数据集(10-100万): 5-10%
- 大数据集(>100万): 1-5% 或固定1-5万张

### Q: 能否只创建train集？
A: 可以，只运行步骤3，跳过步骤4即可

### Q: 如何验证shards是否正确？
```python
import webdataset as wds

# 测试读取
dataset = wds.WebDataset("path/to/shards/med-imagenet-train-000000.tar")
for sample in dataset:
    print(sample.keys())  # 应该有 '__key__', 'jpg', 'mod'
    break
```

## 性能参考

| 数据量 | 步骤1(列表) | 步骤2(划分) | 步骤3&4(shards) |
|--------|------------|------------|----------------|
| 10万   | 1-2分钟    | <1分钟     | 5-10分钟       |
| 50万   | 3-5分钟    | 1-2分钟    | 20-30分钟      |
| 150万  | 8-15分钟   | 2-5分钟    | 60-90分钟      |

*性能取决于CPU核心数、磁盘速度和网络（如果读取远程存储）*
