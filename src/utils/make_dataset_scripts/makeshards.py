import sys
import os
import os.path
import random
import argparse
from PIL import Image
import io
from tqdm import tqdm
import webdataset as wds
import zipfile
import tarfile
import rarfile
from pathlib import Path
import logging
from datetime import datetime

# 全局缓存，避免重复打开压缩包
_archive_cache = {}




def setup_logger(output_dir: Path, split: str):
    """设置日志记录器"""
    log_file = output_dir / f"makeshards_{split}_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def get_archive_handle(archive_path: Path):
    """获取缓存的压缩包句柄，避免重复打开"""
    archive_key = str(archive_path)
    
    if archive_key not in _archive_cache:
        # 根据格式打开对应的压缩包
        if archive_path.suffix.lower() == '.zip':
            _archive_cache[archive_key] = zipfile.ZipFile(archive_path, 'r')
        elif archive_path.suffix.lower() in {'.tar', '.tgz'} or str(archive_path).lower().endswith(('.tar.gz', '.tar.bz2')):
            _archive_cache[archive_key] = tarfile.open(archive_path, 'r:*')
        elif archive_path.suffix.lower() == '.rar':
            _archive_cache[archive_key] = rarfile.RarFile(archive_path, 'r')
        else:
            raise ValueError(f"Unsupported archive format: {archive_path}")
    
    return _archive_cache[archive_key]


def close_all_archives():
    """关闭所有缓存的压缩包"""
    for archive in _archive_cache.values():
        try:
            archive.close()
        except:
            pass
    _archive_cache.clear()


def convert_to_jpg_in_memory(image_bytes):
    # Open the image from bytes
    img = Image.open(io.BytesIO(image_bytes))

    # Check if the image format is already JPEG
    if img.format == 'JPEG':
        return image_bytes
    else:
        # Convert to RGB (JPEG does not support alpha channel)
        img = img.convert('RGB')

        # Save the image to a BytesIO object in JPEG format
        output_buffer = io.BytesIO()
        img.save(output_buffer, format='JPEG')
        return output_buffer.getvalue()


def readfile(fname):
    """Read a binary file from disk or from archive (with caching)."""
    # 检查是否是压缩包内的文件 (格式: archive_path::member_path)
    if '::' in fname:
        archive_path, member_path = fname.split('::', 1)
        archive_path = Path(archive_path)
        
        try:
            # 使用缓存的压缩包句柄
            archive = get_archive_handle(archive_path)
            
            # 根据压缩格式读取
            if archive_path.suffix.lower() == '.zip':
                with archive.open(member_path) as f:
                    return convert_to_jpg_in_memory(f.read())
            
            elif archive_path.suffix.lower() in {'.tar', '.tgz'} or str(archive_path).lower().endswith(('.tar.gz', '.tar.bz2')):
                member = archive.getmember(member_path)
                f = archive.extractfile(member)
                return convert_to_jpg_in_memory(f.read())
            
            elif archive_path.suffix.lower() == '.rar':
                with archive.open(member_path) as f:
                    return convert_to_jpg_in_memory(f.read())
            
            else:
                raise ValueError(f"Unsupported archive format: {archive_path}")
                
        except Exception as e:
            raise RuntimeError(f"Failed to read {fname}: {e}")
    
    else:
        # 常规文件读取
        with open(fname, "rb") as stream:
            return convert_to_jpg_in_memory(stream.read())


def write_dataset(base="./shards", split="train", list_file=None, list_dir=None):

    # 设置日志
    base_path = Path(base)
    base_path.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(base_path, split)
    
    # 优先使用直接指定的list_file，否则使用原有的list_dir逻辑
    if list_file:
        file_name = list_file
    elif list_dir:
        opt = list_dir.split('/')[-2].split('_')[-1]  
        file_name = list_dir + '%s_list_%s.txt' % (opt, split)
    else:
        raise ValueError("Either list_file or list_dir must be provided")
    
    print(f"Reading from: {file_name}")
    logger.info(f"Reading from: {file_name}")
    
    with open(file_name) as fid:
        lines = fid.readlines()

    nimages = len(lines)
    print("# nimages", nimages)
    logger.info(f"Total images: {nimages}")

    # We shuffle the indexes to make sure that we
    # don't get any large sequences of a single class
    # in the dataset.
    indexes = list(range(nimages))
    random.shuffle(indexes)
    logger.info("Shuffled image indexes")

    # This is the output pattern under which we write shards.
    pattern = os.path.join(base, f"med-imagenet-{split}-%06d.tar")
    logger.info(f"Output pattern: {pattern}")
    logger.info(f"Max shard size: {args.maxsize / 1e9:.2f} GB")
    logger.info(f"Max images per shard: {int(args.maxcount)}")

    failed_count = 0
    success_count = 0
    
    try:
        with wds.ShardWriter(pattern, maxsize=int(args.maxsize), maxcount=int(args.maxcount)) as sink:
            for i in tqdm(indexes, desc=f"Processing {split}"):

                # Internal information from the ImageNet dataset
                # instance: the file name and the numerical class.
                line = lines[i].rstrip('\n')
                fname, mod = line.split('####')

                # Read the JPEG-compressed image file contents.
                try:
                    image = readfile(fname)
                    success_count += 1
                except Exception as e:
                    failed_count += 1
                    error_msg = f'{fname} is not a valid image, skip it: {e}'
                    if failed_count <= 10:  # 只打印前10个错误
                        print(error_msg)
                    logger.error(error_msg)
                    continue

                # Construct a sample.
                xkey = "%07d" % i
                sample = {"__key__": xkey, "jpg": image, "mod": mod}

                # Write the sample to the sharded tar archives.
                sink.write(sample)
                
                # 每10000张图片记录一次进度
                if success_count % 10000 == 0:
                    logger.info(f"Processed {success_count} images successfully, {failed_count} failed")
    
    finally:
        # 关闭所有打开的压缩包
        logger.info("Closing archive handles...")
        close_all_archives()
    
    logger.info(f"Completed: {success_count} successful, {failed_count} failed")
    print(f"\n✓ Completed: {success_count} successful, {failed_count} failed")



parser = argparse.ArgumentParser("""Generate sharded dataset from original ImageNet data.""")
parser.add_argument("--splits", default="train,val", help="which splits to write")
parser.add_argument("--maxsize", type=float, default=1e9)
parser.add_argument("--maxcount", type=float, default=100000)
parser.add_argument("--shards", default="/path/to/data_prep/med_imagenet_v2_wds/unimodal", help="directory where shards are written")
parser.add_argument("--list_file", type=str, default=None, help="direct path to the list file (overrides list_dir)")
parser.add_argument("--list_dir", type=str, default=None, help="directory containing split list files")
args = parser.parse_args()

assert args.maxsize > 10000000
assert args.maxcount < 1000000

splits = args.splits.split(",")

# 默认list_dir，可以被命令行参数覆盖
default_list_dir = "/path/to/data_prep/file_lists/merged/split_unimodal/"

for split in splits:
    print("# split", split)
    write_dataset(
        base=args.shards, 
        split=split, 
        list_file=args.list_file,
        list_dir=args.list_dir or default_list_dir
    )

