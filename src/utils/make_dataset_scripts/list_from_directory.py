import os
import argparse
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from datetime import datetime
import subprocess

COMMON_IMAGE_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif', '.gif'
}

def setup_logger(output_file: Path):
    """设置日志记录器"""
    log_file = output_file.parent / f"{output_file.stem}_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def is_image_file(filename: str) -> bool:
    """判断是否为图片文件"""
    return Path(filename).suffix.lower() in COMMON_IMAGE_EXTENSIONS


def scan_directory(directory: Path, recursive: bool = True) -> list[str]:
    """扫描目录获取所有图片文件 - 使用find命令加速"""
    images = []
    
    # 构建扩展名模式
    patterns = []
    for ext in COMMON_IMAGE_EXTENSIONS:
        patterns.extend([f"-iname '*{ext}'", "-o"])
    patterns = patterns[:-1]  # 移除最后一个 -o
    
    try:
        # 使用 find 命令，比 os.walk 快很多
        if recursive:
            cmd = ['find', str(directory), '-type', 'f', '('] + patterns + [')']
        else:
            cmd = ['find', str(directory), '-maxdepth', '1', '-type', 'f', '('] + patterns + [')']
        
        print(f"Running: {' '.join(cmd[:10])}...")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # 解析结果
        images = [line.strip() for line in result.stdout.split('\n') if line.strip()]
        
    except subprocess.CalledProcessError as e:
        print(f"Warning: find command failed, falling back to os.walk: {e}")
        # 回退到原来的方法
        if recursive:
            for root, dirs, files in os.walk(directory):
                for file in files:
                    if is_image_file(file):
                        full_path = Path(root) / file
                        images.append(str(full_path))
        else:
            for file in directory.iterdir():
                if file.is_file() and is_image_file(file.name):
                    images.append(str(file))
    
    return images


def generate_image_list(
    source: str | Path,
    output_file: str | Path,
    modality: str = None,
    recursive: bool = True,
    max_workers: int = 4
):
    """
    从目录生成图片列表
    
    Args:
        source: 图片目录路径
        output_file: 输出列表文件路径
        modality: 模态标签（可选）
        recursive: 是否递归搜索子目录
        max_workers: 并行处理的线程数（暂未使用，预留）
    """
    source_path = Path(source)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_file)
    logger.info(f"Starting image list generation from directory")
    logger.info(f"Source directory: {source_path}")
    logger.info(f"Output file: {output_file}")
    logger.info(f"Modality: {modality}")
    logger.info(f"Recursive: {recursive}")
    
    if not source_path.is_dir():
        raise ValueError(f"Source is not a directory: {source_path}")
    
    # 扫描目录
    print(f"Scanning directory: {source_path}")
    logger.info(f"Scanning directory...")
    
    try:
        images = scan_directory(source_path, recursive=recursive)
    except Exception as e:
        error_msg = f"Failed to scan directory: {e}"
        print(f"✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    total_count = len(images)
    print(f"\n{'='*60}")
    print(f"✓ Total images found: {total_count:,}")
    print(f"{'='*60}\n")
    
    logger.info(f"Total images found: {total_count}")
    
    if total_count == 0:
        msg = "No images found in directory!"
        print(f"⚠ {msg}")
        logger.warning(msg)
        return 0
    
    # 写入文件
    print(f"Writing to: {output_file}")
    logger.info(f"Writing image list to: {output_file}")
    
    try:
        with open(output_file, 'w') as f:
            with tqdm(total=total_count, desc="Writing to file", unit="lines") as pbar:
                for img_path in images:
                    if modality:
                        f.write(f"{img_path}####{modality}\n")
                    else:
                        f.write(f"{img_path}\n")
                    pbar.update(1)
        
        print(f"\n✓ Image list saved to: {output_file}")
        logger.info(f"Successfully saved {total_count} images to {output_file}")
        logger.info(f"Completed successfully!")
        
    except Exception as e:
        error_msg = f"Failed to write output file: {e}"
        print(f"\n✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    return total_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate image list from directory")
    parser.add_argument("--source", type=str, required=True, help="Directory containing images")
    parser.add_argument("--output_file", type=str, required=True, help="Output list file path")
    parser.add_argument("--modality", type=str, default=None, help="Modality tag (optional)")
    parser.add_argument("--recursive", action="store_true", default=True, 
                        help="Recursively search subdirectories")
    parser.add_argument("--max_workers", type=int, default=4, help="Number of parallel workers (reserved)")
    
    args = parser.parse_args()
    
    generate_image_list(
        source=args.source,
        output_file=args.output_file,
        modality=args.modality,
        recursive=args.recursive,
        max_workers=args.max_workers
    )
