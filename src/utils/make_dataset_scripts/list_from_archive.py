import os
import zipfile
import tarfile
import rarfile
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from datetime import datetime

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

def list_images_in_zip(archive_path: Path, logger=None) -> list[str]:
    """从ZIP文件中列出所有图片"""
    images = []
    try:
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            members = zip_ref.namelist()
            for member in tqdm(members, desc=f"  📦 {archive_path.name}", leave=True, position=1):
                if is_image_file(member) and not member.endswith('/'):
                    # 使用虚拟路径: archive_path::member_path
                    images.append(f"{archive_path}::{member}")
        if logger:
            logger.info(f"✓ ZIP {archive_path.name}: found {len(images)} images")
    except Exception as e:
        error_msg = f"Error reading ZIP {archive_path}: {e}"
        print(error_msg)
        if logger:
            logger.error(error_msg)
    return images

def list_images_in_tar(archive_path: Path, logger=None) -> list[str]:
    """从TAR/TAR.GZ/TAR.BZ2文件中列出所有图片"""
    images = []
    try:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            members = tar_ref.getmembers()
            for member in tqdm(members, desc=f"  📦 {archive_path.name}", leave=True, position=1):
                if member.isfile() and is_image_file(member.name):
                    images.append(f"{archive_path}::{member.name}")
        if logger:
            logger.info(f"✓ TAR {archive_path.name}: found {len(images)} images")
    except Exception as e:
        error_msg = f"Error reading TAR {archive_path}: {e}"
        print(error_msg)
        if logger:
            logger.error(error_msg)
    return images

def list_images_in_rar(archive_path: Path, logger=None) -> list[str]:
    """从RAR文件中列出所有图片"""
    images = []
    try:
        with rarfile.RarFile(archive_path, 'r') as rar_ref:
            members = rar_ref.namelist()
            for member in tqdm(members, desc=f"  📦 {archive_path.name}", leave=True, position=1):
                if is_image_file(member) and not member.endswith('/'):
                    images.append(f"{archive_path}::{member}")
        if logger:
            logger.info(f"✓ RAR {archive_path.name}: found {len(images)} images")
    except Exception as e:
        error_msg = f"Error reading RAR {archive_path}: {e}"
        print(error_msg)
        if logger:
            logger.error(error_msg)
    return images

def list_images_in_archive(archive_path: Path, logger=None) -> list[str]:
    """根据文件类型列出压缩包中的图片"""
    suffix = archive_path.suffix.lower()
    suffixes_str = ''.join(archive_path.suffixes[-2:]).lower()
    
    if suffix == '.zip':
        return list_images_in_zip(archive_path, logger)
    elif suffix in {'.tar', '.tgz'} or suffixes_str in {'.tar.gz', '.tar.bz2'}:
        return list_images_in_tar(archive_path, logger)
    elif suffix == '.rar':
        return list_images_in_rar(archive_path, logger)
    else:
        msg = f"Unsupported archive format: {archive_path}"
        print(msg)
        if logger:
            logger.warning(msg)
        return []

def find_archives(directory: Path, recursive: bool = True) -> list[Path]:
    """查找目录中的所有压缩文件"""
    archives = []
    supported_extensions = {'.zip', '.tar', '.gz', '.bz2', '.tgz', '.rar'}
    
    print(f"Scanning directory structure...")
    
    if recursive:
        # 添加进度提示
        walked_dirs = 0
        try:
            for root, dirs, files in os.walk(directory):
                walked_dirs += 1
                if walked_dirs % 100 == 0:
                    print(f"  Scanned {walked_dirs} directories, found {len(archives)} archives...", end='\r')
                
                for file in files:
                    file_path = Path(root) / file
                    # 检查是否是压缩文件 (支持 .tar.gz 等多后缀)
                    if file_path.suffix.lower() in supported_extensions:
                        archives.append(file_path)
                    elif len(file_path.suffixes) >= 2:
                        combined = ''.join(file_path.suffixes[-2:]).lower()
                        if combined in {'.tar.gz', '.tar.bz2'}:
                            archives.append(file_path)
            
            print(f"  Scanned {walked_dirs} directories, found {len(archives)} archives.    ")
        except KeyboardInterrupt:
            print(f"\n  Interrupted! Found {len(archives)} archives so far.")
            raise
    else:
        for file in tqdm(list(directory.iterdir()), desc="Scanning files"):
            if file.is_file():
                if file.suffix.lower() in supported_extensions:
                    archives.append(file)
                elif len(file.suffixes) >= 2:
                    combined = ''.join(file.suffixes[-2:]).lower()
                    if combined in {'.tar.gz', '.tar.bz2'}:
                        archives.append(file)
    
    return archives

def generate_image_list(
    source: str | Path | list[str | Path],
    output_file: str | Path,
    modality: str = None,
    recursive: bool = True,
    max_workers: int = 4
):
    """
    生成压缩包内图片列表
    
    Args:
        source: 压缩文件路径、包含压缩文件的目录，或压缩文件列表
        output_file: 输出列表文件路径
        modality: 模态标签（可选）
        recursive: 是否递归搜索子目录（仅当source是目录时）
        max_workers: 并行处理的线程数
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_file)
    logger.info(f"Starting image list generation")
    logger.info(f"Output file: {output_file}")
    logger.info(f"Modality: {modality}")
    logger.info(f"Max workers: {max_workers}")
    
    # 判断source类型并获取archives列表
    if isinstance(source, (list, tuple)):
        # 直接提供的压缩文件列表
        archives = [Path(p) for p in source]
        print(f"Processing {len(archives)} archive files")
        logger.info(f"Processing {len(archives)} archive files")
    else:
        source_path = Path(source)
        if source_path.is_file():
            # 单个压缩文件
            archives = [source_path]
            print(f"Processing single archive: {source_path.name}")
            logger.info(f"Processing single archive: {source_path}")
        elif source_path.is_dir():
            # 目录，需要搜索
            print(f"Searching for archives in: {source_path}")
            logger.info(f"Searching for archives in: {source_path}")
            archives = find_archives(source_path, recursive=recursive)
            print(f"Found {len(archives)} archive files")
            logger.info(f"Found {len(archives)} archive files")
        else:
            raise ValueError(f"Invalid source: {source}")
    
    print()
    
    if not archives:
        msg = "No archive files found!"
        print(msg)
        logger.warning(msg)
        return
    
    all_images = []
    completed_archives = 0
    failed_archives = []
    
    # 多线程处理压缩包
    print(f"Processing {len(archives)} archives with {max_workers} workers...\n")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(list_images_in_archive, archive, logger): archive
            for archive in archives
        }
        
        # 不显示总体进度条，让内部进度条显示
        for future in as_completed(futures):
            try:
                images = future.result()
                all_images.extend(images)
                completed_archives += 1
                
                archive = futures[future]
                print(f"[{completed_archives}/{len(archives)}] Completed: {archive.name} ({len(images)} images, total: {len(all_images)})")
                
            except Exception as e:
                archive = futures[future]
                error_msg = f"Error processing {archive}: {e}"
                print(f"✗ {error_msg}")
                logger.error(error_msg)
                failed_archives.append(archive)
    
    print(f"\n{'='*60}")
    print(f"✓ Total images found: {len(all_images):,}")
    print(f"✓ Archives processed: {completed_archives}/{len(archives)}")
    if failed_archives:
        print(f"✗ Failed archives: {len(failed_archives)}")
    print(f"{'='*60}\n")
    
    logger.info(f"Total images found: {len(all_images)}")
    logger.info(f"Archives processed: {completed_archives}/{len(archives)}")
    if failed_archives:
        logger.warning(f"Failed archives ({len(failed_archives)}): {[str(a) for a in failed_archives]}")
    
    # 写入文件
    print(f"Writing to: {output_file}")
    logger.info(f"Writing image list to: {output_file}")
    
    try:
        with open(output_file, 'w') as f:
            with tqdm(total=len(all_images), desc="Writing to file", unit="lines") as pbar:
                for img_path in all_images:
                    if modality:
                        f.write(f"{img_path}####{modality}\n")
                    else:
                        f.write(f"{img_path}\n")
                    pbar.update(1)
        
        print(f"\n✓ Image list saved to: {output_file}")
        logger.info(f"Successfully saved {len(all_images)} images to {output_file}")
        logger.info(f"Completed successfully!")
        
    except Exception as e:
        error_msg = f"Failed to write output file: {e}"
        print(f"\n✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    return len(all_images)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate image list from compressed archives without extraction")
    parser.add_argument("--source", type=str, required=True, 
                        help="Archive file path, directory containing archives, or comma-separated archive paths")
    parser.add_argument("--output_file", type=str, required=True, help="Output list file path")
    parser.add_argument("--modality", type=str, default=None, help="Modality tag (optional)")
    parser.add_argument("--recursive", action="store_true", default=False, 
                        help="Recursively search subdirectories (only if source is a directory)")
    parser.add_argument("--max_workers", type=int, default=4, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    # 检查是否是逗号分隔的多个文件
    if ',' in args.source:
        source = [s.strip() for s in args.source.split(',')]
    else:
        source = args.source
    
    generate_image_list(
        source=source,
        output_file=args.output_file,
        modality=args.modality,
        recursive=args.recursive,
        max_workers=args.max_workers
    )
