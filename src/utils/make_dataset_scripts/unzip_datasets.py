import os
import zipfile
import tarfile
import gzip
import bz2
import rarfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm

def is_supported_archive(file_path: Path) -> bool:
    """判断是否为支持的压缩格式"""
    name = file_path.name.lower()
    suffixes = file_path.suffixes
    if len(suffixes) >= 2:
        combined = ''.join(suffixes[-2:]).lower()
        if combined in {".tar.gz", ".tar.bz2"}:
            return True
    suffix = suffixes[-1].lower() if suffixes else ""
    return suffix in {".zip", ".tar", ".gz", ".bz2", ".tgz", ".rar"}

def unzip_file(file_path: Path, extract_root: Path, delete_after: bool = False) -> list[Path]:
    """解压单个文件到以文件名命名的子文件夹，返回新解压的文件列表"""
    extract_to = extract_root / file_path.stem
    extract_to.mkdir(exist_ok=True)
    new_files = []
    try:
        if file_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
                new_files = [extract_to / m for m in zip_ref.namelist() if not m.endswith('/')]
        elif file_path.suffix.lower() in {".tar", ".tgz"} or str(file_path).lower().endswith(('.tar.gz', '.tar.bz2')):
            with tarfile.open(file_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
                new_files = [extract_to / m.path for m in tar_ref.getmembers() if not m.isdir()]
        elif file_path.suffix.lower() == ".gz" and not str(file_path).lower().endswith(".tar.gz"):
            # 单个 gzip 文件
            out_path = extract_to / file_path.stem
            with gzip.open(file_path, 'rb') as f_in:
                with open(out_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            new_files = [out_path]
        elif file_path.suffix.lower() == ".bz2" and not str(file_path).lower().endswith(".tar.bz2"):
            # 单个 bz2 文件
            out_path = extract_to / file_path.stem
            with bz2.open(file_path, 'rb') as f_in:
                with open(out_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            new_files = [out_path]
        elif file_path.suffix.lower() == ".rar":  # Added RAR handling
            with rarfile.RarFile(file_path, 'r') as rar_ref:
                rar_ref.extractall(extract_to)
                new_files = [extract_to / m for m in rar_ref.namelist() if not m.endswith('/')]
        print(f"Extracted: {file_path.name} → {extract_to.name}/")
        if delete_after:
            file_path.unlink()
            print(f"Deleted original: {file_path.name}")
        return new_files
    except Exception as e:
        raise RuntimeError(f"Failed to extract {file_path.name}: {str(e)}") from e

def unzip_datasets_in_directory(
    directory: str | Path,
    recursive: bool = True,
    max_depth: int = 99,
    delete_after: bool = False,
    max_workers: int = None
):
    """多线程解压目录中的所有压缩文件，支持递归"""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Directory not found: {directory}")

    def find_compressed_files(dir_path: Path) -> list[Path]:
        return [f for f in dir_path.iterdir() if f.is_file() and is_supported_archive(f)]

    depth = 0
    while depth < max_depth:
        compressed_files = find_compressed_files(directory)
        if not compressed_files:
            print("No more compressed files found.")
            break

        print(f"\nDepth {depth + 1}: Found {len(compressed_files)} compressed files.")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(unzip_file, f, directory, delete_after): f.name
                for f in compressed_files
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Unzipping depth {depth + 1}"):
                try:
                    new_files = future.result()
                    if recursive:
                        # 为递归准备，但实际递归通过循环目录实现
                        pass
                except Exception as e:
                    print(f"\n{str(e)}")  # 简要回复异常

        if not recursive:
            break
        depth += 1

    if depth >= max_depth:
        print(f"Reached max depth {max_depth}. Stopping recursion.")

if __name__ == "__main__":
    raw_dataset_path = "/path/to/data_prep/unimodal/xray/CXR8/CXR8/images"
    unzip_datasets_in_directory(raw_dataset_path, recursive=True, delete_after=False)
