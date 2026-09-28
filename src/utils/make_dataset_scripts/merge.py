if True:
    import random
    import os
    import shutil
    import logging
    import time
    from datetime import datetime
    from pathlib import Path
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # 设置日志输出到文件和控制台
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("process.log"),
            logging.StreamHandler()
        ]
    )

    COMMON_IMAGE_EXTENSIONS = {
        '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif'
    }

    def get_all_imgs_path(root_dir):
        all_imgs = []
        try:
            for dirpath, _, filenames in os.walk(root_dir):
                # 批量处理整个目录的文件，避免每个文件都更新进度条
                valid_files = [
                    os.path.join(dirpath, filename)
                    for filename in filenames
                    if os.path.splitext(filename)[1].lower() in COMMON_IMAGE_EXTENSIONS
                ]
                all_imgs.extend(valid_files)
        except (OSError, PermissionError) as e:
            logging.error(f"Error traversing {root_dir}: {e}")
        return all_imgs  

    def get_modality_list(root_dir, output_dir, base_root):
        mod = os.path.basename(root_dir)
        output_file = os.path.join(output_dir, f'{mod}_list.txt')
        done_flag = os.path.join(output_dir, f'{mod}.done')

        # 判断是否属于 llava_med 或 ROCOV2，只有这两个数据集需要添加标签
        needs_tag = mod in ['llava_med', 'ROCOV2']

        # 如果文件已存在且有内容，检查是否已包含标签
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r') as f:
                    first_line = f.readline().strip()
                    if first_line and '####' in first_line:
                        logging.info(f"Skipping {mod}, file already contains tags (####).")
                        return
            except Exception as e:
                logging.warning(f"Could not read {output_file}: {e}")

        # 跳过已处理的目录
        if os.path.exists(done_flag):
            logging.info(f"Skipping {mod}, already marked as done.")
            return

        # 路径验证
        try:
            if not Path(root_dir).resolve().is_relative_to(Path(base_root).resolve()):
                logging.error(f"Invalid root_dir: {root_dir} not under {base_root}")
                return
        except Exception as e:
            logging.error(f"Path validation failed for {root_dir}: {e}")
            return

        start_time = time.time()

        try:
            all_imgs = get_all_imgs_path(root_dir)
            random.shuffle(all_imgs)

            # 备份现有文件
            try:
                if os.path.exists(output_file):
                    backup_file = f"{output_file}.{datetime.now().strftime('%Y%m%d_%H%M%S')}.bak"
                    shutil.move(output_file, backup_file)
                    logging.info(f"Backed up {output_file} to {backup_file}")
            except Exception as e:
                logging.warning(f"Failed to backup {output_file}: {e}")
            # 写入新的列表文件（批量写入）
            try:
                with open(output_file, 'w') as f:
                    # 根据数据集类型决定是否添加标签
                    if needs_tag:
                        # llava_med 和 ROCOV2 添加标签
                        lines_with_tags = [f'{img}####{mod}' for img in all_imgs]
                    else:
                        # 其他数据集不添加标签
                        lines_with_tags = all_imgs
                    f.write('\n'.join(lines_with_tags) + '\n')
                logging.info(f"Written {len(all_imgs)} image paths to {output_file}")
            except Exception as e:
                logging.error(f"Failed to write {output_file}: {e}")
                return


            # 写入完成标记
            Path(done_flag).touch()

            elapsed = time.time() - start_time
            logging.info(f"Processed {mod} with {len(all_imgs)} images in {elapsed:.2f}s")

        except Exception as e:
            logging.error(f"Error processing {root_dir}: {e}")

    def main():
        base_root = '/path/to/projects'
        root_dirs = [
            # f'{base_root}/NAS/unimodal/ct',
            # f'{base_root}/NAS/unimodal/fundus',
            # f'{base_root}/NAS/unimodal/histopathology',       
            # f'{base_root}/NAS/unimodal/mri',
            # f'{base_root}/NAS/unimodal/us',
            # f'{base_root}/NAS/unimodal/xray',
            f'{base_root}/NAS/multimodal/llava_med',
            # f'{base_root}/NAS/multimodal/pmc_oa',
            f'{base_root}/NAS/multimodal/ROCOV2',
        ]
        output_dir = f'{base_root}/NAS/file_lists'
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(max_workers=1) as executor: # os.cpu_count()
            futures = {
                executor.submit(get_modality_list, root_dir, output_dir, base_root): root_dir
                for root_dir in root_dirs
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    logging.error(f"Thread failed for {futures[future]}: {e}")

    if __name__ == "__main__":
        main()





if False:
    import random
    from tqdm import tqdm
    from pathlib import Path
    option = {
        'unimodal': ['xray', 'ct', 'histopathology', 'fundus', 'us', 'mri'],     
        'multimodal': ['ROCOV2', 'llava_med', 'pmc_oa'],# pmc_oa
    }
    
    base_path = '/path/to/data_prep/file_lists/'
    output_path = '/path/to/data_prep/file_lists/merged/'
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    for k, v_list in option.items():
        output_file = f'{output_path}{k}_list.txt'
        
        with open(output_file, 'w') as f:
            for v in tqdm(v_list):
                source_file = f'{base_path}{v}_list.txt'
                
                try:
                    with open(source_file, 'r') as fid:
                        lines = fid.readlines()
                    
                    count = len(lines)
                    random.shuffle(lines)
                    print(f'Modality: {v}, Total lines: {count}')
                    
                    for line in tqdm(lines):
                        # 移除行尾换行符，添加模态标签
                        cleaned_line = line.rstrip('\n')
                        f.write(f'{cleaned_line}####{v}\n')
                        
                except FileNotFoundError:
                    print(f'Warning: File {source_file} not found, skipping.')
                except Exception as e:
                    print(f'Error reading {source_file}: {e}')
        
        print(f'Created: {output_file}')

