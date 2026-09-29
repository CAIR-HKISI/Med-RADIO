import argparse
import random
from pathlib import Path
from tqdm import tqdm
import logging
from datetime import datetime


def setup_logger(output_dir: Path, base_name: str):
    """"""
    log_file = output_dir / f"{base_name}_split_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def split_train_val(
    input_file: str,
    output_dir: str,
    val_ratio: float = 0.01,
    val_count: int = None,
    seed: int = 42
):
    """
 trainval
 
 Args:
 input_file: 
 output_dir: 
 val_ratio: (1%)
 val_count: (val_ratio)
 seed: 
 """
    random.seed(seed)
    
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    #
    base_name = input_file.stem  # pmc_oa_list
    logger = setup_logger(output_dir, base_name)
    
    logger.info(f"Starting train/val split")
    logger.info(f"Input file: {input_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Random seed: {seed}")
    
    #
    print(f"Reading from: {input_file}")
    logger.info(f"Reading from: {input_file}")
    
    try:
        with open(input_file, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        error_msg = f"Failed to read input file: {e}"
        print(f"✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    total_count = len(lines)
    print(f"Total images: {total_count}")
    logger.info(f"Total images: {total_count}")
    
    #
    if val_count is not None:
        val_size = min(val_count, total_count)
        logger.info(f"Using fixed val count: {val_count}")
    else:
        val_size = int(total_count * val_ratio)
        logger.info(f"Using val ratio: {val_ratio}")
    
    train_size = total_count - val_size
    
    print(f"Train size: {train_size} ({100 * train_size / total_count:.2f}%)")
    print(f"Val size: {val_size} ({100 * val_size / total_count:.2f}%)")
    logger.info(f"Train size: {train_size} ({100 * train_size / total_count:.2f}%)")
    logger.info(f"Val size: {val_size} ({100 * val_size / total_count:.2f}%)")
    
    #
    logger.info("Shuffling data...")
    random.shuffle(lines)
    
    #
    val_lines = lines[:val_size]
    train_lines = lines[val_size:]
    
    #
    train_file = output_dir / f"{base_name}_train.txt"
    val_file = output_dir / f"{base_name}_val.txt"
    
    logger.info(f"Train file: {train_file}")
    logger.info(f"Val file: {val_file}")
    
    # train
    print(f"\nWriting train file: {train_file}")
    logger.info(f"Writing train file...")
    try:
        with open(train_file, 'w') as f:
            for line in tqdm(train_lines, desc="Writing train"):
                f.write(line)
        logger.info(f"✓ Train file written successfully: {train_size} lines")
    except Exception as e:
        error_msg = f"Failed to write train file: {e}"
        print(f"✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    # val
    print(f"Writing val file: {val_file}")
    logger.info(f"Writing val file...")
    try:
        with open(val_file, 'w') as f:
            for line in tqdm(val_lines, desc="Writing val"):
                f.write(line)
        logger.info(f"✓ Val file written successfully: {val_size} lines")
    except Exception as e:
        error_msg = f"Failed to write val file: {e}"
        print(f"✗ {error_msg}")
        logger.error(error_msg)
        raise
    
    print("\n✓ Split completed successfully!")
    print(f"  Train: {train_file} ({train_size} images)")
    print(f"  Val: {val_file} ({val_size} images)")
    
    logger.info("Split completed successfully!")
    logger.info(f"Train file: {train_file} ({train_size} images)")
    logger.info(f"Val file: {val_file} ({val_size} images)")
    
    return train_file, val_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split image list into train and val sets")
    parser.add_argument("--input_file", type=str, required=True, help="Input image list file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for split files")
    parser.add_argument("--val_ratio", type=float, default=0.01, help="Validation set ratio (default: 0.01 = 1%%)")
    parser.add_argument("--val_count", type=int, default=None, help="Fixed validation set count (overrides val_ratio)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    split_train_val(
        input_file=args.input_file,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        val_count=args.val_count,
        seed=args.seed
    )
