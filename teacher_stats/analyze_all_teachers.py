"""
批量分析所有模态的教师模型统计特性

功能：
1. 自动遍历所有模态（CT、MRI、US、Derm、Histo）
2. 加载对应的教师模型和transform
3. 从WebDataset采样数据并进行前向推理
4. 统计分析特征分布（均值方向、角度分散度等）
5. 保存分析结果
"""

import torch
import torch.nn.functional as F
import sys
import warnings
import glob

# Optional Ascend NPU support. Importing torch_npu monkey-patches torch so
# that 'npu' becomes a valid device. Safe to ignore if unavailable.
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
from pathlib import Path
from typing import Dict, Optional
import webdataset as wds

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入必要模块
from teacher_stats.teacher_analyzer import TeacherAnalyzer
from teacher_stats.data_serial import MODALITY_TO_MODEL, train_dir
from src.models import build_model_from_config_file, get_model_transform

warnings.filterwarnings("ignore")


class TeacherDataLoader:
    """为教师模型创建数据加载器"""
    
    def __init__(self, modality: str, model_name: str, device: str = 'cuda'):
        """
        Args:
            modality: 模态名称（如 'CT', 'MRI'）
            model_name: 教师模型名称（如 'unimed_b', 'mri_clip'）
            device: 计算设备
        """
        self.modality = modality
        self.model_name = model_name
        self.device = device
        
        # 加载教师模型
        config_path = project_root / f"configs/teacher/{model_name}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        
        self.teacher_model = build_model_from_config_file(str(config_path), device=device)
        self.teacher_model.eval()
        self.transform = get_model_transform(model_name)
        data_pattern = train_dir[modality]
        self.data_urls = glob.glob(data_pattern)
        if not self.data_urls:
            raise FileNotFoundError(f"No tar files found matching pattern: {data_pattern}")
    
    def create_dataloader(self, num_batches: int, batch_size: int):
        """
        创建数据生成器
        
        Args:
            num_batches: 批次数量
            batch_size: 批次大小
            
        Yields:
            torch.Tensor: 教师模型输出特征 (batch_size, feature_dim)
        """
        # 动态调整 num_workers：确保不超过 tar 文件数量
        num_shards = len(self.data_urls)
        num_workers = min(4, max(0, num_shards - 1))  # 至少保留一个 shard 给主进程
        
        if num_workers == 0:
            print(f"  Warning: Only {num_shards} shard(s), using num_workers=0")
        
        # 创建WebDataset (添加 empty_check=False 以处理 worker 数量问题)
        dataset = (
            wds.WebDataset(self.data_urls, shardshuffle=True, empty_check=False)
            .decode("pil", handler=wds.warn_and_continue)
            .to_tuple("jpg;png;jpeg", handler=wds.warn_and_continue)
            .map_tuple(self._process_image)
        )
        def collate_fn(batch):
            return [item[0] for item in batch]
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            drop_last=True
        )
        
        # 生成批次
        with torch.no_grad():
            try:
                from transformers.image_processing_base import BatchFeature
            except ImportError:
                BatchFeature = dict
            for i, batch in enumerate(loader):
                if i >= num_batches:
                    break
                valid_imgs = [img for img in batch if img is not None and isinstance(img, (torch.Tensor, dict, BatchFeature))]
                if not valid_imgs:
                    continue
                processed_imgs = []
                for img in valid_imgs:
                    if isinstance(img, torch.Tensor):
                        processed_imgs.append(img)
                    elif isinstance(img, (dict, BatchFeature)):
                        pv = img.get('pixel_values', None)
                        if isinstance(pv, list):
                            import numpy as np
                            if len(pv) > 0:
                                if isinstance(pv[0], np.ndarray):
                                    pv = torch.from_numpy(pv[0])
                                elif isinstance(pv[0], torch.Tensor):
                                    pv = pv[0]
                        elif isinstance(pv, torch.Tensor):
                            pass
                        else:
                            import numpy as np
                            if isinstance(pv, np.ndarray):
                                pv = torch.from_numpy(pv)
                        if isinstance(pv, torch.Tensor):
                            if pv.dim() == 4 and pv.shape[0] == 1:
                                pv = pv.squeeze(0)
                            processed_imgs.append(pv)
                if not processed_imgs:
                    continue
                inputs_tensor = torch.stack(processed_imgs).to(self.device)
                inputs = {'pixel_values': inputs_tensor}
                outputs = self.teacher_model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                if outputs.dim() > 2:
                    outputs = outputs.flatten(start_dim=1)
                outputs = F.normalize(outputs, p=2, dim=-1)
                yield outputs
    
    def _process_image(self, img):
        """处理单张图片"""
        try:
            if img is None:
                print(f"  Warning: Received None image")
                return None
            result = self.transform(img)
            if result is None:
                print(f"  Warning: Transform returned None")
            return result
        except Exception as e:
            print(f"  Error in image processing: {type(e).__name__}: {e}")
            return None


def analyze_teacher(
    modality: str,
    num_samples: int = 5000,
    batch_size: int = 128,
    device: Optional[str] = None,
    output_dir: str = "teacher_stats/results"
) -> Dict:
    """
    分析单个模态的教师模型
    
    Args:
        modality: 模态名称（如 'CT', 'MRI'）
        num_samples: 采样数量
        batch_size: 批次大小
        device: 计算设备
        output_dir: 输出目录
        
    Returns:
        统计结果字典
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 获取对应的教师模型名
    model_name = MODALITY_TO_MODEL.get(modality)
    if model_name is None:
        raise ValueError(f"No teacher model mapping for modality: {modality}")
    
    print(f"\n{'='*70}")
    print(f"Analyzing Teacher: {modality} -> {model_name}")
    print(f"{'='*70}")
    
    # 创建数据加载器
    try:
        data_loader = TeacherDataLoader(modality, model_name, device)
    except Exception as e:
        print(f"❌ Failed to initialize data loader: {e}")
        return None
    
    # 定义dataloader函数
    def dataloader(num_batches: int, batch_size: int):
        return data_loader.create_dataloader(num_batches, batch_size)
    
    # 创建分析器
    analyzer = TeacherAnalyzer(
        teacher_id=f"{modality}_{model_name}",
        dataloader=dataloader,
        device=device,
        output_dir=output_dir
    )
    
    # 执行分析
    try:
        stats = analyzer.collect_and_analyze(
            num_samples=num_samples,
            batch_size=batch_size,
            save_vectors=False  # 不保存原始向量以节省空间
        )
        print(f"✓ Analysis completed for {modality}")
        return stats
    except Exception as e:
        print(f"❌ Analysis failed for {modality}: {e}")
        import traceback
        traceback.print_exc()
        return None


def analyze_all_teachers(
    modalities: Optional[list] = None,
    num_samples: int = 5000,
    batch_size: int = 128,
    device: Optional[str] = None,
    output_dir: str = "teacher_stats/results"
) -> Dict[str, Dict]:
    """
    批量分析所有模态的教师模型
    
    Args:
        modalities: 要分析的模态列表，None表示分析所有
        num_samples: 每个模态的采样数量
        batch_size: 批次大小
        device: 计算设备
        output_dir: 输出目录
        
    Returns:
        {modality: stats_dict} 的字典
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 默认分析所有模态
    if modalities is None:
        modalities = list(MODALITY_TO_MODEL.keys())
    
    print("\n" + "="*70)
    print(f"Batch Teacher Analysis")
    print("="*70)
    print(f"Modalities: {modalities}")
    print(f"Samples per modality: {num_samples}")
    print(f"Batch size: {batch_size}")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    print("="*70)
    
    all_stats = {}
    
    for modality in modalities:
        stats = analyze_teacher(
            modality=modality,
            num_samples=num_samples,
            batch_size=batch_size,
            device=device,
            output_dir=output_dir
        )
        
        if stats is not None:
            all_stats[modality] = stats
    
    # 打印总结
    print("\n" + "="*70)
    print("Analysis Summary")
    print("="*70)
    for modality, stats in all_stats.items():
        if stats:
            print(f"\n{modality}:")
            print(f"  Model: {MODALITY_TO_MODEL[modality]}")
            print(f"  Samples: {stats['num_samples']}")
            print(f"  Angular Dispersion: {stats['angular_dispersion']:.6f} rad²")
            print(f"  Mean Norm: {stats.get('mean_norm', 'N/A'):.6f}")
    
    print(f"\n✓ Analysis completed for {len(all_stats)}/{len(modalities)} modalities")
    print(f"Results saved to: {output_dir}")
    print("="*70 + "\n")
    
    return all_stats


if __name__ == "__main__":

    """
        # 分析所有模态
        python teacher_stats/analyze_all_teachers.py

        # 分析特定模态
        python teacher_stats/analyze_all_teachers.py --modalities CT MRI
        python teacher_stats/analyze_all_teachers.py --modalities multi_modal CT MRI Derm

        # 仅分析 Xray (chexfound 教师, NPU)
        python teacher_stats/analyze_all_teachers.py --modalities Xray --device npu
        python teacher_stats/analyze_all_teachers.py \
            --modalities Xray \
            --num_samples 10000 \
            --batch_size 256 \
            --device npu \
            --output_dir teacher_stats/results

        # 仅分析 Xray (Unimed-L 教师, NPU)
        # 需先在 teacher_stats/data_serial.py 中将 MODALITY_TO_MODEL 设为 {'Xray': 'unimed'}
        python teacher_stats/analyze_all_teachers.py \
            --modalities Xray \
            --num_samples 10000 \
            --batch_size 256 \
            --device npu \
            --output_dir teacher_stats/results/unimed_l_xray

        # 自定义参数
        python teacher_stats/analyze_all_teachers.py \
            --modalities CT MRI US \
            --num_samples 10000 \
            --batch_size 256 \
            --device cuda \
            --output_dir teacher_stats/results
    """

    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze teacher model statistics")
    parser.add_argument(
        '--modalities',
        nargs='+',
        default=None,
        choices=['imagenet', 'multi_modal', 'CT', 'MRI', 'US', 'Derm', 'Histo', 'Xray'],
        help='Modalities to analyze (default: all)'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=10000,
        help='Number of samples per modality (default: 10000)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=256,
        help='Batch size (default: 256)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (default: auto)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='teacher_stats/results',
        help='Output directory (default: teacher_stats/results)'
    )
    
    args = parser.parse_args()
    
    # 执行分析
    analyze_all_teachers(
        modalities=args.modalities,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir
    )
