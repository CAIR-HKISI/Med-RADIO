import warnings
# Suppress PyTorch UserWarning for tensor creation from list of numpy.ndarrays
warnings.filterwarnings("ignore", message="Creating a tensor from a list of numpy.ndarrays is extremely slow.*")
import os
import glob
import random
import numpy as np
import webdataset as wds
import torch
from torch.utils.data import default_collate
import torchvision.transforms as transforms
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

try:
    from src.models import get_model_transform
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.models import get_model_transform 

data_root = '/path/to/pretrain_data/med_encoder/uni_wds'
imagenet_root = '/path/to/datasets/imagenet-1k-wds'
# multi_modal_root = '/path/to/pretrain_data/med_encoder/med_imagenet_v2_wds/multimodal' # to distill from unimed 
multi_modal_root = '/path/to/pretrain_data/med_encoder/multi_wds'
train_dir = {
    'imagenet': f'{imagenet_root}/*.tar', 
    'multi_modal': f'{multi_modal_root}/*.tar',
    'CT':      f'{data_root}/*CT*.tar', 
    'MRI':     f'{data_root}/*MRI*.tar', 
    'US':      f'{data_root}/*US*.tar',
    'Derm':      f'{data_root}/*Derm*.tar',
    'Histo':      f'{data_root}/*Histo*.tar',
    'Xray':      f'/path/to/pretrain_data/med_encoder/Xray/*Xray*.tar',
}

train_num_records = {
    'imagenet': 1281167,
    'multi_modal': 2564596, # 2564509,  # slurm version
    'CT': 292353,
    'MRI': 672675,
    'US': 389885,
    'Derm': 401059,
    'Histo': 195966, # 194560=1024*190
    'Xray': 332980, # TODO: verify with /tmp/count_xray.py
}

# Modality to model name mapping for transforms
# MODALITY_TO_MODEL = {
#     'CT': 'unimed_b',
#     'MRI': 'mri_clip',
#     'US': 'urfm',
#     'Derm': 'panderm',
#     'Histo': 'gpfm',
# }

# add imagenet
# MODALITY_TO_MODEL = {
#     'imagenet': 'vit_b_16',
#     'CT': 'unimed_b',
#     'MRI': 'mri_clip',
#     'US': 'urfm',
#     'Derm': 'panderm',
#     'Histo': 'gpfm',
# }

# analyze all sota teachers, add multimodal teacher mapping
# MODALITY_TO_MODEL = {
#     'multi_modal': 'unimed', # lp sota
#     'CT': 'curia',
#     'MRI': 'unimed', # lp sota
#     'US': 'urfm',
#     'Derm': 'unimed',
#     'Histo': 'gpfm', # lp sota
# }

# analyze unimed_b over 5 modalities 

MODALITY_TO_MODEL_0 = {
    'CT': 'biomed_clip',
    'MRI': 'biomed_clip',
    'US': 'biomed_clip',
    'Derm': 'biomed_clip',
    'Histo': 'biomed_clip',
}

MODALITY_TO_MODEL_1 = {
    'CT': 'pubmed_clip',
    'MRI': 'pubmed_clip',
    'US': 'pubmed_clip',
    'Derm': 'pubmed_clip',
    'Histo': 'pubmed_clip',
}

MODALITY_TO_MODEL_2 = {
    'CT': 'pmc_clip',
    'MRI': 'pmc_clip',
    'US': 'pmc_clip',
    'Derm': 'pmc_clip',
    'Histo': 'pmc_clip',
}

MODALITY_TO_MODEL_3 = {
    'CT': 'bmca_clip',
    'MRI': 'bmca_clip',
    'US': 'bmca_clip',
    'Derm': 'bmca_clip',
    'Histo': 'bmca_clip',
}

MODALITY_TO_MODEL_4 = {
    'CT': 'mmkd',
    'MRI': 'mmkd',
    'US': 'mmkd',
    'Derm': 'mmkd',
    'Histo': 'mmkd',
}

MODALITY_TO_MODEL_5 = {
    'CT': 'unimed_b',
    'MRI': 'unimed_b',
    'US': 'unimed_b',
    'Derm': 'unimed_b',
    'Histo': 'unimed_b',
}
MODALITY_TO_MODEL_6 = {
    'CT': 'unimed',
    'MRI': 'unimed',
    'US': 'unimed',
    'Derm': 'unimed',
    'Histo': 'unimed',
}

MODALITY_TO_MODEL_7 = {
    'CT': 'vit_l_16',
    'MRI': 'vit_l_16',
    'US': 'vit_l_16',
    'Derm': 'vit_l_16',
    'Histo': 'vit_l_16',
}

MODALITY_TO_MODEL = {'Xray': 'chexfound'} # 'Xray': 'chexfound',

# Student model name mapping (for flexible student model switching)
STUDENT_MODEL_MAP = {
    'vit_b_16': 'vit_b_16',
    'vit_l_16': 'vit_l_16',
    'med_encoder': 'med_encoder',
}


def get_modality_transforms(modality, size=224, is_pretrain=True):
    """
    Get modality-specific transforms by mapping modality to model.
    
    Args:
        modality (str): Modality name (e.g., 'CT', 'MRI', 'US') or student model name (e.g., 'vit_b_16')
        size (int): Target image size
        is_pretrain (bool): Whether in pretraining mode
        
    Returns:
        Transform callable for the corresponding model
    """
    # Try student model mapping first, then modality mapping
    model_name = STUDENT_MODEL_MAP.get(modality) or MODALITY_TO_MODEL.get(modality)
    
    if model_name is None:
        # Fallback to default ImageNet transform
        print(f"[WARNING] No model mapping for '{modality}', using default transform")
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.8 if is_pretrain else 0.08, 1.0), interpolation=3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])
    
    try:
        return get_model_transform(model_name)
    except Exception as e:
        print(f"[WARNING] Failed to get transform for {model_name}: {e}, using default")
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.8 if is_pretrain else 0.08, 1.0), interpolation=3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])


class MultiDatasetManager:
    """
    多数据源管理器：每个数据源每个 epoch 随机采样指定数量的样本
    支持模态专属 transform，适用于一对一蒸馏学习
    """
    
    def __init__(self, dataset_names, samples_per_dataset=100000, seed=None, student_model_name='vit_b_16'):
        """
        Args:
            dataset_names (list): 数据集名称列表，如 ['CT', 'MRI', 'US']
            samples_per_dataset (int): 每个数据集每个 epoch 采样的样本数
            seed (int): 随机种子，用于可重复性
            student_model_name (str): 学生模型名称，用于获取对应的transform（默认'vit_b_16'）
        """
        self.dataset_names = dataset_names
        self.samples_per_dataset = samples_per_dataset
        self.seed = seed if seed is not None else random.randint(0, 999999)
        self.student_model_name = student_model_name
        
        # 预加载所有 tar 列表
        self.all_tars = {name: glob.glob(train_dir[name]) for name in dataset_names}
        
        # Initialization info - only print once
        if not hasattr(MultiDatasetManager, '_initialized'):
            print(f"MultiDatasetManager initialized:")
            print(f"  Student model: {student_model_name}")
            print(f"  Samples per dataset: {samples_per_dataset}")
            print(f"  Random seed: {self.seed}")
            for name in dataset_names:
                print(f"  {name}: {len(self.all_tars[name])} tars, "
                      f"{train_num_records[name]} total samples")
            MultiDatasetManager._initialized = True
    
    def get_loaders(self, epoch, size, batch_size, num_workers, is_pretrain=True):
        """
        为当前 epoch 生成所有数据集的 DataLoader
        
        Args:
            epoch (int): 当前 epoch 数
            size (int): 图像大小
            batch_size (int): 每个 GPU 的 batch size
            num_workers (int): 数据加载的 worker 数量
            is_pretrain (bool): 是否预训练模式
            
        Returns:
            dict: {dataset_name: (loader, num_batches)} 的字典
        """
        rng = np.random.RandomState(self.seed + epoch)
        loaders = {}
        
        # 计算统一的 batch 数量（基于 samples_per_dataset）
        ngpu = int(os.getenv('WORLD_SIZE', '1'))
        global_batch_size = batch_size * ngpu
        unified_num_batches = self.samples_per_dataset // global_batch_size
        
        print(f"\n=== Epoch {epoch}: Sampling data ===")
        print(f"  Unified samples per dataset: {self.samples_per_dataset}")
        print(f"  Unified batches per dataset: {unified_num_batches} (batch_size={batch_size}, ngpu={ngpu})")
        
        for name in self.dataset_names:
            # 计算需要的 tar 数量（基于 samples_per_dataset）
            avg_per_tar = train_num_records[name] / len(self.all_tars[name])
            num_tars = max(1, min(
                int(np.ceil(self.samples_per_dataset / avg_per_tar)),
                len(self.all_tars[name])
            ))
            
            # 随机采样 tar
            selected_tars = rng.choice(
                self.all_tars[name], 
                size=num_tars, 
                replace=False
            ).tolist()
            
            estimated_samples = int(num_tars * avg_per_tar)
            print(f"  {name}: {num_tars}/{len(self.all_tars[name])} tars, "
                  f"~{estimated_samples} samples")
            
            # 创建 loader（使用统一的 num_batches）
            loader = self._create_loader(
                name, selected_tars, size, batch_size, num_workers, 
                is_pretrain, unified_num_batches
            )
            loaders[name] = (loader, unified_num_batches)
        
        return loaders
    
    def get_combined_loader(self, epoch, size, batch_size, num_workers, is_pretrain=True):
        """
        获取组合的数据加载器，每个 step 同时从所有数据集采样
        
        Args:
            epoch (int): 当前 epoch 数
            size (int): 图像大小
            batch_size (int): 每个 GPU 的 batch size
            num_workers (int): 数据加载的 worker 数量
            is_pretrain (bool): 是否预训练模式
            
        Returns:
            tuple: (combined_iterator, num_batches, dataset_names)
                - combined_iterator: 迭代器，每次返回 (x_enc, x_dist_dict, modality)
                - num_batches: 统一的 batch 数量
                - dataset_names: 数据集名称列表
                
        Example:
            combined_iter, num_batches, dataset_names = manager.get_combined_loader(...)
            for step, (x_enc, x_dist_dict, modality) in enumerate(combined_iter):
                # x_enc: (batch_size, 3, 224, 224) - student 输入，所有模态共享
                # x_dist_dict: {'CT': (B,3,H,W), 'MRI': (B,3,H,W), ...} - 每个教师的输入
                # modality: 当前 batch 的来源模态
                
                student_feat = model(x_enc)
                
                # 计算所有教师的损失
                for mod, x_dist in x_dist_dict.items():
                    teacher_feat = teachers[mod](x_dist)
                    loss += compute_loss(student_feat, teacher_feat)
        """
        loaders_dict = self.get_loaders(epoch, size, batch_size, num_workers, is_pretrain)
        
        # 提取 loader 和统一的 num_batches
        dataset_names = list(loaders_dict.keys())
        loaders = [loader for loader, _ in loaders_dict.values()]
        unified_num_batches = list(loaders_dict.values())[0][1]  # 所有都相同
        
        def combined_iterator():
            """组合迭代器：每个 step 从所有数据集采样，但 x_enc 只有一份"""
            import torch
            for batches in zip(*loaders):
                # batches 是一个 tuple: ((x_enc_CT, x_dist_CT), (x_enc_MRI, x_dist_MRI), ...)
                all_x_enc = []
                all_x_dist = {}
                modality_labels = []
                for name, (x_enc, x_dist) in zip(dataset_names, batches):
                    all_x_enc.append(x_enc)
                    all_x_dist[name] = x_dist
                    # Get batch size (support both tensor and list)
                    if isinstance(x_enc, torch.Tensor):
                        batch_size_curr = x_enc.shape[0]
                    else:
                        batch_size_curr = len(x_enc)
                    modality_labels.extend([name] * batch_size_curr)
                # 合并所有模态的 x_enc
                import torch
                if isinstance(all_x_enc[0], torch.Tensor):
                    x_enc_combined = torch.cat(all_x_enc, dim=0)
                elif isinstance(all_x_enc[0], dict):
                    # Merge each key separately
                    x_enc_combined = {}
                    for k in all_x_enc[0].keys():
                        x_enc_combined[k] = torch.cat([x[k] for x in all_x_enc], dim=0)
                else:
                    # all_x_enc is list of lists, flatten
                    x_enc_combined = sum(all_x_enc, [])
                yield x_enc_combined, all_x_dist, modality_labels
        
        return combined_iterator(), unified_num_batches, dataset_names
    
    def _create_loader(self, name, urls, size, batch_size, num_workers, is_pretrain, num_batches):
        """
        创建单个数据集的 DataLoader
        
        Args:
            name (str): 数据集名称
            urls (list): tar 文件路径列表
            size (int): 图像大小
            batch_size (int): batch size
            num_workers (int): worker 数量
            is_pretrain (bool): 是否预训练模式（True=训练/pin_memory=True, False=测试/pin_memory=False）
            num_batches (int): 统一的 batch 数量
            
        Returns:
            WebLoader: 配置好的数据加载器
        """
        min_scale = 0.8 if is_pretrain else 0.08
        
        # 根据 is_pretrain 决定是否使用 pin_memory
        # 训练时用 True 提高性能，测试时用 False 避免退出错误
        pin_memory = is_pretrain
        
        # 学生模型的 transform（从 get_modality_transforms 获取）
        trans4enc = get_modality_transforms(self.student_model_name, size, is_pretrain)
        print('Student model name:', self.student_model_name)
        # 教师模型的专属 transform
        print('modality name:', name)
        trans4dist = get_modality_transforms(name, size, is_pretrain)

        def make_tuple(sample):
            im = sample['jpg']
            # If student model is med_encoder, pass PIL Image for x_enc, else use transform
            # if self.student_model_name == 'med_encoder':
            #     x_enc = trans4enc(im) # im  # keep as PIL Image for med_encoder
            # else:
            x_enc = trans4enc(im)
            x_dist = trans4dist(im)
            return x_enc, x_dist

        def collate(batch):
            import torch
            import numpy as np
            try:
                from transformers.image_processing_base import BatchFeature
                batch_feature_types = (BatchFeature, dict)
            except ImportError:
                batch_feature_types = (dict,)

            def get_tensor(x):
                if isinstance(x, list):
                    x = [get_tensor(xx) for xx in x]
                    x = torch.cat(x, dim=0)
                elif isinstance(x, np.ndarray):
                    x = torch.from_numpy(x)
                elif isinstance(x, torch.Tensor):
                    pass
                else:
                    raise TypeError(f"Unsupported type in batch: {type(x)}")
                if x.dim() == 3:
                    x = x.unsqueeze(0)
                return x

            

            x_enc_list = batch[0]
            x_dist_list = batch[1]

            # 学生输入
            if isinstance(x_enc_list[0], batch_feature_types):
                pixel_values = torch.cat([x['pixel_values'] for x in x_enc_list], dim=0)
                image_grid_thw = torch.cat([x['image_grid_thw'] for x in x_enc_list], dim=0)
                x_enc = {'pixel_values': pixel_values, 'image_grid_thw': image_grid_thw}
            else:
                x_enc = torch.cat([get_tensor(x) for x in x_enc_list], dim=0)

            # 教师输入
            x_dist = torch.cat([get_tensor(x) for x in x_dist_list], dim=0)

            return x_enc, x_dist

        dataset = wds.DataPipeline(
                wds.SimpleShardList(urls),
                wds.shuffle(100),
                wds.split_by_node,
                wds.split_by_worker,
                wds.tarfile_to_samples(),
                wds.shuffle(1000),
                wds.decode('pilrgb'), # 解码为PIL RGB图像
                wds.map(make_tuple),
                wds.batched(batch_size, partial=False))

        loader = wds.WebLoader(dataset, batch_size=None, collate_fn=collate,
                shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

        # 使用统一的 num_batches 设置 epoch 长度
        return loader.repeat(2).with_epoch(num_batches)


# ==================== 测试示例 ====================
if __name__ == '__main__':
    """
    测试 MultiDatasetManager 的使用
    """
    import sys
    from pathlib import Path
    
    # 添加项目根目录到 sys.path
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    print("=" * 60)
    print("Testing MultiDatasetManager")
    print("=" * 60)
    
  
    dataset_names = ['CT', 'MRI', 'US']
    manager = MultiDatasetManager(
        dataset_names=dataset_names,
        samples_per_dataset=200000,  # 每个数据集 200k 样本
        seed=42,
        student_model_name='vit_b_16'  # 学生模型名称
    )
    
    print("\n" + "=" * 60)
    print("Test 1: Original get_loaders (separate iteration)")
    print("=" * 60)
    
    loaders_dict = manager.get_loaders(
        epoch=0,
        size=224,
        batch_size=8,
        num_workers=2,  # 测试时减少 worker
        is_pretrain=True
    )
    
    for dataset_name in dataset_names:
        loader, num_batches = loaders_dict[dataset_name]
        print(f"\n{dataset_name}:")
        print(f"  Number of batches: {num_batches}")
        
        try:
            batch_iter = iter(loader)
            x_enc, x_dist = next(batch_iter)
            print(f"  x_enc shape: {x_enc.shape}")
            print(f"  x_dist shape: {x_dist.shape}")
        except Exception as e:
            print(f"  Error loading batch: {e}")
    
    print("\n" + "=" * 60)
    print("Test 2: Combined loader (parallel iteration - RECOMMENDED)")
    print("=" * 60)
    
    combined_iter, num_batches, dataset_names = manager.get_combined_loader(
        epoch=0,
        size=224,
        batch_size=8,
        num_workers=2,  # 测试时减少 worker
        is_pretrain=True
    )
    
    print(f"\nCombined loader info:")
    print(f"  Datasets: {dataset_names}")
    print(f"  Unified batches: {num_batches}")
    print(f"\nIterating first 3 steps (each step samples from ALL datasets):")
    
    for step, (x_enc_combined, x_dist_dict, modality_labels) in enumerate(combined_iter):
        if step >= 3:  # 只测试前3步
            break
        
        print(f"\n  Step {step}:")
        print(f"    x_enc_combined: {x_enc_combined.shape} (all modalities merged)")
        print(f"    modality_labels: {modality_labels[:5]}... (first 5)")
        print(f"    x_dist per teacher:")
        for modality, x_dist in x_dist_dict.items():
            print(f"      {modality}: {x_dist.shape}")
    
    print("\n" + "=" * 60)
    print("Test completed! Use get_combined_loader() to avoid catastrophic forgetting.")
    print("=" * 60)
    print("\nKey points:")
    print("  - x_enc is merged from all modalities (single input for student)")
    print("  - x_dist has one copy per teacher (different transforms)")
    print("  - All losses computed in one step, then backprop together")
        
