"""WebDataset loaders for modality-aligned multi-teacher distillation.

Defines shard roots (`train_dir`), modality→teacher maps, and
`MultiDatasetManager` used by online training (`scripts/train.py`).
"""

from itertools import cycle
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
# Allow truncated images in multimodal shards
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from src.models import get_model_transform
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models import get_model_transform 
from torch.utils.data import IterableDataset

from typing import Dict, Mapping, Optional

data_root = '/path/to/pretrain_data/med_radio/uni_wds'
imagenet_root = '/path/to/datasets/imagenet-1k-wds'
multi_modal_root = '/path/to/pretrain_data/med_radio/multi_wds'
train_dir = {
    'imagenet': f'{imagenet_root}/*.tar',
    'multi_modal': f'{multi_modal_root}/*.tar',
    'CT': f'{data_root}/*CT*.tar',
    'MRI': f'{data_root}/*MRI*.tar',
    'US': f'{data_root}/*US*.tar',
    'Derm': f'{data_root}/*Derm*.tar',
    'Histo': f'{data_root}/*Histo*.tar',
}


def configure_data_roots(
    *,
    uni_wds: Optional[str] = None,
    multi_wds: Optional[str] = None,
    imagenet: Optional[str] = None,
    train_dir_override: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Update global shard globs from experiment YAML / CLI.

    Prefer calling this once at process start (see ``scripts/train.py``)::

        configure_data_roots(**config["data"].get("roots", {}))
        # or: configure_data_roots(train_dir_override=config["data"]["train_dir"])

    Args:
        uni_wds: root for modality-specific shards (CT/MRI/US/Derm/Histo).
        multi_wds: root for ``multi_modal`` shards.
        imagenet: root for optional ImageNet shards.
        train_dir_override: full ``{modality: glob}`` map; wins over roots.

    Returns:
        The updated ``train_dir`` mapping.
    """
    global data_root, imagenet_root, multi_modal_root, train_dir

    if uni_wds:
        data_root = uni_wds.rstrip('/')
    if multi_wds:
        multi_modal_root = multi_wds.rstrip('/')
    if imagenet:
        imagenet_root = imagenet.rstrip('/')

    train_dir = {
        'imagenet': f'{imagenet_root}/*.tar',
        'multi_modal': f'{multi_modal_root}/*.tar',
        'CT': f'{data_root}/*CT*.tar',
        'MRI': f'{data_root}/*MRI*.tar',
        'US': f'{data_root}/*US*.tar',
        'Derm': f'{data_root}/*Derm*.tar',
        'Histo': f'{data_root}/*Histo*.tar',
    }
    if train_dir_override:
        train_dir.update(dict(train_dir_override))
    return train_dir


def apply_data_config(data_config: Optional[dict] = None) -> Dict[str, str]:
    """Apply ``data.roots`` / ``data.train_dir`` from an experiment config."""
    data_config = data_config or {}
    roots = data_config.get('roots') or {}
    return configure_data_roots(
        uni_wds=roots.get('uni_wds'),
        multi_wds=roots.get('multi_wds'),
        imagenet=roots.get('imagenet'),
        train_dir_override=data_config.get('train_dir'),
    )

train_num_records = {
    'imagenet': 1281167,
    'multi_modal': 2564596,
    'CT': 292353,
    'MRI': 672675,
    'US': 389885,
    'Derm': 401059,
    'Histo': 195966,
}

# Teacher transform key per modality (aligned with configs/experiment/distill_online.yaml).
MODALITY_TO_MODEL = {
    'imagenet': 'vit_l_16',
    'multi_modal': 'unimed',
    'CT': 'curia',
    'MRI': 'curia',
    'US': 'urfm',
    'Derm': 'panderm',
    'Histo': 'gpfm',
}

STUDENT_MODEL_MAP = {
    'vit_b_16': 'vit_b_16',
    'vit_l_16': 'vit_l_16',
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
    """Modality-stream WebDataset manager for online multi-teacher distillation."""
    
    def __init__(self, dataset_names, samples_per_dataset=100000, seed=None, student_model_name='vit_l_16', accelerator=None):
        """
        Args:
            dataset_names: modality stream names, e.g. ['CT', 'MRI', 'US'].
            samples_per_dataset: samples drawn per stream per epoch.
            seed: RNG seed for shard / sample shuffling.
            student_model_name: key for student transforms (e.g. 'vit_l_16').
            accelerator: optional Hugging Face Accelerator for rank-0 logging.
        """
        self.dataset_names = dataset_names
        self.samples_per_dataset = samples_per_dataset
        self.seed = seed if seed is not None else random.randint(0, 999999)
        self.student_model_name = student_model_name
        self.accelerator = accelerator
        
        # tar
        self.all_tars = {name: glob.glob(train_dir[name], recursive=True) for name in dataset_names}
        
        #
        for name in dataset_names:
            if len(self.all_tars[name]) == 0:
                raise ValueError(f"No tar files found for dataset '{name}' at path: {train_dir[name]}")


        # Initialization info - only print once
        if not hasattr(MultiDatasetManager, '_initialized'):
            if self.accelerator is None or self.accelerator.is_main_process:
                print(f"MultiDatasetManager initialized:")
                print(f"  Student model: {student_model_name}") # just from transform mapping
                print(f"  Samples per dataset: {samples_per_dataset}")
                print(f"  Random seed: {self.seed}")
                for name in dataset_names:
                    print(f"  {name}: {len(self.all_tars[name])} tars, "
                      f"{train_num_records[name]} total samples")
            MultiDatasetManager._initialized = True
    
    def get_loaders(self, epoch, size, batch_size, num_workers, is_pretrain=True):
        """
 epoch DataLoader
 
 Args:
 epoch (int): epoch 
 size (int): 
 batch_size (int): GPU batch size
 num_workers (int): worker 
 is_pretrain (bool): 
 
 Returns:
 dict: {dataset_name: (loader, num_batches)} 
 """
        rng = np.random.RandomState(self.seed + epoch)
        loaders = {}
        
        # batch samples_per_dataset
        ngpu = int(os.getenv('WORLD_SIZE', '1'))
        global_batch_size = batch_size * ngpu
        unified_num_batches = self.samples_per_dataset // global_batch_size
        
        print(f"\n=== Epoch {epoch}: Sampling data ===")
        print(f"  Unified samples per dataset: {self.samples_per_dataset}")
        print(f"  Unified batches per dataset: {unified_num_batches} (batch_size={batch_size}, ngpu={ngpu})")
        
        for name in self.dataset_names:
            # tar samples_per_dataset
            avg_per_tar = train_num_records[name] / len(self.all_tars[name])
            num_tars = max(1, min(
                int(np.ceil(self.samples_per_dataset / avg_per_tar)),
                len(self.all_tars[name])
            ))
            
            # tar
            selected_tars = rng.choice(
                self.all_tars[name], 
                size=num_tars, 
                replace=False
            ).tolist()
            
            estimated_samples = int(num_tars * avg_per_tar)
            print(f"  {name}: {num_tars}/{len(self.all_tars[name])} tars, "
                  f"~{estimated_samples} samples")
            
            # loader num_batches
            loader = self._create_loader(
                name, selected_tars, size, batch_size, num_workers, 
                is_pretrain, unified_num_batches
            )
            loaders[name] = (loader, unified_num_batches)
        
        return loaders
    
    # def get_combined_loader(self, epoch, size, batch_size, num_workers, is_pretrain=True):
    #     """
    # step
        
    #     Args:
    # epoch (int): epoch
    # size (int)
    # batch_size (int): GPU batch size
    # num_workers (int): worker
    # is_pretrain (bool)
            
    #     Returns:
    #         tuple: (combined_iterator, num_batches, dataset_names)
    # combined_iterator: (x_enc, x_dist_dict, modality)
    # num_batches: batch
    # dataset_names
                
    #     Example:
    #         combined_iter, num_batches, dataset_names = manager.get_combined_loader(...)
    #         for step, (x_enc, x_dist_dict, modality) in enumerate(combined_iter):
    # x_enc: (batch_size, 3, 224, 224) - student
    # x_dist_dict: {'CT': (B,3,H,W), 'MRI': (B,3,H,W), ...}
    # modality: batch
                
    #             student_feat = model(x_enc)
                
    #
    # loader num_batches
    #     dataset_names = list(loaders_dict.keys())
    #     loaders = [loader for loader, _ in loaders_dict.values()]
    # unified_num_batches = list(loaders_dict.values())[0][1]
        
    #     return combined_iterator(), unified_num_batches, dataset_names


    def get_combined_loader(self, epoch, size, batch_size, num_workers, is_pretrain=True):
        """
 
 
 wrapper generator
 """
        loaders_dict = self.get_loaders(epoch, size, batch_size, num_workers, is_pretrain)
        
        # Extract loaders and get unified batch count
        loaders = [loader for loader, _ in loaders_dict.values()]
        unified_num_batches = min(num_batches for _, num_batches in loaders_dict.values())
        
        if self.accelerator is None or self.accelerator.is_main_process:
            print(f"\n[INFO] Creating combined loader:")
            print(f"  Dataset names: {self.dataset_names}")
            print(f"  Unified batches per dataset: {unified_num_batches}")
            for name, (loader, num_batches) in loaders_dict.items():
                print(f"  {name}: {num_batches} batches")
        
        # ============ generator ============
        class CombinedLoader:
            """Wrapper enforcing exact batch count - simpler approach"""
            def __init__(self, loaders, dataset_names, num_batches):
                self.loaders = loaders
                self.dataset_names = dataset_names
                self.num_batches = num_batches
            
            def __iter__(self):
                """Iterate exactly num_batches times using zip with strict length control"""
                import torch
                import itertools
                
                # Use itertools.islice to strictly limit iteration
                limited_zip = itertools.islice(zip(*self.loaders), self.num_batches)
                
                for batches in limited_zip:
                    all_x_enc = []
                    all_x_dist = {}
                    modality_labels = []
                    
                    for name, (x_enc, x_dist) in zip(self.dataset_names, batches):
                        all_x_enc.append(x_enc)
                        all_x_dist[name] = x_dist
                        modality_labels.extend([name] * x_enc.shape[0])
                    
                    x_enc_combined = torch.cat(all_x_enc, dim=0)
                    yield x_enc_combined, all_x_dist, modality_labels
            
            def __len__(self):
                return self.num_batches
        
        combined_loader = CombinedLoader(loaders, self.dataset_names, unified_num_batches)
        
        return combined_loader, unified_num_batches, self.dataset_names
    
    def _create_loader(self, name, urls, size, batch_size, num_workers, is_pretrain, num_batches):
        """
 DataLoader
 
 Args:
 name (str): 
 urls (list): tar 
 size (int): 
 batch_size (int): batch size
 num_workers (int): worker 
 is_pretrain (bool): True=/pin_memory=True, False=/pin_memory=False
 num_batches (int): batch 
 
 Returns:
 WebLoader: 
 """
        min_scale = 0.8 if is_pretrain else 0.08
        rank = int(os.getenv('RANK', '0'))
        world_size = int(os.getenv('WORLD_SIZE', '1'))
         # ← tar world_size rank 0 shard
        if len(urls) < world_size:
            # urls
            urls = (urls * ((world_size // len(urls)) + 1))[:world_size]
            if rank == 0:
                print(f"  [WARNING] {name}: too few tars ({len(urls)}), duplicating to {world_size}")
    
        if rank == 0:
            print(f"\n[Rank {rank}/{world_size}] Creating loader for {name}:")
            print(f"  URLs: {len(urls)} tars, Batch size: {batch_size}, Workers: {num_workers}")
        #
        if rank == 0:
            print(f"\n[Rank {rank}/{world_size}] Creating {os.name} loader:")
            print(f"  URLs: {len(urls)} tars")
            print(f"  Batch size: {batch_size}")
            print(f"  Num workers: {num_workers}")
            print(f"  Expected batches: {num_batches}")
        
        # is_pretrain pin_memory
        # True False
        pin_memory = is_pretrain
        
        # transform get_modality_transforms
        trans4enc = get_modality_transforms(self.student_model_name, size, is_pretrain)
        
        # transform
        trans4dist = get_modality_transforms(name, size, is_pretrain)

        def warn_and_continue(exn):
            """:"""
            if self.accelerator is None or self.accelerator.is_main_process:
                print(f"[WARNING] Skipping corrupted sample in {name}: {exn}")
            return True

        def make_tuple(sample):
            try:
                im = sample['jpg']
                
                # RGB (RGBA)
                if not isinstance(im, Image.Image):
                    raise ValueError(f"Invalid image type: {type(im)}")
                
                if im.mode != 'RGB':
                    im = im.convert('RGB')
                
                #
                if im.size[0] < 32 or im.size[1] < 32:
                    raise ValueError(f"Image too small: {im.size}")
                
                x_enc = trans4enc(im)
                x_dist = trans4dist(im)
                return x_enc, x_dist
            except Exception as e:
                # None filter
                if self.accelerator is None or self.accelerator.is_main_process:
                    print(f"[WARNING] Failed to process sample in {name}: {e}")
                return None

        def collate(batch):
            import torch
            import numpy as np
            try:
                from transformers.image_processing_base import BatchFeature
                batch_feature_types = (BatchFeature, dict)
            except ImportError:
                batch_feature_types = (dict,)

            def get_tensor(x):
                # BatchFeature dict
                while isinstance(x, batch_feature_types) and 'pixel_values' in x:
                    x = x['pixel_values']
                # list
                if isinstance(x, list):
                    # list tensor numpy tensor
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

            x_enc = torch.cat([get_tensor(item[0]) for item in batch], dim=0)
            x_dist = torch.cat([get_tensor(item[1]) for item in batch], dim=0)
            return x_enc, x_dist

        dataset = wds.DataPipeline(
                wds.SimpleShardList(urls),
                wds.shuffle(100),
                wds.split_by_node,
                wds.split_by_worker,
                wds.tarfile_to_samples(handler=warn_and_continue),
                wds.shuffle(10000),
                wds.decode('pilrgb', handler=warn_and_continue), # PIL RGB,
                wds.map(make_tuple),
                wds.select(lambda x: x is not None))# ,
                # wds.batched(batch_size, partial=True)) # False

        # loader = wds.WebLoader(dataset, batch_size=None, collate_fn=collate,
        #         shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
        # ============ WebLoader batching ============
        loader = wds.WebLoader(
            dataset, 
            batch_size=batch_size,  # ← batch_size
            collate_fn=collate,
            shuffle=False, 
            num_workers=num_workers, 
            pin_memory=pin_memory,
            drop_last=True,  # ← batch
            persistent_workers=True if num_workers > 0 else False
        )
        


        # num_batches epoch
        loader=loader.repeat().with_epoch(num_batches)
        # return loader.with_epoch(num_batches)
        loader._length = num_batches # epoch batch
        return loader


# Smoke test when run as a script.
if __name__ == '__main__':
    import sys
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    print("=" * 60)
    print("Testing MultiDatasetManager")
    print("=" * 60)
    
  
    dataset_names = ['CT', 'MRI', 'US']
    manager = MultiDatasetManager(
        dataset_names=dataset_names,
        samples_per_dataset=200000,
        seed=42,
        student_model_name='vit_l_16'
    )
    
    print("\n" + "=" * 60)
    print("Test 1: Original get_loaders (separate iteration)")
    print("=" * 60)
    
    loaders_dict = manager.get_loaders(
        epoch=0,
        size=224,
        batch_size=8,
        num_workers=2,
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
        num_workers=2,
        is_pretrain=True
    )
    
    print(f"\nCombined loader info:")
    print(f"  Datasets: {dataset_names}")
    print(f"  Unified batches: {num_batches}")
    print(f"\nIterating first 3 steps (each step samples from ALL datasets):")
    
    for step, (x_enc_combined, x_dist_dict, modality_labels) in enumerate(combined_iter):
        if step >= 3:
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
        
