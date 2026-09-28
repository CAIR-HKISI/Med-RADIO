"""
Training script with new Trainer architecture.

Usage:
    python scripts/train_new.py --config configs/experiment/setting1_natural_only.yaml
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


import torch
from accelerate import Accelerator
from diffusers.optimization import get_cosine_schedule_with_warmup
import wandb

from src.utils.util import instantiate_from_config
from src.data.data import MultiDatasetManager
from src.models.teachers.phema import TraditionalEMA
from src.trainer import DistillationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Medical Encoder Training")
    parser.add_argument('--config', type=str, default='configs/experiment/setting2_medical_only_test.yaml', help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    return parser.parse_args()



def standardize_loss_config(config):
    """优雅递归合并 loss 配置，保证 Trainer 能正确读取。"""
    import copy
    def deep_merge_dict(a, b):
        """递归合并 dict b 到 dict a"""
        for k, v in b.items():
            if k in a and isinstance(a[k], dict) and isinstance(v, dict):
                deep_merge_dict(a[k], v)
            else:
                a[k] = v
        return a

    # 字段映射表（保持向后兼容）
    key_map = {
        'mixed_losses': 'weights',  # Old name -> new name
    }
    
    # 需要合并的所有 loss 相关配置来源
    sources = []
    # 1. 顶层 loss
    if 'loss' in config and isinstance(config['loss'], dict):
        sources.append(config['loss'])
    # 2. token_config.loss (向后兼容)
    if 'token_config' in config and 'loss' in config['token_config'] and isinstance(config['token_config']['loss'], dict):
        sources.append(config['token_config']['loss'])

    # 合并所有来源
    merged = {}
    for src in sources:
        # 字段名映射
        mapped = {key_map.get(k, k): v for k, v in src.items()}
        merged = deep_merge_dict(merged, mapped)

    # 写回 config['token_config']['loss']（向后兼容）
    if 'token_config' not in config:
        config['token_config'] = {}
    config['token_config']['loss'] = merged
    return config

def load_config(config_path):
    """Load configuration from YAML file with reference resolution."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load student config if using config_path reference
    if 'student' in config and 'config_path' in config['student']:
        student_config_path = config['student']['config_path']
        with open(student_config_path, 'r') as f:
            student_config = yaml.safe_load(f)
        # Update config['student'] with loaded config (keep output_cls_dim at top level)
        config['student'].update(student_config)

    # Load teacher configs if using config_path reference
    def load_teacher_configs(teachers_list):
        loaded_teachers = []
        for teacher in teachers_list:
            if 'config_path' in teacher:
                teacher_config_path = teacher['config_path']
                with open(teacher_config_path, 'r') as f:
                    teacher_config = yaml.safe_load(f)
                # Merge other fields (modality, weight, etc)
                teacher_config.update({k: v for k, v in teacher.items() if k != 'config_path'})
                loaded_teachers.append(teacher_config)
            else:
                loaded_teachers.append(teacher)
        return loaded_teachers

    if 'general_teachers' in config:
        config['general_teachers'] = load_teacher_configs(config['general_teachers'])

    if 'medical_teachers' in config:
        config['medical_teachers'] = load_teacher_configs(config['medical_teachers'])

    # 调用标准化函数
    return standardize_loss_config(config)


def create_model(config):
    """Create student model from config."""
    model_config = config.get('student', {})
    
    # Collect teacher output dimensions from three-layer structure
    general_dims = []
    medical_dims = []
    
    # Layer 1: ImageNet teacher -> general_dims
    if 'imagenet_teacher' in config:
        dim = config['imagenet_teacher'].get('output_cls_dim')
        if dim:
            general_dims.append(dim)
    
    # Layer 2: Medical general teacher -> medical_dims (first position)
    if 'medical_general_teacher' in config:
        dim = config['medical_general_teacher'].get('output_cls_dim')
        if dim:
            medical_dims.append(dim)
    
    # Layer 3: Medical specific teachers -> medical_dims (subsequent positions)
    for tc in config.get('medical_specific_teachers', []):
        dim = tc.get('output_cls_dim')
        if dim:
            medical_dims.append(dim)
    
    # Add dimensions to model params
    if 'params' not in model_config:
        model_config['params'] = {}
    
    # z_channels = student's output_cls_dim
    model_config['params']['z_channels'] = model_config.get('output_cls_dim', 768)
    model_config['params']['general_dims'] = general_dims
    model_config['params']['medical_dims'] = medical_dims
    
    # print(f"Creating student model:")
    # print(f"  z_channels={model_config['params']['z_channels']}")
    # print(f"  general_dims={general_dims}")
    # print(f"  medical_dims={medical_dims}")
    
    return instantiate_from_config(model_config)


def create_teachers(config, device):
    """Create teacher models from three-layer config structure.
    
    Returns:
        imagenet_teacher: ImageNet general teacher (or None)
        medical_general_teacher: Medical general teacher (or None)
        medical_specific_teachers: List of modality-specific teachers
        teacher_weights: Dict with weight configurations
    """
    imagenet_teacher = None
    medical_general_teacher = None
    medical_specific_teachers = []
    teacher_weights = {
        'imagenet_weight': None,
        'medical_general_weights': {},  # {modality: weight}
        'medical_specific_weights': {}  # {modality: weight}
    }
    
    # Layer 1: ImageNet teacher
    if 'imagenet_teacher' in config:
        teacher_config = config['imagenet_teacher']
        imagenet_teacher = instantiate_from_config(teacher_config).to(device)
        imagenet_teacher.eval()
        teacher_weights['imagenet_weight'] = teacher_config.get('weight', 1.0)
    
    # Layer 2: Medical general teacher
    if 'medical_general_teacher' in config:
        teacher_config = config['medical_general_teacher']
        medical_general_teacher = instantiate_from_config(teacher_config).to(device)
        medical_general_teacher.eval()
        # Store per-modality weights
        weights = teacher_config.get('weights', {})
        if isinstance(weights, dict):
            teacher_weights['medical_general_weights'] = weights
    
    # Layer 3: Medical specific teachers
    for teacher_config in config.get('medical_specific_teachers', []):
        teacher = instantiate_from_config(teacher_config).to(device)
        teacher.eval()
        medical_specific_teachers.append(teacher)
        
        modality = teacher_config.get('modality')
        weight = teacher_config.get('weight', 1.0)
        if modality:
            teacher_weights['medical_specific_weights'][modality] = weight
    
    # Build teacher_configs for compatibility
    teacher_configs = {
        'imagenet': config.get('imagenet_teacher'),
        'medical_general': config.get('medical_general_teacher'),
        'medical_specific': config.get('medical_specific_teachers', [])
    }
    
    return imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights


def main():
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    # print(f"Loaded config from {args.config}")
    # print(f"Experiment: {config.get('experiment_name', 'unnamed')}")
    

    # Setup accelerator
    accelerator = Accelerator()
    device = accelerator.device

    # Setup wandb from config if available
    wandb_entity = config.get('wandb_entity', 'chu-zhang-centre-for-artificial-intelligence-and-robotic')
    wandb_project = config.get('wandb_project', 'med-encoder-smg')
    wandb_tags = config.get('tags', None)
    wandb_notes = config.get('wandb_notes', None)
    run = wandb.init(
        entity=wandb_entity,
        project=wandb_project,
        config=config,
        tags=wandb_tags,
        notes=wandb_notes,
    )
    
    # Create model
    model = create_model(config)
    # print(f"Created model: {config['student']['target']}")
    # print(f"Model parameters: {sum(p.numel() for p in model.encoder.parameters() if p.requires_grad) / 1e6:.2f}M")
    
    # Create three-layer teachers
    imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights = create_teachers(config, device)
    

    # Extract training parameters from new config structure
    data_cfg = config.get('data', {})
    training_cfg = config.get('training', {})
    
    # Dataset names from data.dataset_names or fallback to teacher modalities
    dataset_names = data_cfg.get('dataset_names')
    if not dataset_names:
        dataset_names = []
        if imagenet_teacher:
            dataset_names.append('imagenet')
        for tc in config.get('medical_specific_teachers', []):
            mod = tc.get('modality')
            if mod and mod not in dataset_names:
                dataset_names.append(mod)

    # Extract student model name from config (for transform selection)
    student_config = config.get('student', {})
    student_model_name = 'med_encoder'
    if 'config_path' in student_config:
        import os
        config_filename = os.path.basename(student_config['config_path']).replace('.yaml', '')
        student_model_name = config_filename

    # Get training parameters from unified config structure
    samples_per_dataset = data_cfg.get('sampling', {}).get('samples_per_dataset', 
                                                             training_cfg.get('samples_per_dataset', 10000))
    batch_size = data_cfg.get('batch_size', training_cfg.get('batch_size', 128))
    image_size = data_cfg.get('image_size', training_cfg.get('image_size', 224))
    num_workers = data_cfg.get('num_workers', training_cfg.get('num_workers', args.workers))
    
    lr = training_cfg.get('learning_rate', 1e-4)
    epochs = training_cfg.get('epochs', 100)

    # Create dataset manager
    dataset_manager = MultiDatasetManager(
        dataset_names=dataset_names or ['imagenet'],
        samples_per_dataset=samples_per_dataset,
        seed=config.get('seed', None),
        student_model_name=student_model_name
    )

    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))

    # Create scheduler
    ngpu = int(os.getenv('WORLD_SIZE', '1'))
    estimated_batches = 1000
    total_steps = estimated_batches * ngpu * epochs
    warmup_steps = int(total_steps * 0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Prepare with accelerator
    model, optimizer, scheduler = accelerator.prepare(
        model, optimizer, scheduler
    )

    # Create EMA after model is prepared and on correct device
    ema = TraditionalEMA(model, halflife_Mimg=0.5)
    ema.reset()

    # Create trainer with three-layer teacher structure
    trainer = DistillationTrainer(
        config=config,
        model=model,
        imagenet_teacher=imagenet_teacher,
        medical_general_teacher=medical_general_teacher,
        medical_specific_teachers=medical_specific_teachers,
        teacher_configs=teacher_configs,
        teacher_weights=teacher_weights,
        optimizer=optimizer,
        scheduler=scheduler,
        accelerator=accelerator,
        ema=ema,
    )

    # Start training with dataset manager (avoids catastrophic forgetting)

    trainer.train(
        dataset_manager=dataset_manager,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        resume_from=args.resume
    )

    run.finish()


if __name__ == "__main__":
    main()
