"""
Dry run test script - validates code flow without real datasets.
Uses synthetic data to test the training pipeline.

Usage:
    python scripts/test_dry_run.py --config configs/experiment/setting2_medical_only.yaml
    python scripts/test_dry_run.py --config configs/experiment/setting2_medical_w_unimed.yaml
    python scripts/test_dry_run.py --config configs/experiment/setting3_natural_medical.yaml
    # multi-GPU (accelerate):
    accelerate launch --multi_gpu --num_processes 4 scripts/test_dry_run.py --config configs/experiment/setting2_medical_only.yaml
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
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from diffusers.optimization import get_cosine_schedule_with_warmup

from src.utils.util import instantiate_from_config
from src.models.teachers.phema import TraditionalEMA
from src.trainer import DistillationTrainer



class DummyDataset(Dataset):
    """Dummy dataset that generates random images and labels."""
    
    def __init__(self, size=224, num_samples=100, dataset_name='dummy'):
        self.size = size
        self.num_samples = num_samples
        self.dataset_name = dataset_name
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random image
        image = torch.randn(3, self.size, self.size)
        # Generate dummy metadata
        return (
            self.dataset_name,
            idx,
            image,
            "",
            "",
            0,
        )


class DummyDatasetManager:
    """Mock dataset manager that creates synthetic data loaders."""
    
    def __init__(self, dataset_names, samples_per_dataset=100, seed=None, accelerator=None):
        self.dataset_names = dataset_names
        self.samples_per_dataset = samples_per_dataset
        self.seed = seed
        self.accelerator = accelerator
        
        if self.accelerator is None or self.accelerator.is_main_process:
            print(f"[DRY RUN MODE] DummyDatasetManager initialized:")
            print(f"  Datasets: {dataset_names}")
            print(f"  Fixed samples per dataset: {samples_per_dataset}")
        
    def get_combined_loader(self, epoch, size, batch_size, num_workers, is_pretrain=True):
        """Create combined data loader that yields batches from all modalities.
        
        Returns:
            combined_iter: Iterator that yields (x_enc_combined, x_dist_dict, modality_labels)
            num_batches: Number of batches per epoch
            dataset_names: List of dataset names
        """
        num_batches = self.samples_per_dataset // batch_size
        
        if self.accelerator is None or self.accelerator.is_main_process:
            print(f"\n[DRY RUN] Creating combined loader for epoch {epoch}")
            print(f"  Fixed samples per dataset: {self.samples_per_dataset}")
            print(f"  Batch size: {batch_size}")
            print(f"  Batches per epoch: {num_batches}")
        
        # Create individual loaders for each modality
        loaders = {}
        for name in self.dataset_names:
            dataset = DummyDataset(
                size=size,
                num_samples=self.samples_per_dataset,
                dataset_name=name
            )
            
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                drop_last=True,
            )

            # use accelerator to prepare loader for distributed training
            if self.accelerator is not None:
                loader = self.accelerator.prepare(loader)

            loaders[name] = loader
            if self.accelerator is None or self.accelerator.is_main_process:
                print(f"  ✓ {name}: {len(loader)} batches")
        
        # Create combined iterator
        def combined_iterator():
            iterators = {name: iter(loader) for name, loader in loaders.items()}
            
            for step in range(num_batches):
                # Collect batches from all modalities
                x_enc_list = []
                x_dist_dict = {}
                modality_labels = []
                
                for modality, iterator in iterators.items():
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        # Restart if exhausted
                        iterators[modality] = iter(loaders[modality])
                        batch = next(iterators[modality])
                    
                    dataset_key, keys, images, texts, questions, labels = batch
                    
                    # x_enc: for student encoder
                    x_enc_list.append(images)
                    
                    # x_dist: for teacher distillation
                    x_dist_dict[modality] = images
                    
                    # modality labels
                    modality_labels.extend([modality] * images.shape[0])
                
                # Concatenate all modality batches
                x_enc_combined = torch.cat(x_enc_list, dim=0)
                
                yield x_enc_combined, x_dist_dict, modality_labels
        
        return combined_iterator(), num_batches, self.dataset_names


def parse_args():
    parser = argparse.ArgumentParser(description="Dry Run Test")
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--samples', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--image-size', type=int, default=224)
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file with reference resolution."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load student config
    if 'student' in config and 'config_path' in config['student']:
        student_config_path = config['student']['config_path']
        with open(student_config_path, 'r') as f:
            student_config = yaml.safe_load(f)
        config['student'].update(student_config)
    
    # Load teacher configs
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
    
    # Load three-layer teacher structure
    if 'imagenet_teacher' in config and 'config_path' in config['imagenet_teacher']:
        teacher_config_path = config['imagenet_teacher']['config_path']
        with open(teacher_config_path, 'r') as f:
            teacher_config = yaml.safe_load(f)
        # Merge weight
        teacher_config.update({k: v for k, v in config['imagenet_teacher'].items() if k != 'config_path'})
        config['imagenet_teacher'] = teacher_config
    
    if 'medical_general_teacher' in config and 'config_path' in config['medical_general_teacher']:
        teacher_config_path = config['medical_general_teacher']['config_path']
        with open(teacher_config_path, 'r') as f:
            teacher_config = yaml.safe_load(f)
        # Merge weights dict
        teacher_config.update({k: v for k, v in config['medical_general_teacher'].items() if k != 'config_path'})
        config['medical_general_teacher'] = teacher_config
    
    if 'medical_specific_teachers' in config:
        config['medical_specific_teachers'] = load_teacher_configs(config['medical_specific_teachers'])
    
    # Override for dry run
    config['experiment_name'] = f"dry_run_{config.get('experiment_name', 'test')}"
    
    return config


def create_model(config):
    """Create student model from config."""
    model_config = config.get('student', {})
    
    # Collect teacher output dimensions from three-layer structure
    # Layer 1: ImageNet teacher
    general_dims = []
    if 'imagenet_teacher' in config:
        imagenet_dim = config['imagenet_teacher'].get('output_cls_dim')
        if imagenet_dim:
            general_dims.append(imagenet_dim)
    
    # Layer 2 & 3: Medical general + specific teachers
    medical_dims = []
    if 'medical_general_teacher' in config:
        medical_general_dim = config['medical_general_teacher'].get('output_cls_dim')
        if medical_general_dim:
            medical_dims.append(medical_general_dim)
    
    if 'medical_specific_teachers' in config:
        for tc in config['medical_specific_teachers']:
            dim = tc.get('output_cls_dim')
            if dim:
                medical_dims.append(dim)
    
    # Add dimensions to model params (Medencoder expects general_dims and medical_dims)
    if 'params' not in model_config:
        model_config['params'] = {}
    
    model_config['params']['z_channels'] = model_config.get('output_cls_dim', 768)
    model_config['params']['general_dims'] = general_dims
    model_config['params']['medical_dims'] = medical_dims
    
    model = instantiate_from_config(model_config)
    return model


def create_teachers(config, device, accelerator):
    """Create teacher models from three-layer config.
    
    Returns:
        imagenet_teacher: ImageNet general teacher (Layer 1)
        medical_general_teacher: Medical general teacher (Layer 2)
        medical_specific_teachers: List of modality-specific teachers (Layer 3)
        teacher_configs: Dict with teacher configs for each layer
        teacher_weights: Dict with weight configurations
    """
    if accelerator.is_main_process:
        print("\n[DRY RUN] Loading three-layer teachers...")
    
    # Layer 1: ImageNet Teacher
    imagenet_teacher = None
    imagenet_config = None
    imagenet_weight = 1.0
    
    if 'imagenet_teacher' in config:
        imagenet_cfg = config['imagenet_teacher']
        target = imagenet_cfg.get('target', 'unknown')
        if accelerator.is_main_process:
            print(f"  Layer 1 - ImageNet Teacher: {target}")
        imagenet_teacher = instantiate_from_config(imagenet_cfg).to(device)
        imagenet_teacher.eval()
        imagenet_config = imagenet_cfg
        imagenet_weight = imagenet_cfg.get('weight', 1.0)
        if accelerator.is_main_process:
            print(f"    Weight: {imagenet_weight:.3f}")
    else:
        if accelerator.is_main_process:
            print('Skipping natural general teacher (not in config)')
    
    # Layer 2: Medical General Teacher
    medical_general_teacher = None
    medical_general_config = None
    medical_general_weights = {}
    
    if 'medical_general_teacher' in config:
        med_gen_cfg = config['medical_general_teacher']
        target = med_gen_cfg.get('target', 'unknown')
        if accelerator.is_main_process:
            print(f"  Layer 2 - Medical General Teacher: {target}")
        medical_general_teacher = instantiate_from_config(med_gen_cfg).to(device)
        medical_general_teacher.eval()
        medical_general_config = med_gen_cfg
        medical_general_weights = med_gen_cfg.get('weights', {})
        if accelerator.is_main_process:
            print(f"    Per-modality weights:")
        for modality, weight in sorted(medical_general_weights.items()):
            if accelerator.is_main_process:
                print(f"      {modality}: {weight:.3f}")
    else:
        if accelerator.is_main_process:
            print('Skipping medical general teacher (not in config)')
    
    # Layer 3: Medical Specific Teachers
    medical_specific_teachers = []
    medical_specific_configs = []
    medical_specific_weights = {}
    
    if 'medical_specific_teachers' in config:
        if accelerator.is_main_process:
            print(f"  Layer 3 - Modality-Specific Teachers:")
        for teacher_cfg in config['medical_specific_teachers']:
            modality = teacher_cfg.get('modality', 'unknown')
            target = teacher_cfg.get('target', 'unknown')
            weight = teacher_cfg.get('weight', 1.0)
            if accelerator.is_main_process:
                print(f"    {modality}: {target} (weight: {weight:.3f})")
            teacher = instantiate_from_config(teacher_cfg).to(device)
            teacher.eval()
            medical_specific_teachers.append(teacher)
            medical_specific_configs.append(teacher_cfg)
            medical_specific_weights[modality] = weight
    else:
        if accelerator.is_main_process:
            print('Warning: No medical specific teachers found in config!')
    
    teacher_configs = {
        'imagenet': imagenet_config,
        'medical_general': medical_general_config,
        'medical_specific': medical_specific_configs
    }
    
    teacher_weights = {
        'imagenet_weight': imagenet_weight,
        'medical_general_weights': medical_general_weights,
        'medical_specific_weights': medical_specific_weights
    }
    
    return imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights


def main():
    args = parse_args()
    accelerator = Accelerator()
    device = accelerator.device
    

    if accelerator.is_main_process:
        print("="*80)
        print("DRY RUN MODE - Testing with synthetic data")
        print("="*80)
    
    config = load_config(args.config)
    
    # Override config with dry run parameters
    if 'training' not in config:
        config['training'] = {}
    config['training']['epochs'] = args.epochs
    
    if 'data' not in config:
        config['data'] = {}
    config['data']['batch_size'] = args.batch_size
    config['data']['image_size'] = args.image_size
    if accelerator.is_main_process:
        print(f"\nConfig: {args.config}")
        print(f"Experiment: {config.get('experiment_name', 'unnamed')}")
        print(f"Test parameters:")
        print(f"  Epochs: {args.epochs}")
        print(f"  Steps per epoch: {args.steps}")
        print(f"  Samples per dataset: {args.samples}")
        print(f"  Batch size: {args.batch_size}")
        print(f"  Image size: {args.image_size}")
        print(f"\nDevice: {device}")
        print(f"Num processes: {accelerator.num_processes}")
        print(f"Process index: {accelerator.process_index}")
    

    
    if accelerator.is_main_process:
        print("\n[DRY RUN] Creating student model...")
    
    model = create_model(config)
    
    if accelerator.is_main_process:
        print(model)
        print(f"  Model: {config['student']['target']}")
    
        if hasattr(model, 'encoder'):
            num_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad) / 1e6
        else:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"  Parameters: {num_params:.2f}M")
    
    imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights = create_teachers(config, device, accelerator)
    
    if accelerator.is_main_process:
        print(f"\nThree-layer teachers loaded:")
        print(f"  Layer 1 (ImageNet): {'✓' if imagenet_teacher else '✗'}")
        print(f"  Layer 2 (Medical General): {'✓' if medical_general_teacher else '✗'}")
        print(f"  Layer 3 (Medical Specific): {len(medical_specific_teachers)} teachers")
        
        if teacher_weights:
            print(f"\nTeacher weights:")
            print(f"  ImageNet: {teacher_weights['imagenet_weight']:.3f}")
            if teacher_weights['medical_general_weights']:
                print(f"  Medical General (per-modality):")
                for mod, w in sorted(teacher_weights['medical_general_weights'].items()):
                    print(f"    {mod}: {w:.3f}")
            if teacher_weights['medical_specific_weights']:
                print(f"  Medical Specific (per-modality):")
                for mod, w in sorted(teacher_weights['medical_specific_weights'].items()):
                    print(f"    {mod}: {w:.3f}")
    

    # Get dataset names from three-layer config
    dataset_names = config.get('data', {}).get('dataset_names')
    if not dataset_names:
        dataset_names = []
        # ImageNet from Layer 1
        if 'imagenet_teacher' in config:
            dataset_names.append('imagenet')
        # Medical modalities from Layer 2 (medical_general_teacher weights)
        if 'medical_general_teacher' in config:
            general_weights = config['medical_general_teacher'].get('weights', {})
            for mod in general_weights.keys():
                if mod not in dataset_names:
                    dataset_names.append(mod)
        # Medical modalities from Layer 3 (medical_specific_teachers)
        if 'medical_specific_teachers' in config:
            for tc in config['medical_specific_teachers']:
                mod = tc.get('modality')
                if mod and mod not in dataset_names:
                    dataset_names.append(mod)
    
    if accelerator.is_main_process: 
        print(f"\nDatasets to test: {dataset_names}")
    
    dataset_manager = DummyDatasetManager(
        dataset_names=dataset_names,
        samples_per_dataset=args.samples,
        seed=42,
        accelerator=accelerator  # Pass accelerator for distributed sampling
    )
    
    lr = config.get('training', {}).get('learning_rate', 1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
    if accelerator.is_main_process:
        print(f"\n[DRY RUN] Created optimizer with lr={lr}")
    
    total_steps = args.steps * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    if accelerator.is_main_process:
        print(f"[DRY RUN] Created scheduler: {total_steps} steps, {warmup_steps} warmup")
    
    model, optimizer, scheduler = accelerator.prepare(
        model, optimizer, scheduler
    )
    
    # Unwrap model for EMA
    unwrapped_model = accelerator.unwrap_model(model)
    ema = TraditionalEMA(unwrapped_model, halflife_Mimg=0.5)
    ema.reset()
    
    if accelerator.is_main_process:
        print(f"\n[DRY RUN] Created EMA model on device: {next(unwrapped_model.parameters()).device}")
        print("\n[DRY RUN] Creating trainer...")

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

    if accelerator.is_main_process:
        print(f"  Experiment directory: {trainer.exp_dir}")
        print("\n" + "="*80)
        print("STARTING DRY RUN TRAINING")
        print("="*80)
    
    try:
        for epoch in range(args.epochs):
            if accelerator.is_main_process:
                print(f"\n[DRY RUN] Epoch {epoch + 1}/{args.epochs}")
            
            # Get combined loader
            combined_iter, num_batches, _ = dataset_manager.get_combined_loader(
                epoch=epoch,
                size=args.image_size,
                batch_size=args.batch_size,
                num_workers=0,
                is_pretrain=True
            )
            
            # Limit to args.steps for dry run
            limited_num_batches = min(args.steps, num_batches)
            if accelerator.is_main_process:
                print(f"  Running {limited_num_batches} steps (of {num_batches} available)")
            
            # Use trainer's train_epoch_combined method
            metrics = trainer.train_epoch_combined(
                epoch=epoch,
                combined_iter=combined_iter,
                num_batches=limited_num_batches,
                dataset_names=dataset_names
            )
            
            if accelerator.is_main_process:
                print(f"\n  Epoch {epoch + 1} metrics:")
                for key, value in metrics.items():
                    print(f"    {key}: {value:.4f}")
        
        if accelerator.is_main_process:
            print("\n" + "="*80)
            print("DRY RUN COMPLETED SUCCESSFULLY! ✓")
            print("="*80)
            print("\nAll components verified:")
            print("  ✓ Config loading")
            print("  ✓ Model creation")
            print("  ✓ Teacher loading")
            print("  ✓ Balanced weights parsing")
            print("  ✓ Data pipeline")
            print("  ✓ Training loop (train_epoch_combined)")
            print("  ✓ Loss computation")
            print("  ✓ Backward pass")
            print("  ✓ Optimizer step")
            print("\nYou can now run with real data!")
        
    except Exception as e:
        if accelerator.is_main_process:
            print("\n" + "="*80)
            print("DRY RUN FAILED! ✗")
            print("="*80)
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
