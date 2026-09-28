"""
Usage:
    # 单GPU
    python scripts/train_v1.py --config configs/experiment/setting2_medical_only.yaml

    # 多GPU（推荐）
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py \
    --config configs/experiment/setting2_medical_only.yaml \
    --num-workers 8 \
    --mixed-precision fp16
    单行：
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py --config configs/experiment/setting2_medical_only.yaml --num-workers 8 --mixed-precision fp16
    
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py --config configs/experiment/setting2_medical_only.yaml
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py --config configs/experiment/setting2_medical_w_unimed.yaml
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py --config configs/experiment/setting3_natural_medical.yaml
    # 恢复训练，暂未实现
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py \
    --config configs/experiment/setting2_medical_only.yaml \
    --resume experiments/exp_name/checkpoint_epoch_10.pth
    accelerate launch --multi_gpu --num_processes 4 scripts/train_v1.py --config configs/experiment/setting2_medical_only_unimed_2.yaml
"""

import os
os.environ['HOME'] = '/path/to/workspace'
os.environ['ASCEND_HOME'] = '/path/to/Ascend/ascend-toolkit'
os.environ['ASCEND_LOG_PATH'] = '/path/to/ascend/log'
os.environ['ASCEND_GLOBAL_LOG_LEVEL'] = '3'
os.environ['ASCEND_SLOG_PRINT_TO_STDOUT'] = '0'
os.makedirs('/path/to/ascend/log', exist_ok=True)

import sys
import argparse
import yaml
from pathlib import Path
# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
import torch
from accelerate import Accelerator
# from diffusers.optimization import get_cosine_schedule_with_warmup
from transformers import get_cosine_schedule_with_warmup

from src.utils.util import instantiate_from_config
from src.models.teachers.phema import TraditionalEMA
from src.trainer import DistillationTrainer
from src.data.data_vit import MultiDatasetManager
from src.balancing import (
    build_stream_balancer,
    infer_streams_from_teachers,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Med-Encoder Training v1")
    parser.add_argument('--config', type=str, required=True, help='Path to experiment config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--output-dir', type=str, default='./experiments', help='Output directory for experiments')
    parser.add_argument('--log-interval', type=int, default=50, help='Log every N steps')
    parser.add_argument('--save-interval', type=int, default=1, help='Save checkpoint every N epoch')
    # parser.add_argument('--eval-interval', type=int, default=1, help='Evaluate every N epochs')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--mixed-precision', type=str, default='fp16', choices=['no', 'fp16', 'bf16'], help='Mixed precision training')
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
        print("\n=== Loading Three-Layer Teachers ===")
    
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

        # ============ 准备教师模型（在 return 之前添加）============
    # if imagenet_teacher is not None:
    #     imagenet_teacher = accelerator.prepare(imagenet_teacher)
    
    # if medical_general_teacher is not None:
    #     medical_general_teacher = accelerator.prepare(medical_general_teacher)
    
    # prepared_medical_specific = []
    # for teacher in medical_specific_teachers:
    #     prepared_medical_specific.append(accelerator.prepare(teacher))
    # medical_specific_teachers = prepared_medical_specific
    
    # # 验证（调试用）
    # if accelerator.is_main_process:
    #     print("\n=== Teachers Prepared by Accelerator ===")
    #     if imagenet_teacher:
    #         print(f"  ImageNet: {next(imagenet_teacher.parameters()).device}")
    #     if medical_general_teacher:
    #         print(f"  Medical General: {next(medical_general_teacher.parameters()).device}")
    #     for i, t in enumerate(medical_specific_teachers):
    #         print(f"  Medical Specific {i}: {next(t.parameters()).device}")
    
    return imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights

def create_dataset_manager(config, accelerator):
    """Create dataset manager from config."""
    data_config = config.get('data', {})
    sampling_config = data_config.get('sampling', {})
    # Dataset names from data.dataset_names or fallback to teacher modalities
    dataset_names = data_config.get('dataset_names')
    if not dataset_names:
        # 报错，因为数据集是训练的核心，必须明确指定
        raise ValueError("No dataset names specified in config['data']['dataset_names']")
    
    dataset_manager = MultiDatasetManager(
        dataset_names=dataset_names,
        samples_per_dataset=sampling_config.get('samples_per_dataset', 100000),
        seed=data_config.get('seed', 42),
        student_model_name=config.get('student', {}).get('model_name', 'vit_b_16'),
        accelerator=accelerator  # 传入 accelerator
    )
    
    return dataset_manager, dataset_names

def create_optimizer_and_scheduler(model, config, num_training_steps, balancer=None):
    """Create optimizer and learning rate scheduler.

    If a stream balancer is provided, its learnable parameters
    (e.g. uncertainty sigmas) are added as a separate no-decay group.
    """
    training_config = config.get('training', {})
    # Optimizer
    lr = training_config.get('learning_rate', 1e-4)
    weight_decay = training_config.get('weight_decay', 0.01)
    betas = training_config.get('betas', [0.9, 0.999])

    param_groups = [{
        "params": list(model.parameters()),
        "weight_decay": weight_decay,
    }]

    if balancer is not None:
        for g in balancer.param_groups(weight_decay):
            # Skip empty groups (e.g. AdaLoss / Uniform have no learnable params)
            if len(list(g.get("params", []))) > 0:
                param_groups.append(g)

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=betas,
    )

    # Scheduler
    warmup_ratio = training_config.get('warmup_ratio', 0.1)
    warmup_steps = int(num_training_steps * warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps
    )

    return optimizer, scheduler

def main():

    import datetime
    from accelerate.utils import InitProcessGroupKwargs
    timeout = InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=7200))  # 2小时
    
    args = parse_args()
    # Initialize accelerator (logging is handled inside the trainer via
    # swanlab + a local metrics.jsonl, so no accelerator-level tracker).
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        kwargs_handlers=[timeout],
    )

    device = accelerator.device    

    # Load configuration
    config = load_config(args.config)
    advanced_config = config.get('advanced', {})
    args.save_interval = advanced_config.get('save_checkpoint_every', 1)
    # args.eval_interval = args.eval_interval or advanced_config.get('evaluate_every', 1)
    
    # Override output directory
    if args.output_dir:
        config['output_dir'] = args.output_dir
    
        # Create dataset manager
    dataset_manager, dataset_names = create_dataset_manager(config, accelerator=None)

    # 更新 dataset_manager 的 accelerator
    dataset_manager.accelerator = accelerator
    
    # ============ 现在才初始化 Accelerator ============

    
    if accelerator.is_main_process:
        print("=" * 80)
        print("MEDICAL ENCODER TRAINING")
        print("=" * 80)
        print(f"Config: {args.config}")
        print(f"Device: {device}")
        print(f"Num processes: {accelerator.num_processes}")
        print(f"Mixed precision: {args.mixed_precision}")
        if args.resume:
            print(f"Resume from: {args.resume}")

    # NOTE: swanlab is initialised inside ``BaseTrainer.setup_logging`` once
    # the trainer is constructed, with project/workspace pinned to
    # ``Med-RADIO`` / ``CHU`` and ``experiment_name`` taken from the yaml.
    # No external tracker init is needed here.

    # Create student model
    if accelerator.is_main_process:
        print("\n=== Creating Student Model ===")

    model = create_model(config)
    
    if accelerator.is_main_process:
        print(f"  Model: {config['student']['target']}")
        if hasattr(model, 'encoder'):
            num_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad) / 1e6
        else:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"  Parameters: {num_params:.2f}M")
    
    # Create teachers
    imagenet_teacher, medical_general_teacher, medical_specific_teachers, teacher_configs, teacher_weights = create_teachers(config, device, accelerator)
    
    if accelerator.is_main_process:
        print(f"\nThree-layer teachers loaded:")
        print(f"  Layer 1 (ImageNet): {'✓' if imagenet_teacher else '✗'}")
        print(f"  Layer 2 (Medical General): {'✓' if medical_general_teacher else '✗'}")
        print(f"  Layer 3 (Medical Specific): {len(medical_specific_teachers)} teachers")



    # Calculate training steps
    
    data_config = config.get('data', {})
    training_config = config.get('training', {})
    epochs = training_config.get('epochs', 10)
    batch_size = data_config.get('batch_size', 16)
    image_size = data_config.get('image_size', 224)

    # Calculate steps_per_epoch from samples_per_dataset
    samples_per_dataset = data_config.get('sampling', {}).get('samples_per_dataset', 180000)
    num_datasets = len(data_config.get('dataset_names', []))
    total_samples = samples_per_dataset * num_datasets 


    # ------------------------------------------------------------------ #
    # Training-step accounting (must happen BEFORE building the optimizer
    # so we can size the warmup/cosine schedule).
    # ------------------------------------------------------------------ #
    ngpu = accelerator.num_processes
    global_batch_size = batch_size * ngpu
    # Each rank sees ~ total_samples / ngpu samples; tqdm and the trainer
    # use this for progress bars.
    steps_per_epoch = max(1, total_samples // max(1, global_batch_size))
    total_training_steps = steps_per_epoch * epochs

    # ------------------------------------------------------------------ #
    # Build stream-level multi-teacher loss balancer.
    # ------------------------------------------------------------------ #
    loss_cfg = config.get('loss', config.get('token_config', {}).get('loss', {}))
    balancer_cfg = dict(loss_cfg.get('balancer', {})) or {}
    balancer_name = balancer_cfg.pop('name', 'uniform')

    stream_names, static_weights = infer_streams_from_teachers(
        teacher_configs=teacher_configs,
        teacher_weights=teacher_weights,
        has_imagenet=imagenet_teacher is not None,
        has_medical_general=medical_general_teacher is not None,
    )
    if balancer_name == 'uniform' and 'weights' not in balancer_cfg:
        balancer_cfg['weights'] = static_weights

    balancer = build_stream_balancer(balancer_name, stream_names, **balancer_cfg)
    balancer = balancer.to(device)
    if accelerator.is_main_process:
        print(f"\n=== Stream Balancer ===")
        print(f"  Type: {balancer_name}")
        for n in stream_names:
            print(f"    - {n}  (static_weight={static_weights[n]:.3f})")

    # Create optimizer and scheduler (balancer params merged in).
    optimizer, scheduler = create_optimizer_and_scheduler(
        model, config, total_training_steps, balancer=balancer,
    )

    if accelerator.is_main_process:
        print(f"\n=== Training Configuration ===")
        print(f"Epochs: {epochs}")
        print(f"Number of datasets: {num_datasets}")
        print(f"Samples per dataset: {samples_per_dataset}")
        print(f"Total samples: {total_samples}")
        print(f"Batch size per GPU: {batch_size}")
        print(f"Global batch size: {global_batch_size}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Total training steps: {total_training_steps}")

    # Prepare for distributed training (include balancer so DDP wraps any
    # learnable parameters and buffers stay in sync across ranks).
    model, balancer, optimizer, scheduler = accelerator.prepare(
        model, balancer, optimizer, scheduler,
    )

    # Create EMA (using unwrapped model for multi-GPU compatibility)
    unwrapped_model = accelerator.unwrap_model(model)
    ema = TraditionalEMA(unwrapped_model, halflife_Mimg=0.5)
    ema.reset()

    # Create trainer
    if accelerator.is_main_process:
        print("\n=== Initializing Trainer ===")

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
        balancer=balancer,
    )

    if accelerator.is_main_process:
        print(f"  Experiment directory: {trainer.exp_dir}")
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
        if accelerator.is_main_process:
            print(f"Resumed from epoch {start_epoch}")

    # Training loop
    if accelerator.is_main_process:
        print("\n" + "="*80)
        print("STARTING TRAINING")
        print("="*80)
    
    try:
        for epoch in range(start_epoch, epochs):
            if accelerator.is_main_process:
                print(f"\nEpoch {epoch + 1}/{epochs}")
            accelerator.wait_for_everyone()
            # Get combined loader
            combined_iter, num_batches, _ = dataset_manager.get_combined_loader(
                epoch=epoch,
                size=image_size,
                batch_size=batch_size,
                num_workers=args.num_workers,
                is_pretrain=True
            )
            accelerator.wait_for_everyone()
            # Train one epoch
            train_metrics = trainer.train_epoch_combined(
                epoch=epoch,
                combined_iter=combined_iter,
                num_batches=num_batches,
                dataset_names=dataset_names
            )
            accelerator.wait_for_everyone()
            # Log metrics (only main process)
            if accelerator.is_main_process:
                print(f"\nEpoch {epoch + 1} Results:")
                for key, value in train_metrics.items():
                    print(f"  {key}: {value:.6f}")

                # Epoch-level metrics through the trainer's swanlab + jsonl
                # sinks (step is the global step at epoch end).
                trainer.log_metrics(
                    {"epoch": epoch + 1,
                     **{f"train_epoch/{k}": v for k, v in train_metrics.items()}},
                    step=trainer.global_step,
                )
            
            # Save checkpoint
            if (epoch + 1) % args.save_interval == 0 or epoch == epochs - 1:
                if accelerator.is_main_process:
                    extra_state = {}
                    if ema is not None:
                        extra_state['ema'] = ema.state_dict()
                    trainer.save_checkpoint(epoch, extra_state=extra_state)
                    print(f"Checkpoint saved at epoch {epoch + 1}")
            
            # Wait for all processes
            accelerator.wait_for_everyone()
    
    except KeyboardInterrupt:
        if accelerator.is_main_process:
            print("\nTraining interrupted by user")
            extra_state = {}
            if ema is not None:
                extra_state['ema'] = ema.state_dict()
            trainer.save_checkpoint(epoch, extra_state=extra_state, prefix='interrupted_')
            print("Emergency checkpoint saved")

    except Exception as e:
        if accelerator.is_main_process:
            print(f"\nTraining failed with error: {e}")
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    finally:
        # swanlab + metrics.jsonl are closed inside the trainer; nothing
        # to do here.
        pass
    
    # Training completed
    if accelerator.is_main_process:
        print("\n" + "="*80)
        print("TRAINING COMPLETED SUCCESSFULLY! ✓")
        print("="*80)
        print(f"Total epochs: {epochs}")
        print(f"Final checkpoint saved in: {trainer.exp_dir}")
        



if __name__ == "__main__":
    main()