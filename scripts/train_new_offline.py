"""Offline-distillation training launcher.

Mirrors ``scripts/train_new.py`` but:
  * Does NOT instantiate teacher modules; teacher features come from the
    offline cache.
  * Uses ``CachedMultiDatasetManager`` and ``OfflineDistillationTrainer``.
  * Student is auto-created via the standard ``instantiate_from_config`` if
    its target points to ``MedencoderOffline``.

Usage::

    accelerate launch scripts/train_new_offline.py \
        --config configs/experiment/setting2_medical_only_offline.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator, DistributedDataParallelKwargs
from diffusers.optimization import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cached_dataset_manager import CachedMultiDatasetManager  # noqa: E402
from src.trainer.offline_distillation_trainer import (  # noqa: E402
    OfflineDistillationTrainer,
)
from src.utils.util import instantiate_from_config  # noqa: E402
from src.balancing import build_stream_balancer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume', default=None)
    p.add_argument('--workers', type=int, default=8)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Resolve student config_path
    student = cfg.get('student', {})
    if 'config_path' in student:
        with open(student['config_path'], 'r') as f:
            sub = yaml.safe_load(f)
        # local config wins
        merged = {**sub, **{k: v for k, v in student.items() if k != 'config_path'}}
        cfg['student'] = merged
    return cfg


# def create_student(cfg: dict):
#     student_cfg = dict(cfg['student'])  # shallow copy
#     params = dict(student_cfg.get('params', {}))

#     # z_channels = student cls dim
#     params['z_channels'] = student_cfg.get('output_cls_dim', 1024)
#     # For offline trainer, we also need general/medical_dims for cls projectors.
#     general_dims = []
#     medical_dims = []
#     if 'imagenet_teacher' in cfg:
#         d = cfg['imagenet_teacher'].get('output_cls_dim')
#         if d:
#             general_dims.append(d)
#     if 'medical_general_teacher' in cfg:
#         d = cfg['medical_general_teacher'].get('output_cls_dim')
#         if d:
#             medical_dims.append(d)
#     for tc in cfg.get('medical_specific_teachers', []):
#         d = tc.get('output_cls_dim')
#         if d:
#             medical_dims.append(d)
#     params['general_dims'] = general_dims
#     params['medical_dims'] = medical_dims
#     if 'spatial_dim' in student_cfg:
#         params['spatial_dim'] = student_cfg['spatial_dim']
#     if 'enable_spatial' in student_cfg:
#         params['enable_spatial'] = student_cfg['enable_spatial']

#     student_cfg['params'] = params
#     return instantiate_from_config(student_cfg)

def create_student(cfg: dict):
    student_cfg = dict(cfg['student'])
    params = dict(student_cfg.get('params', {}))
    z_channels = student_cfg.get('output_cls_dim', 1024)
    params['z_channels'] = z_channels

    offline_cfg = cfg['offline']
    specific_names = offline_cfg['teacher_roles']['medical_specific_names']
    specific_list = cfg.get('medical_specific_teachers', [])

    teacher_dim_map = {}
    for tc in specific_list:
        mod = tc.get('modality')
        if mod and mod in specific_names:
            name = specific_names[mod]          # e.g. 'curia' for CT, 'urfm' for US
            dim = tc.get('output_cls_dim')
            if dim:
                if name not in teacher_dim_map:
                    teacher_dim_map[name] = dim
                else:
                    assert teacher_dim_map[name] == dim, f"Conflicting dims for {name}"

    teacher_names = list(teacher_dim_map.keys())
    teacher_dims = [teacher_dim_map[n] for n in teacher_names]

    params['teacher_names'] = teacher_names
    params['teacher_output_dims'] = teacher_dims

    if 'spatial_dim' in student_cfg:
        params['spatial_dim'] = student_cfg['spatial_dim']
    if 'enable_spatial' in student_cfg:
        params['enable_spatial'] = student_cfg['enable_spatial']

    student_cfg['params'] = params
    return instantiate_from_config(student_cfg)


def build_teacher_weights(cfg: dict) -> dict:
    weights = {
        'imagenet_weight': cfg.get('imagenet_teacher', {}).get('weight', 1.0),
        'medical_general_weights': cfg.get('medical_general_teacher', {}).get(
            'weights', {}
        ) or {},
        'medical_specific_weights': {},
    }
    for tc in cfg.get('medical_specific_teachers', []):
        m = tc.get('modality')
        if m:
            weights['medical_specific_weights'][m] = tc.get('weight', 1.0)
    return weights


def build_teacher_configs(cfg: dict) -> dict:
    roles = cfg.get('offline', {}).get('teacher_roles', {})
    return {
        'imagenet_name': roles.get('imagenet_name', 'vit_b_16'),
        'medical_general_name': roles.get('medical_general_name', 'unimed_b'),
        'medical_specific_names': roles.get('medical_specific_names', {}),
        'medical_specific': cfg.get('medical_specific_teachers', []),
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # ddp_kwargs = DistributedDataParallelKwargs(
    # find_unused_parameters=True,
    # static_graph=True             # ← 新增这一行
    # )
    # accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    accelerator = Accelerator()
    device = accelerator.device

    # NOTE: swanlab is initialised inside ``BaseTrainer.setup_logging`` once
    # the trainer is constructed (project/workspace pinned to
    # ``Med-RADIO`` / ``CHU``, ``experiment_name`` from yaml). No external
    # tracker init here.

    # Student
    model = create_student(cfg)

    # Data
    data_cfg = cfg.get('data', {})
    training_cfg = cfg.get('training', {})
    offline_cfg = cfg['offline']

    dataset_names = data_cfg.get('dataset_names') or list(
        offline_cfg['teachers_per_modality'].keys()
    )
    samples_per_dataset = (
        data_cfg.get('sampling', {}).get('samples_per_dataset')
        or training_cfg.get('samples_per_dataset', 100000)
    )
    batch_size = data_cfg.get('batch_size', training_cfg.get('batch_size', 64))
    image_size = data_cfg.get('image_size', training_cfg.get('image_size', 224))
    num_workers = data_cfg.get('num_workers', args.workers)

    student_model_name = 'med_encoder'
    if 'config_path' in cfg.get('student', {}):
        student_model_name = Path(cfg['student']['config_path']).stem

    dataset_manager = CachedMultiDatasetManager(
        dataset_names=dataset_names,
        feat_root=offline_cfg['feat_root'],
        teachers_per_modality=offline_cfg['teachers_per_modality'],
        samples_per_dataset=samples_per_dataset,
        seed=cfg.get('seed', None),
        student_model_name=student_model_name,
        accelerator=accelerator,
    )

    # Optimizer / scheduler
    lr = training_cfg.get('learning_rate', 1e-4)
    epochs = training_cfg.get('epochs', 20)
    weight_decay = training_cfg.get('weight_decay', 0.05)

    # ------------------------------------------------------------------ #
    # Stream-level multi-teacher balancer (mirrors the online trainer).
    # ------------------------------------------------------------------ #
    teacher_weights_dict = build_teacher_weights(cfg)
    teacher_configs_dict = build_teacher_configs(cfg)

    stream_names = []
    static_weights = {}
    if teacher_configs_dict.get('imagenet_name') and 'imagenet_teacher' in cfg:
        stream_names.append('imagenet')
        static_weights['imagenet'] = float(teacher_weights_dict['imagenet_weight'])
    if teacher_configs_dict.get('medical_general_name') and 'medical_general_teacher' in cfg:
        for m, w in teacher_weights_dict['medical_general_weights'].items():
            stream_names.append(f'medical_general_{m}')
            static_weights[f'medical_general_{m}'] = float(w)
    for tc in teacher_configs_dict.get('medical_specific', []):
        m = tc.get('modality')
        if m is None:
            continue
        stream_names.append(f'medical_specific_{m}')
        static_weights[f'medical_specific_{m}'] = float(
            teacher_weights_dict['medical_specific_weights'].get(m, 1.0)
        )

    loss_cfg = cfg.get('loss', {}) or {}
    balancer_cfg = dict(loss_cfg.get('balancer', {})) or {}
    balancer_name = balancer_cfg.pop('name', 'uniform')
    if balancer_name == 'uniform' and 'weights' not in balancer_cfg:
        balancer_cfg['weights'] = static_weights
    balancer = (
        build_stream_balancer(balancer_name, stream_names, **balancer_cfg).to(device)
        if stream_names else None
    )
    if accelerator.is_main_process and balancer is not None:
        print(f'\n=== Stream Balancer (offline) ===')
        print(f'  Type: {balancer_name}')
        for n in stream_names:
            print(f'    - {n}  (static_weight={static_weights[n]:.3f})')

    # Build optimizer with balancer parameters in a no-decay group.
    param_groups = [{
        'params': list(model.parameters()),
        'weight_decay': weight_decay,
    }]
    if balancer is not None:
        for g in balancer.param_groups(weight_decay):
            if len(list(g.get('params', []))) > 0:
                param_groups.append(g)

    optimizer = torch.optim.AdamW(
        param_groups, lr=lr, betas=(0.9, 0.99),
    )
    ngpu = int(os.getenv('WORLD_SIZE', '1'))
    estimated_batches = 1000
    total_steps = estimated_batches * ngpu * epochs
    warmup_steps = int(total_steps * 0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    if balancer is not None:
        model, balancer, optimizer, scheduler = accelerator.prepare(
            model, balancer, optimizer, scheduler
        )
    else:
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    cfg.setdefault('epochs', epochs)
    trainer = OfflineDistillationTrainer(
        config=cfg,
        model=model,
        teacher_weights=teacher_weights_dict,
        teacher_configs=teacher_configs_dict,
        optimizer=optimizer,
        scheduler=scheduler,
        accelerator=accelerator,
        balancer=balancer,
    )

    trainer.train(
        dataset_manager=dataset_manager,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        resume_from=args.resume,
    )

    # swanlab + metrics.jsonl are closed inside the trainer.


if __name__ == '__main__':
    main()
