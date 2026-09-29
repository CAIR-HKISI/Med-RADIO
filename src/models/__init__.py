import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Callable
import yaml

__all__ = [
    'build_model',
    'build_model_from_config_file',
    'get_model_transform',
    'get_transform_from_config',
]


def build_model(config: Dict[str, Any], device: Optional[torch.device] = None) -> nn.Module:
    """Build model from configuration with 'target' and 'params'."""
    from src.utils.util import instantiate_from_config

    model = instantiate_from_config(config)
    if device is not None:
        model = model.to(device)
    return model


def build_model_from_config_file(config_path: str, device: Optional[torch.device] = None) -> nn.Module:
    """Build model from a YAML config file path."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return build_model(config, device)


_TRANSFORM_CACHE = {}

# Default Med-RADIO teachers + students.
_TRANSFORM_LOADERS = {
    'urfm': ('src.models.teachers.urfm', 'get_urfm_trans'),
    'curia': ('src.models.teachers.curia', 'get_curia_trans'),
    'unimed': ('src.models.teachers.unimed', 'get_unimed_trans'),
    'panderm': ('src.models.teachers.panderm', 'get_panderm_trans'),
    'gpfm': ('src.models.teachers.gpfm', 'get_gpfm_trans'),
    'vit_student': ('src.models.students.vit_student', 'get_vit_student_trans'),
    'vit_b_16': ('src.models.students.vit_student', 'get_vit_student_trans'),
    'vit_l_16': ('src.models.students.vit_student', 'get_vit_student_trans'),
    'clip_student': ('src.models.students.clip_student_lincls', 'get_clip_student_trans'),
}


def get_model_transform(model_name: str) -> Optional[Callable]:
    """Return the preprocessing transform for a kept model name."""
    import importlib

    model_name = model_name.lower()
    if model_name in _TRANSFORM_CACHE:
        return _TRANSFORM_CACHE[model_name]

    if model_name not in _TRANSFORM_LOADERS:
        raise NotImplementedError(f"Transform for {model_name} is not implemented")

    module_path, fn_name = _TRANSFORM_LOADERS[model_name]
    transform = getattr(importlib.import_module(module_path), fn_name)()
    _TRANSFORM_CACHE[model_name] = transform
    return transform


def get_transform_from_config(config: Dict[str, Any]) -> Optional[Callable]:
    """Get transform from a model config's ``target`` field."""
    target = config.get('target', '')
    parts = target.split('.')
    model_name = parts[-2] if len(parts) >= 2 else parts[-1]
    return get_model_transform(model_name)


build_student_model = build_model_from_config_file
build_teacher_model = build_model_from_config_file
