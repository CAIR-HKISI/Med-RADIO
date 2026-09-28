import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Callable
from pathlib import Path
import yaml

__all__ = [
    'build_model',
    'build_model_from_config_file', 
    'get_model_transform',
    'get_transform_from_config'
]


def build_model(config: Dict[str, Any], device: Optional[torch.device] = None) -> nn.Module:
    """
    Build model from configuration.
    
    Args:
        config: Model configuration dictionary with 'target' and 'params'
        device: Device to load model onto
        
    Returns:
        Initialized model instance
    """
    from src.utils.util import instantiate_from_config
    
    model = instantiate_from_config(config)
    
    if device is not None:
        model = model.to(device)
    
    return model


def build_model_from_config_file(config_path: str, device: Optional[torch.device] = None) -> nn.Module:
    """
    Build model from config file path.
    
    Args:
        config_path: Path to config YAML file
        device: Device to load model onto
        
    Returns:
        Initialized model
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return build_model(config, device)


# Global cache for transforms to avoid recreating models
_TRANSFORM_CACHE = {}

def get_model_transform(model_name: str) -> Optional[Callable]:
    """
    Get transform function for a specific model by name.
    Uses caching to avoid recreating models multiple times.
    
    Args:
        model_name: Model name (e.g., 'dinov2', 'urfm', 'gpfm')
        
    Returns:
        Transform callable or None if model uses processor
        
    Example:
        transform = get_model_transform('urfm')
        transformed_img = transform(pil_image)
    """
    model_name = model_name.lower()
    
    # Check cache first
    if model_name in _TRANSFORM_CACHE:
        return _TRANSFORM_CACHE[model_name]
    # ******************************************************** # 
    # Natural domain teachers
    if model_name == 'dinov2':
        from src.models.teachers.dinov2 import get_dinov2_trans
        transform = get_dinov2_trans()
    
    elif model_name == 'dinov3':
        from src.models.teachers.dinov3 import get_dinov3_trans
        transform = get_dinov3_trans()
    
    elif model_name == 'siglip2':
        from src.models.teachers.siglip2 import get_siglip2_trans
        transform = get_siglip2_trans()
    
    # ******************************************************** # 
    # Medical domain teachers - Ultrasound
    elif model_name == 'urfm':
        from src.models.teachers.urfm import get_urfm_trans
        transform = get_urfm_trans()
    
    elif model_name == 'usfm':
        from src.models.teachers.usfm import get_usfm_trans
        transform = get_usfm_trans()
    
    elif model_name == 'echocare':
        from src.models.teachers.echocare import get_echocare_trans
        transform = get_echocare_trans()
    elif model_name == 'ultrafm':
        from src.models.teachers.ultra_fm import get_ultrafm_trans
        transform = get_ultrafm_trans()
    
    # Medical domain teachers - MRI
    elif model_name == 'mri_clip':
        from src.models.teachers.mri_clip import get_mri_clip_trans
        transform = get_mri_clip_trans()
    elif model_name == 'mr_clip':
        from src.models.teachers.mr_clip import get_mr_clip_trans
        transform = get_mr_clip_trans()
    
    # Medical domain teachers - MRI/CT
    elif model_name == 'curia':
        from src.models.teachers.curia import get_curia_trans
        transform = get_curia_trans()
    elif model_name == 'curia2':
        from src.models.teachers.curia2 import get_curia2_trans
        transform = get_curia2_trans()

    # Medical domain teachers - CT/X-ray/General
    elif model_name =='unimed_b':
        from src.models.teachers.unimed_b import get_unimed_b_trans
        transform = get_unimed_b_trans()
    elif model_name =='unimed':
        from src.models.teachers.unimed import get_unimed_trans
        transform = get_unimed_trans()
    elif model_name == 'mmkd':
        from src.models.teachers.mmkd import get_mmkd_trans
        transform = get_mmkd_trans()
    elif model_name == 'biomed_clip':
        from src.models.teachers.biomed_clip import get_biomed_clip_trans
        transform = get_biomed_clip_trans()
    elif model_name == 'pubmed_clip':
        from src.models.teachers.pubmed_clip import get_pubmed_clip_trans
        transform = get_pubmed_clip_trans()
    elif model_name == 'bmca_clip':
        from src.models.teachers.bmca_clip import get_bmca_clip_trans
        transform = get_bmca_clip_trans()  
    elif model_name == 'pmc_clip':
        from src.models.teachers.pmc_clip import get_pmc_clip_trans
        transform = get_pmc_clip_trans()
    
    # Medical domain teachers - Fundus
    elif model_name == 'eyeclip':
        from src.models.teachers.eyeclip import get_eyeclip_trans
        transform = get_eyeclip_trans()
    elif model_name == 'visionfm':
        from src.models.teachers.visionfm import get_visionfm_trans
        transform = get_visionfm_trans()
    
    # Medical domain teachers - Endoscopy
    elif model_name == 'endovit':
        from src.models.teachers.endovit import get_endovit_trans
        transform = get_endovit_trans()
    
    # Medical domain teachers - Dermatology
    elif model_name == 'panderm':
        from src.models.teachers.panderm import get_panderm_trans
        transform = get_panderm_trans()
    elif model_name == 'monet':
        from src.models.teachers.monet import get_monet_trans
        transform = get_monet_trans()
    
    # Medical domain teachers - Histopathology
    elif model_name == 'gpfm':
        from src.models.teachers.gpfm import get_gpfm_trans
        transform = get_gpfm_trans()
    elif model_name == "uni2":
        from src.models.teachers.uni_2 import get_uni2_trans
        transform = get_uni2_trans()
    elif model_name == 'rad_dino':
        from src.models.teachers.RAD_DINO import get_rad_dino_trans
        transform = get_rad_dino_trans()
    elif model_name == 'mstar':
        from src.models.teachers.mstar import get_mstar_trans
        transform = get_mstar_trans()
    elif model_name == 'h_optimus_1':
        from src.models.teachers.h_optimus_1 import get_h_optimus_1_trans
        transform = get_h_optimus_1_trans()
    elif model_name == 'virchow2':
        from src.models.teachers.virchow2 import get_virchow2_trans
        transform = get_virchow2_trans()
    elif model_name == 'retizero':
        from src.models.teachers.retizero import get_retizero_trans
        transform = get_retizero_trans()
    elif model_name in ('retfound_mae', 'retfound_dinov2', 'retfound_dinov3'):
        from src.models.teachers.retfound import get_retfound_trans
        transform = get_retfound_trans()
    elif model_name == 'chexfound':
        from src.models.teachers.chexfound import get_chexfound_trans
        transform = get_chexfound_trans()

    # ******************************************************** # 
    # Student models with processor
    elif model_name in ['vit_student', 'vit_b_16', 'vit_l_16']:
        from src.models.students.vit_student import get_vit_student_trans
        transform = get_vit_student_trans()
    
    # elif model_name in ['medencoder_s', 'med_encoder']:
    #     from src.models.students.qwen3_vit import get_qwen3_vit_trans
    #     transform = get_qwen3_vit_trans()
    elif model_name == 'clip_student':
        from src.models.students.clip_student_lincls import get_clip_student_trans
        transform = get_clip_student_trans()
    elif model_name == "dinov2_vit":
        from src.models.teachers.dinov2 import get_dinov2_trans
        transform = get_dinov2_trans()
    else:
        raise NotImplementedError(f"Transform for {model_name} is not implemented")
    
    # Cache the transform before returning
    _TRANSFORM_CACHE[model_name] = transform
    return transform

def get_transform_from_config(config: Dict[str, Any]) -> Optional[Callable]:
    """
    Get transform from model config.
    
    Args:
        config: Model config with 'target' field
        
    Returns:
        Transform callable or None if uses processor
        
    Example:
        config = {'target': 'src.models.teachers.urfm.URFM'}
        transform = get_transform_from_config(config)
    """
    target = config.get('target', '')
    
    # Extract model name from target path
    # e.g., 'src.models.teachers.urfm.URFM' -> 'urfm'
    parts = target.split('.')
    if len(parts) >= 2:
        model_name = parts[-2]  # Get module name, not class name
    else:
        model_name = parts[-1]
    
    return get_model_transform(model_name)


# Backward compatibility
build_student_model = build_model_from_config_file
build_teacher_model = build_model_from_config_file
