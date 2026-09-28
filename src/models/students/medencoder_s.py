import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

# from src.models.students.qwen25_vit import Qwen25ViT
# from src.models.teachers.siglip2 import SigLIP2 
from src.utils.util import get_obj_from_str



def load_state_dict(model, checkpoint_state_dict):
    model_state_dict = model.state_dict()
    loaded = []
    for k in list(checkpoint_state_dict.keys()):
        if k in model_state_dict:
            model_param = model_state_dict[k]
            # shape mismatch
            shape_model = tuple(model_param.shape)
            shape_checkpoint = tuple(checkpoint_state_dict[k].shape)
            if shape_model != shape_checkpoint:
                checkpoint_state_dict.pop(k)
            else:
                loaded.append(k)

    msg = model.load_state_dict(checkpoint_state_dict, strict=False)
    print(msg)
    return loaded


def build_mlp(hidden_size, projector_dim, z_dim):
    return torch.nn.Sequential(
        nn.Linear(hidden_size, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, z_dim))

# def build_mlp(hidden_size, projector_dim, z_dim):
#     layers = nn.Sequential(
#         nn.Linear(hidden_size, projector_dim),
#         nn.SiLU(),
#         nn.Linear(projector_dim, projector_dim),
#         nn.SiLU(),
#         nn.Linear(projector_dim, z_dim))
    
#     # 零初始化最后一层 - 关键改进
#     nn.init.zeros_(layers[-1].weight)
#     nn.init.zeros_(layers[-1].bias)
    
#     return layers

# def build_mlp(hidden_size, projector_dim, z_dim):
#     layers = nn.Sequential(
#         nn.LayerNorm(hidden_size),  # 添加
#         nn.Linear(hidden_size, projector_dim),
#         nn.SiLU(),
#         nn.LayerNorm(projector_dim),  # 添加
#         nn.Linear(projector_dim, projector_dim),
#         nn.SiLU(),
#         nn.Linear(projector_dim, z_dim))
    
#     nn.init.zeros_(layers[-1].weight)
#     nn.init.zeros_(layers[-1].bias)
    
#     return layers


class Medencoder(nn.Module):
    def __init__(self, enc_type, enc_config, z_channels, general_dims, medical_dims):
        super().__init__()

        # translators for distillation
        self.general_projectors = torch.nn.ModuleList([build_mlp(z_channels, 2048, dim) for dim in general_dims])
        self.medical_projectors = torch.nn.ModuleList([build_mlp(z_channels, 2048, dim) for dim in medical_dims])

        # randomly initialize weights
        self.initialize_weights()

        # feature extraction
        self.encoder = get_obj_from_str(enc_type)(**enc_config)
        if hasattr(self.encoder, 'pooler'):
            print(">>>>>>>>>>>>>>>Del Pooler>>>>>>>>>>>>>>>>>>>>>")
            del self.encoder.pooler

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def forward(self, x4enc1, x4enc2=None):
        """Extract features from input images.
        
        Args:
            x4enc1: General domain input images
            x4enc2: Medical domain input images (optional)
            
        Returns:
            z1: Features from general domain encoder
            z2: Features from medical domain encoder (if x4enc2 provided)
            general_projections: List of projected features for general teachers
            medical_projections: List of projected features for medical teachers
        """
        # Extract features by encoder
        z1 = self.encoder(x4enc1)
        z2 = self.encoder(x4enc2) if x4enc2 is not None else None
        
        # Project features for general teachers
        general_projections = []
        for proj in self.general_projectors:
            fea_proj = proj(z1)
            general_projections.append(fea_proj)
        
        # Project features for medical teachers
        medical_projections = []
        if z2 is not None:
            for proj in self.medical_projectors:
                fea_proj = proj(z2)
                medical_projections.append(fea_proj)
        
        return general_projections, medical_projections

