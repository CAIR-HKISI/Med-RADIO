# """
# this is a modified version of the METER(cvpr 2022) and LLava_Med
# https://github.com/zdou0830/METER
# https://github.com/ZJUI-AI4H/Hulu-Med/tree/main/MedUniEval/models/LLava_Med
# """

# import torch
# import torch.nn as nn
# from transformers import AutoTokenizer, AutoModelForMaskedLM
# from typing import Dict, Optional, Tuple, Union
# from dataclasses import dataclass, field


# # ==================== Configuration ====================

# @dataclass
# class ModelConfig:
#     """Centralized model configuration"""
#     # Model architecture
#     text_model: str = "bert-base-uncased"
#     image_model: str = "vit_student"
#     fusion_hidden: int = 512
    
#     # Training
#     num_layers: int = 6
#     num_heads: int = 8
#     dropout: float = 0.1
    
#     # Loss weights
#     loss_weights: Dict[str, float] = field(default_factory=lambda: {
#         "mlm": 0.0, "itm": 0.0, "vqa": 0.0
#     })


# # ==================== Model Builders ====================

# def build_text(model_name: str = "bert-base-uncased") -> Tuple[AutoTokenizer, AutoModelForMaskedLM, int]:
#     """Build text encoder and tokenizer"""
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     text_encoder = AutoModelForMaskedLM.from_pretrained(model_name)
#     hidden_size = text_encoder.config.hidden_size
#     return tokenizer, text_encoder, hidden_size


# def build_image(model_name: str = "vit_student") -> Tuple[nn.Module, int]:
#     """Build image encoder with dynamic import"""
#     model_map = {
#         "vit_student": ("src.models.students.vit_student", "ViTStudent", 768),
#         "clip_student": ("src.models.students.clip_student_lincls", "CLIPStudent", 768),
#         "unimed_b": ("src.models.teachers.unimed_b", "UniMed", 512),
#         "unimed": ("src.models.teachers.unimed", "UniMed", 768),
#     } # todo: add lingshu and hulu_med
    
#     if model_name not in model_map:
#         raise ValueError(f"Unsupported model_name: {model_name}. Choose from {list(model_map.keys())}")
    
#     module_path, class_name, hidden_size = model_map[model_name]
#     module = __import__(module_path, fromlist=[class_name])
#     model_class = getattr(module, class_name)
#     model = model_class(freeze=True)
    
#     return model, hidden_size


# # ==================== Model Components ====================

# class ProjectionHead(nn.Module):
#     """Simple projection head for feature alignment"""
#     def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
#         super().__init__()
#         self.proj = nn.Sequential(
#             nn.LayerNorm(in_dim),
#             nn.Linear(in_dim, out_dim),
#             nn.GELU(),
#             nn.Dropout(dropout)
#         )
    
#     def forward(self, x):
#         return self.proj(x)


# class FusionLayer(nn.Module):
#     """Cross-modal fusion layer"""
#     def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
#         super().__init__()
#         self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout, batch_first=True)
#         self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout, batch_first=True)
#         self.norm1 = nn.LayerNorm(hidden_size)
#         self.norm2 = nn.LayerNorm(hidden_size)
#         self.ffn = nn.Sequential(
#             nn.Linear(hidden_size, hidden_size * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_size * 4, hidden_size)
#         )
    
#     def forward(self, x, y, x_mask=None, y_mask=None):
#         # Cross attention: x attends to y
#         attn_out, _ = self.cross_attn(x, y, y, key_padding_mask=y_mask)
#         x = self.norm1(x + attn_out)
        
#         # Self attention
#         attn_out, _ = self.self_attn(x, x, x, key_padding_mask=x_mask)
#         x = self.norm2(x + attn_out)
        
#         # FFN
#         x = x + self.ffn(x)
#         return x


# class CrossModalFusion(nn.Module):
#     """
#     Multi-layer cross-modal fusion module
#     A medical image and a question are encoded separately, then fused through
#     multiple interaction layers to learn joint representations.
#     """
#     def __init__(self, 
#                  image_dim: int, 
#                  text_dim: int, 
#                  hidden_dim: int = 512,
#                  num_layers: int = 4,
#                  num_heads: int = 8,
#                  dropout: float = 0.1):
#         super().__init__()
        
#         # Projections to common space
#         self.image_proj = ProjectionHead(image_dim, hidden_dim, dropout)
#         self.text_proj = ProjectionHead(text_dim, hidden_dim, dropout)
        
#         # Fusion layers
#         self.layers = nn.ModuleList([
#             FusionLayer(hidden_dim, num_heads, dropout) 
#             for _ in range(num_layers)
#         ])
        
#         # Output projections
#         # self.image_out = nn.Linear(hidden_dim, hidden_dim)
#         # self.text_out = nn.Linear(hidden_dim, hidden_dim)
        
#     def forward(self, image_features, text_features, image_mask=None, text_mask=None):
#         # Project to common space, both image and text features are cls_token, shape [B, hidden_dim]
#         image_feat = self.image_proj(image_features)
#         text_feat = self.text_proj(text_features)
        
#         # Multi-layer fusion
#         for layer in self.layers:
#             image_feat = layer(image_feat, text_feat, image_mask, text_mask)
#             text_feat = layer(text_feat, image_feat, text_mask, image_mask)
        
#         # Pool (take [CLS] token if available, else mean pool)
#         # image_pooled = image_feat[:, 0] if image_feat.size(1) > 1 else image_feat.mean(1)
#         # text_pooled = text_feat[:, 0] if text_feat.size(1) > 1 else text_feat.mean(1)
        
#         return {
#             # 'image_features': self.image_out(image_feat),
#             # 'text_features': self.text_out(text_feat),
#             'fused': torch.cat([image_feat, text_feat], dim=-1)
#         }


# # ==================== Task Heads ====================

# def build_classifier(in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
#     """Factory function for task-specific classifiers"""
#     if hidden_dim is None:
#         hidden_dim = in_dim
    
#     return nn.Sequential(
#         nn.Linear(in_dim, hidden_dim),
#         nn.LayerNorm(hidden_dim),
#         nn.GELU(),
#         nn.Dropout(0.1),
#         nn.Linear(hidden_dim, out_dim)
#     )


# class VQAClassifier(nn.Module):
#     """VQA classifier with dual-modal fusion"""
#     def __init__(self, hidden_dim: int, num_answers: int = 3129):
#         super().__init__()
#         self.classifier = build_classifier(hidden_dim * 2, num_answers)
    
#     def forward(self, fused_feat):
#         return self.classifier(fused_feat)


# # ==================== Main Model ====================

# class METERLight(nn.Module):
#     """
#     Lightweight METER implementation with clean architecture
#     Supports multiple tasks: MLM, ITM, VQA
#     """
#     def __init__(self, config: Optional[Union[Dict, ModelConfig]] = None):
#         super().__init__()
        
#         # Convert dict to config if needed
#         if isinstance(config, dict):
#             config = ModelConfig(**config)
#         elif config is None:
#             config = ModelConfig()
#         self.config = config
        
#         # Build encoders
#         self.tokenizer, self.text_encoder, text_dim = build_text(config.text_model)
#         self.image_encoder, image_dim = build_image(config.image_model)
        
#         # Fusion module
#         self.fusion = CrossModalFusion(
#             image_dim=image_dim,
#             text_dim=text_dim,
#             hidden_dim=config.fusion_hidden,
#             num_layers=config.num_layers,
#             num_heads=config.num_heads,
#             dropout=config.dropout
#         )
        
#         # Task heads (only create if needed)
#         self.heads = nn.ModuleDict()
#         if config.loss_weights.get('vqa', 0) > 0:
#             self.heads['vqa'] = VQAClassifier(config.fusion_hidden)
    
#     def forward(self, images, text_ids, text_mask=None, task=None):
#         # Encode modalities
#         image_feats = self.image_encoder(images)
#         text_outputs = self.text_encoder(text_ids, attention_mask=text_mask, output_hidden_states=True)
#         text_feats = text_outputs.hidden_states[-1]
        
#         # Fuse
#         fused = self.fusion(image_feats, text_feats)
        
#         # Task-specific outputs
#         outputs = {'fused': fused}
#         if task == 'vqa' and 'vqa' in self.heads:
#             outputs['logits'] = self.heads['vqa'](fused['fused'])
        
#         return outputs
#     def loss_vqa(self, logits, labels):
#         return nn.CrossEntropyLoss()(logits, labels)


# # ==================== Utility Functions ====================

# def init_weights(module):
#     """Weight initialization helper"""
#     if isinstance(module, (nn.Linear, nn.Embedding)):
#         module.weight.data.normal_(mean=0.0, std=0.02)
#     elif isinstance(module, nn.LayerNorm):
#         module.bias.data.zero_()
#         module.weight.data.fill_(1.0)
#     if isinstance(module, nn.Linear) and module.bias is not None:
#         module.bias.data.zero_()


# def freeze_module(module):
#     """Freeze module parameters"""
#     for param in module.parameters():
#         param.requires_grad = False
#     return module

"""
this is a modified version of the METER(cvpr 2022) and LLava_Med
https://github.com/zdou0830/METER
https://github.com/ZJUI-AI4H/Hulu-Med/tree/main/MedUniEval/models/LLava_Med
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForMaskedLM
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass, field


# ==================== Configuration ====================

@dataclass
class ModelConfig:
    """Centralized model configuration"""
    text_model:       str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    image_model:      str = "vit_student"
    pretrained_image: Optional[str] = None
    freeze_image:     bool = True
    fusion_hidden:    int = 512

    num_layers: int   = 6
    num_heads:  int   = 8
    dropout:    float = 0.1

    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "mlm": 0.0, "itm": 0.0, "vqa": 0.0
    })


# ==================== Model Builders ====================

def build_text(model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext") -> Tuple[AutoTokenizer, AutoModelForMaskedLM, int]:
    # AutoTokenizer & AutoModel automatically fetch pretrained weights
    tokenizer    = AutoTokenizer.from_pretrained(model_name)
    text_encoder = AutoModelForMaskedLM.from_pretrained(model_name)
    hidden_size  = text_encoder.config.hidden_size
    return tokenizer, text_encoder, hidden_size


def build_image(model_name: str = "vit_student", freeze_encoder: bool = True, pretrained_path: Optional[str] = None) -> Tuple[nn.Module, int]:
    if model_name == "vit_student":
        from src.models.students.vit_student_lincls import ViTStudent
        model = ViTStudent(freeze=freeze_encoder)
        hidden_size = model.encoder.config.hidden_size
    elif model_name == "clip_student":
        from src.models.students.clip_student_lincls import CLIPStudent
        model = CLIPStudent(freeze=freeze_encoder)
        hidden_size = model.encoder.config.hidden_size
    elif model_name == "siglip2":
        from src.models.teachers.siglip2 import SigLIP2
        model = SigLIP2(freeze=freeze_encoder)
        hidden_size = 1152
    elif model_name == "dinov2_vit":
        from src.models.teachers.dinov2 import DinoV2
        model = DinoV2(freeze=freeze_encoder)
        hidden_size = model.encoder.config.hidden_size
    elif model_name == "qwen3_vit":
        from src.models.students.qwen3_vit import Qwen3ViT
        model = Qwen3ViT(freeze=freeze_encoder)
        hidden_size = model.encoder.config.hidden_size
    elif model_name == "urfm":
        from src.models.teachers.urfm import URFM
        model = URFM(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "usfm":
        from src.models.teachers.usfm import USFM
        model = USFM(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "echocare":
        from src.models.teachers.echocare import EchoCare
        model = EchoCare(freeze=freeze_encoder)
        hidden_size = 2048
    elif model_name == "mri_clip":
        from src.models.teachers.mri_clip import MRICLIP
        model = MRICLIP(freeze=freeze_encoder)
        hidden_size = 512
    elif model_name == "curia":
        from src.models.teachers.curia import Curia
        model = Curia(freeze=freeze_encoder)
        hidden_size = 768   
    elif model_name == "unimed_b":
        from src.models.teachers.unimed_b import UniMed
        model = UniMed(freeze=freeze_encoder)
        hidden_size = 512
    elif model_name == "unimed":
        from src.models.teachers.unimed import UniMed
        model = UniMed(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "panderm":
        from src.models.teachers.panderm import PanDerm
        model = PanDerm(freeze=freeze_encoder)
        hidden_size = 1024
    elif model_name == "monet":
        from src.models.teachers.monet import Monet
        model = Monet(freeze=freeze_encoder)
        hidden_size = 1024
    elif model_name == "gpfm":
        from src.models.teachers.gpfm import GPFM
        model = GPFM(freeze=freeze_encoder)
        hidden_size = 1024
    elif model_name == "eyeclip":
        from src.models.teachers.eyeclip import EyeCLIP
        model = EyeCLIP(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "visionfm":
        from src.models.teachers.visionfm import VisionFM
        model = VisionFM(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "rad_dino":
        from src.models.teachers.RAD_DINO import RAD_DINO
        model = RAD_DINO(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "mmkd":
        from src.models.teachers.mmkd import MMKD
        model = MMKD(freeze=freeze_encoder)
        hidden_size = 512
    elif model_name == "mr_clip":
        from src.models.teachers.mr_clip import MR_CLIP
        model = MR_CLIP(freeze=freeze_encoder)
        hidden_size = 512
    elif model_name == "biomed_clip":
        from src.models.teachers.biomed_clip import BioMed_CLIP
        model = BioMed_CLIP(freeze=freeze_encoder)
        hidden_size = 512
    elif model_name == "pmc_clip":
        from src.models.teachers.pmc_clip import PMCCLIP
        model = PMCCLIP(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == "bmca_clip":
        from src.models.teachers.bmca_clip import BMCACLIP
        model = BMCACLIP(freeze=freeze_encoder)
        hidden_size = 768
    elif model_name == 'pubmed_clip':
        from src.models.teachers.pubmed_clip import PubMedCLIP
        model = PubMedCLIP(freeze=freeze_encoder)
        hidden_size = 768
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    if pretrained_path:
        if hasattr(model, 'encoder'):
            encoder_state = torch.load(pretrained_path, map_location='cpu')
            model.encoder.load_state_dict(encoder_state, strict=False)
            print(f"Pretrained weights loaded to model.encoder from {pretrained_path}")
        else:
            state = torch.load(pretrained_path, map_location='cpu')
            model.load_state_dict(state, strict=False)
            print(f"Pretrained weights loaded to model from {pretrained_path}")

    return model, hidden_size


# ==================== Model Components ====================

# class ProjectionHead(nn.Module):
#     def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
#         super().__init__()
#         self.proj = nn.Sequential(
#             nn.LayerNorm(in_dim),
#             nn.Linear(in_dim, out_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#         )

#     def forward(self, x):
#         return self.proj(x)


# class FusionLayer(nn.Module):
#     def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
#         super().__init__()
#         self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout, batch_first=True)
#         self.self_attn  = nn.MultiheadAttention(hidden_size, num_heads, dropout, batch_first=True)
#         self.norm1 = nn.LayerNorm(hidden_size)
#         self.norm2 = nn.LayerNorm(hidden_size)
#         self.ffn   = nn.Sequential(
#             nn.Linear(hidden_size, hidden_size * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_size * 4, hidden_size),
#         )

#     def forward(self, x, y, x_mask=None, y_mask=None):
#         attn_out, _ = self.cross_attn(x, y, y, key_padding_mask=y_mask)
#         x = self.norm1(x + attn_out)
#         attn_out, _ = self.self_attn(x, x, x, key_padding_mask=x_mask)
#         x = self.norm2(x + attn_out)
#         x = x + self.ffn(x)
#         return x


# class CrossModalFusion(nn.Module):
#     def __init__(self,
#                  image_dim:  int,
#                  text_dim:   int,
#                  hidden_dim: int = 512,
#                  num_layers: int = 4,
#                  num_heads:  int = 8,
#                  dropout:    float = 0.1):
#         super().__init__()
#         self.image_proj = ProjectionHead(image_dim, hidden_dim, dropout)
#         self.text_proj  = ProjectionHead(text_dim,  hidden_dim, dropout)
#         self.layers = nn.ModuleList([
#             FusionLayer(hidden_dim, num_heads, dropout)
#             for _ in range(num_layers)
#         ])

#     def forward(self, image_features, text_features, image_mask=None, text_mask=None):
#         image_feat = self.image_proj(image_features).unsqueeze(1)  # [B, 1, hidden]
#         text_feat  = self.text_proj(text_features)                  # [B, L, hidden]

#         for layer in self.layers:
#             image_feat = layer(image_feat, text_feat, None,         text_mask)
#             text_feat  = layer(text_feat,  image_feat, text_mask,   None)

#         img_cls = image_feat[:, 0]   # [B, hidden]
#         txt_cls = text_feat[:, 0]    # [B, hidden]

#         return {'fused': torch.cat([img_cls, txt_cls], dim=-1)}   # [B, hidden*2]


# # ==================== Task Heads ====================

# def build_classifier(in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
#     if hidden_dim is None:
#         hidden_dim = in_dim
#     return nn.Sequential(
#         nn.Linear(in_dim, hidden_dim),
#         nn.LayerNorm(hidden_dim),
#         nn.GELU(),
#         nn.Dropout(0.1),
#         nn.Linear(hidden_dim, out_dim),
#     )


# class VQAClassifier(nn.Module):
#     def __init__(self, hidden_dim: int, num_answers: int = 1):
#         super().__init__()
#         self.classifier = build_classifier(hidden_dim * 2, num_answers)

#     def forward(self, fused_feat):
#         return self.classifier(fused_feat)   # [B*4, 1]


# # ==================== Main Model ====================

# class METERLight(nn.Module):
#     def __init__(self, config: Optional[Union[Dict, ModelConfig]] = None):
#         super().__init__()
#         if isinstance(config, dict):
#             config = ModelConfig(**config)
#         elif config is None:
#             config = ModelConfig()
#         self.config = config

#         self.tokenizer, self.text_encoder, text_dim = build_text(config.text_model)
#         for param in self.text_encoder.parameters():
#             param.requires_grad = False
#         print("[INFO] Text encoder is frozen.")
#         self.image_encoder, image_dim = build_image(
#             model_name      = config.image_model,
#             freeze_encoder  = config.freeze_image,
#             pretrained_path = config.pretrained_image
#         )

#         self.fusion = CrossModalFusion(
#             image_dim  = image_dim,
#             text_dim   = text_dim,
#             hidden_dim = config.fusion_hidden,
#             num_layers = config.num_layers,
#             num_heads  = config.num_heads,
#             dropout    = config.dropout,
#         )

#         self.heads = nn.ModuleDict()
#         if config.loss_weights.get('vqa', 0) > 0:
#             self.heads['vqa'] = VQAClassifier(config.fusion_hidden)

#     def forward(self, images, text_ids, text_mask=None, task=None):
#         # ── encode ────────────────────────────────────────────
#         image_feats = self.image_encoder(images)
#         # Adapt for models returning tuple (features, aux)
#         if isinstance(image_feats, tuple):
#             image_feats = image_feats[0]
            
#         text_outputs = self.text_encoder(text_ids,
#                                          attention_mask=text_mask,
#                                          output_hidden_states=True)
#         text_feats   = text_outputs.hidden_states[-1]                          # [B, L, text_dim]

#         key_padding_mask = (text_mask == 0) if text_mask is not None else None  # [B, L] bool

#         # ── fuse ──────────────────────────────────────────────
#         fused = self.fusion(image_feats, text_feats, text_mask=key_padding_mask)

#         outputs = {'fused': fused}
#         if task == 'vqa' and 'vqa' in self.heads:
#             outputs['logits'] = self.heads['vqa'](fused['fused'])   # [B, 1]

#         return outputs

#     def loss_vqa(self, logits, labels):
#         return nn.CrossEntropyLoss()(logits, labels)


# # ==================== Utility Functions ====================

# def init_weights(module):
#     if isinstance(module, (nn.Linear, nn.Embedding)):
#         module.weight.data.normal_(mean=0.0, std=0.02)
#     elif isinstance(module, nn.LayerNorm):
#         module.bias.data.zero_()
#         module.weight.data.fill_(1.0)
#     if isinstance(module, nn.Linear) and module.bias is not None:
#         module.bias.data.zero_()


# def freeze_module(module):
#     for param in module.parameters():
#         param.requires_grad = False
#     return module

# ==================== Model Components (Lightweight Fusion) ====================

# class CosineFusionHead(nn.Module):
#     """
#     极简线性融合：仅仅做线性投影 (Linear Projection) 将图文对齐到相同维度。
#     没有 GELU，没有 Attention。纯粹测试视觉特征和文本特征的线性可分离度！
#     """
#     def __init__(self, image_dim: int, text_dim: int, hidden_dim: int = 512):
#         super().__init__()
#         self.img_proj = nn.Linear(image_dim, hidden_dim, bias=False)
#         self.txt_proj = nn.Linear(text_dim, hidden_dim, bias=False)
#         # Learnable temperature parameter (like CLIP)
#         import numpy as np
#         self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

#     def forward(self, image_features, text_features, **kwargs):
#         # 1. 提取各模态的全局特征向量
#         img_cls = image_features              # [B, image_dim]
#         txt_cls = text_features[:, 0]         # [B, text_dim] (BERT CLS token)
        
#         # 2. 纯线性投影到同一潜空间
#         img_emb = self.img_proj(img_cls)      # [B, hidden_dim]
#         txt_emb = self.txt_proj(txt_cls)      # [B, hidden_dim]
        
#         # 3. L2 归一化后计算余弦相似度
#         img_emb = nn.functional.normalize(img_emb, dim=-1)
#         txt_emb = nn.functional.normalize(txt_emb, dim=-1)
        
#         score = (img_emb * txt_emb).sum(dim=-1, keepdim=True) # [B, 1] 标量分数
        
#         # 4. 乘以温度系数放大 logits
#         score = score * self.logit_scale.exp()
        
#         return {'logits': score}

class CosineFusionHead(nn.Module):
    """
    终极纯净版：完全没有任何文本可学习参数。
    只负责将图像对齐到被严格冻结的 PubMedBERT 空间。
    """
    def __init__(self, image_dim: int, text_dim: int, hidden_dim: int = 512):
        super().__init__()
        # 把图像投射到 PubMedBERT 对应的绝对维度（通常是768）
        # bias=False 是核心！防止模型利用常数偏置项死记硬背选项偏移！
        self.img_proj = nn.Linear(image_dim, text_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.ones([]) * 4.0)

    def forward(self, *args, **kwargs):
        pass

class ShallowMLPHead(nn.Module):
    """
    浅层多层感知机：只用一层隐藏层做简单的特征映射。
    作为备选方案（如果 CosineFusionHead 太难收敛，可以退回到这个）。
    """
    def __init__(self, image_dim: int, text_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(image_dim + text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)  # 输出标量分数
        )

    def forward(self, image_features, text_features, **kwargs):
        img_cls = image_features              # [B, image_dim]
        txt_cls = text_features[:, 0]         # [B, text_dim]
        fused = torch.cat([img_cls, txt_cls], dim=-1)  # 拼接
        score = self.classifier(fused)        # [B, 1]
        return {'logits': score}


# ==================== Main Model ====================

class METERLight(nn.Module):
    """
    剥离了重型 Attention 的评估探针模型（Probing Model）。
    """
    def __init__(self, config: Optional[Union[Dict, ModelConfig]] = None):
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig(**config)
        elif config is None:
            config = ModelConfig()
        self.config = config

        # 1. 文本编码器 (Frozen)
        self.tokenizer, self.text_encoder, text_dim = build_text(config.text_model)
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        print("[INFO] Text encoder is strictly frozen.")
        
        # 2. 图像编码器 (Usually frozen for linear probe)
        self.image_encoder, image_dim = build_image(
            model_name      = config.image_model,
            freeze_encoder  = config.freeze_image,
            pretrained_path = config.pretrained_image
        )

        # 3. 极简融合层 (取代了过去的 6层 Attention)
        # 你可以通过改这一行在 CosineFusionHead 和 ShallowMLPHead 之间切换
        self.fusion = CosineFusionHead(
            image_dim  = image_dim,
            text_dim   = text_dim,
            hidden_dim = config.fusion_hidden
        )
        
        print(f"[INFO] Using lightweight fusion: {self.fusion.__class__.__name__}")

    def forward(self, images, text_ids, text_mask=None, task=None):
        # ── encode ────────────────────────────────────────────
        image_feats = self.image_encoder(images)
        if isinstance(image_feats, tuple):
            image_feats = image_feats[0]
            
        text_outputs = self.text_encoder(text_ids,
                                         attention_mask=text_mask,
                                         output_hidden_states=True)
        text_feats   = text_outputs.hidden_states[-1]  # [B, L, text_dim]

        # ── fuse & score ──────────────────────────────────────
        # 返回结果字典内部直接包含了 'logits' 计算
        outputs = self.fusion(image_feats, text_feats)

        return outputs

    def loss_vqa(self, logits, labels):
        return nn.CrossEntropyLoss()(logits, labels)


# ==================== Utility Functions ====================

def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()

def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False
    return module