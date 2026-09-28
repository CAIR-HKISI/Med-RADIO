import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RETFound'))

import torch
import torch.nn as nn
import timm
from torchvision import transforms
import models_vit
from util.pos_embed import interpolate_pos_embed

PRETRAINED_ROOT = '/path/to/pretrained_models'


def _load_and_remap(path, ckpt_key):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    sd = raw[ckpt_key] if ckpt_key else raw
    sd = {k.replace('backbone.', ''): v for k, v in sd.items()}
    sd = {k.replace('mlp.w12.', 'mlp.fc1.'): v for k, v in sd.items()}
    sd = {k.replace('mlp.w3.', 'mlp.fc2.'): v for k, v in sd.items()}
    return sd


class RETFoundMAE(nn.Module):
    def __init__(self, pretrained_path=f'{PRETRAINED_ROOT}/retfound_mae_meh/RETFound_mae_meh.pth', freeze=True):
        super().__init__()

        self.encoder = models_vit.RETFound_mae(global_pool=False)
        sd = _load_and_remap(pretrained_path, 'model')
        self.encoder.load_state_dict(sd, strict=False)

        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder.forward_features(x)  # [B, N+1, D]
        cls_token = outputs[:, 0]
        patch_tokens = outputs[:, 1:]

        return self.fc(cls_token), self.fc(patch_tokens)


class RETFoundDINOv2(nn.Module):
    def __init__(self, pretrained_path=f'{PRETRAINED_ROOT}/retfound_dinov2_meh/RETFound_dinov2_meh.pth', freeze=True):
        super().__init__()

        self.encoder = timm.create_model(
            'vit_large_patch14_dinov2.lvd142m',
            pretrained=False,
            img_size=224,
        )
        sd = _load_and_remap(pretrained_path, 'teacher')
        interpolate_pos_embed(self.encoder, sd)
        self.encoder.load_state_dict(sd, strict=False)

        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder.forward_features(x)  # [B, N+1, D]
        cls_token = outputs[:, 0]
        patch_tokens = outputs[:, 1:]

        return self.fc(cls_token), self.fc(patch_tokens)


class RETFoundDINOv3(nn.Module):
    def __init__(self, pretrained_path=f'{PRETRAINED_ROOT}/retfound_dinov3/retfound_dinov3.pth', freeze=True):
        super().__init__()

        # ViT-L/16, same arch as MAE but trained with DINOv3 SSL
        self.encoder = models_vit.RETFound_mae(global_pool=False)
        sd = _load_and_remap(pretrained_path, 'teacher')
        interpolate_pos_embed(self.encoder, sd)
        self.encoder.load_state_dict(sd, strict=False)

        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder.forward_features(x)  # [B, N+1, D]
        cls_token = outputs[:, 0]
        patch_tokens = outputs[:, 1:]

        return self.fc(cls_token), self.fc(patch_tokens)


def get_retfound_trans():
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


if __name__ == '__main__':
    from PIL import Image
    import numpy as np

    dummy = Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))
    processor = get_retfound_trans()
    img = processor(dummy).unsqueeze(0)

    for cls_name, ModelCls in [('RETFoundMAE', RETFoundMAE), ('RETFoundDINOv2', RETFoundDINOv2), ('RETFoundDINOv3', RETFoundDINOv3)]:
        model = ModelCls()
        with torch.inference_mode():
            cls_token, patch_tokens = model(img)
        print(f"{cls_name} — cls: {cls_token.shape}, patches: {patch_tokens.shape}")
