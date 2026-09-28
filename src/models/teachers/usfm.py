import torch
import torch.nn as nn
import torchvision.transforms as T
import sys
import os
import logging

# Add the path to USFM module (it's in the same directory)
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from USFM.vision_transformer import build_vit, build_vit_no_logger


class USFM(nn.Module):
    def __init__(self, 
                 pretrained_path="/path/to/weights_or_project/src/pretrained_models/usfm/USFM_latest.pth", 
                 freeze=True, 
                 ):
        super().__init__()
        
        
        # Model configuration based on vit.yaml
        self.model_cfg = {
            'type': 'vit',
            'num_classes': 1000,  # Will be replaced by Identity layer
            'backbone': {
                'pretrained': pretrained_path
            },
            'name': 'vit-b',
            'in_chans': 3,
            'patch_size': 16,
            'embed_dim': 768,
            'depth': 12,
            'num_heads': 12,
            'mlp_ratio': 4,
            'qkv_bias': True,
            'attn_drop_rate': 0.0,
            'drop_path_rate': 0.1,
            'init_values': 0.1,
            'use_abs_pos_emb': False,
            'use_rel_pos_bias': True,
            'use_shared_rel_pos_bias': False,
            'use_mean_pooling': True,
            'pretrained': pretrained_path is not None
        }
        
        # Build the vision transformer using the official build function
        # self.encoder = build_vit(type('ModelCfg', (), model_cfg)(), logger)
        self.encoder = build_vit_no_logger(self.model_cfg)
        
    
        # Replace the classification head with identity
        self.fc = nn.Identity()
        self.encoder.head = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        
        # Use the encoder's forward_features method to get features before classification
        cls_token, patch_tokens = self.encoder.forward_features(x)
        
        return self.fc(cls_token), self.fc(patch_tokens)  # two-level output


def get_usfm_trans():
    return T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
        # T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = USFM()
    processor = get_usfm_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shape: {outputs.shape}")