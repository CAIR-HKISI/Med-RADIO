import torch
import torch.nn as nn
import torchvision.transforms as T
import sys
import os

# Add the path to URFM module (it's in the same directory)
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import URFM.models_vit as models_vit
from URFM.pos_embed import interpolate_pos_embed


class Ultra_FM(nn.Module):
    def __init__(self, pretrained_path='/path/to/pretrained_models/pretrained_ultrafedfm/log_2024-07-16_13_53_08/checkpoint.pth', 
                 freeze=True, model_name="vit_base_patch16"):
        super().__init__()
        
        self.encoder = models_vit.__dict__[model_name](
            num_classes=1000,
            drop_path_rate=0.0,
            global_pool=True,
        )
        
        self.processor = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if pretrained_path is not None:
            self._load_pretrained_weights(pretrained_path)
            print(f"Loaded URFM pretrained weights from {pretrained_path}")
        
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def _load_pretrained_weights(self, pretrained_path):
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            checkpoint_model = checkpoint['state_dict']
        elif 'model' in checkpoint:
            checkpoint_model = checkpoint['model']
        else:
            checkpoint_model = checkpoint
        
        checkpoint_model = {k.replace("encoder.", "").replace("module.", ""): v for k, v in checkpoint_model.items()}
        
        state_dict = self.encoder.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                del checkpoint_model[k]
        
        interpolate_pos_embed(self.encoder, checkpoint_model)
        self.encoder.load_state_dict(checkpoint_model, strict=False)
    
    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        

        # Extract features before global_pool logic
        B = x.shape[0]
        x = self.encoder.patch_embed(x)
            
        cls_tokens = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.encoder.pos_embed
        x = self.encoder.pos_drop(x)
            
        for blk in self.encoder.blocks:
            x = blk(x)
            
        # Extract cls_token and patch_tokens directly after blocks
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        # print(cls_token.shape, patch_tokens.shape)  # torch.Size([1, 768]) torch.Size([1, 196, 768])  # 注释掉，避免训练日志冗余
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_ultrafm_trans():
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

    model = Ultra_FM()
    processor = get_ultrafm_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")