import torch
import torch.nn as nn
from types import SimpleNamespace
from torchvision import transforms
import sys, os 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CheXFound'))

from chexfound.models import build_model_from_cfg
from chexfound.utils.config import get_cfg_from_args
from chexfound.data.transforms import make_classification_eval_transform

PRETRAINED_DIR = '/path/to/pretrained_models/chexfound'


class CheXFound(nn.Module):
    def __init__(self, pretrained_dir=PRETRAINED_DIR, freeze=True):
        super().__init__()

        args = SimpleNamespace(
            config_file=f'{pretrained_dir}/config.yaml',
            pretrained_weights=None,
            output_dir=pretrained_dir,
            opts=[],
            image_size=512,
            patch_size=16,
            n_register_tokens=4,
            n_last_blocks=1,
            return_class_token=True,
            num_classes=40,
            num_heads=8,
        )
        # Build model directly from cfg to avoid setup_and_build_model's
        # distributed.enable() which requires CUDA (incompatible with NPU/CPU).
        cfg = get_cfg_from_args(args)
        self.encoder, _ = build_model_from_cfg(cfg, only_teacher=True)
        self.encoder.eval()

        state_dict = torch.load(f'{pretrained_dir}/teacher_checkpoint.pth', map_location='cpu')['teacher']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('backbone'):
                ls = k.split('.')
                new_k = '.'.join([ls[1], *ls[3:]]) if 'blocks' in k else '.'.join(ls[1:])
            else:
                new_k = k
            new_state_dict[new_k] = v
        self.encoder.load_state_dict(new_state_dict, strict=False)

        self.processor = make_classification_eval_transform(resize_size=512, crop_size=512)

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        # returns list of (patch_tokens, cls_token) per block; n_last_blocks=1 so index 0
        x = x.to(next(self.encoder.parameters()).device) # ensure input is on same device as model
        features = self.encoder.get_intermediate_layers(x, n=1, return_class_token=True)
        patch_tokens, cls_token = features[0]  # [B, N, D], [B, D]

        return self.fc(cls_token), self.fc(patch_tokens)


def get_chexfound_trans():
    return make_classification_eval_transform(resize_size=512, crop_size=512)


if __name__ == '__main__':
    from PIL import Image
    import numpy as np

    model = CheXFound()
    processor = get_chexfound_trans()
    print(model)
    print(processor)

    dummy = Image.fromarray(np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8))
    img = processor(dummy).unsqueeze(0)

    with torch.inference_mode():
        cls_token, patch_tokens = model(img)
    print(f"cls_token shape:    {cls_token.shape}")
    print(f"patch_tokens shape: {patch_tokens.shape}")
