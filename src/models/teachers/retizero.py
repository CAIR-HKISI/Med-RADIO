import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RetiZero'))

import torch
import torch.nn as nn
from torchvision import transforms
from zeroshot import CLIPRModel


class RetiZero(nn.Module):
    def __init__(self, pretrained_path='/path/to/pretrained_models/retizero/RetiZero.pth',
                  freeze=True):
        super().__init__()

        model = CLIPRModel(vision_type='lora', from_checkpoint=False, weights_path=pretrained_path, R=8)
        state_dict = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)

        self.encoder = model.vision_model

        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                 std=(0.26862954, 0.26130258, 0.27577711)),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        x = x.to(next(self.encoder.parameters()).device)
        outputs = self.encoder(x)  # [B, N, D]
        cls_token = outputs[:, 0]       # [B, D]
        patch_tokens = outputs[:, 1:]   # [B, N-1, D]

        return self.fc(cls_token), self.fc(patch_tokens)


def get_retizero_trans():
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                             std=(0.26862954, 0.26130258, 0.27577711)),
    ])


if __name__ == '__main__':
    from PIL import Image
    import numpy as np

    model = RetiZero()
    processor = get_retizero_trans()
    print(model)
    print(processor)

    dummy = Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))
    img = processor(dummy).unsqueeze(0)

    with torch.inference_mode():
        cls_token, patch_tokens = model(img)
    print(f"cls_token shape:    {cls_token.shape}")
    print(f"patch_tokens shape: {patch_tokens.shape}")


