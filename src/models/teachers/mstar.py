import torch
import torch.nn as nn
import timm
from torchvision import transforms


class MSTAR(nn.Module):
    def __init__(self, freeze=True):
        super().__init__()

        self.encoder = timm.create_model(
            'hf-hub:Wangyh/mSTAR',
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )

        self.processor = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder.forward_features(x)
        cls_token = outputs[:, 0]

        return self.fc(cls_token)


def get_mstar_trans():
    return transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


if __name__ == '__main__':
    from PIL import Image
    import numpy as np

    model = MSTAR()
    processor = get_mstar_trans()
    print(model)
    print(processor)

    # Synthetic test image (random RGB, 224x224)
    dummy = Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))
    img = processor(dummy).unsqueeze(0)

    with torch.inference_mode():
        output = model(img)
    print(f"Output shape: {output.shape}")  # expected: torch.Size([1, 1024])
