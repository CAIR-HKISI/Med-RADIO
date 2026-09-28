import torch
import torch.nn as nn
import timm
from torchvision import transforms


class HOptimus1(nn.Module):
    def __init__(self, pretrained=True, freeze=True):
        super().__init__()

        # Build H-optimus-1 model from Bioptimus
        self.encoder = timm.create_model(
            "hf-hub:bioptimus/H-optimus-1",
            pretrained=pretrained,
            init_values=1e-5,
            dynamic_img_size=False
        )

        # Preprocessing
        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.707223, 0.578729, 0.703617),
                std=(0.211883, 0.230117, 0.177517)
            ),
        ])

        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder.forward_features(x)
        # H-optimus-1 output: (batch_size, 1536)
        cls_token = outputs[:, 0] if len(outputs.shape) == 3 else outputs

        return self.fc(cls_token)


def get_h_optimus_1_trans():
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.707223, 0.578729, 0.703617),
            std=(0.211883, 0.230117, 0.177517)
        ),
    ])


if __name__ == '__main__':
    from PIL import Image

    model = HOptimus1()
    processor = get_h_optimus_1_trans()
    print(model)
    print(processor)

    # Create dummy image
    img = Image.new('RGB', (224, 224))
    img = processor(img).unsqueeze(0)

    # We recommend using mixed precision for faster inference
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        with torch.inference_mode():
            outputs = model(img.to("cuda"))
    print(f"Output shape: {outputs.shape}")
    assert outputs.shape == (1, 1536)
