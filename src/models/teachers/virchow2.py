import torch
import torch.nn as nn
import timm
from timm.layers import SwiGLUPacked
# Preprocessing - use timm's create_transform based on model config
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
        
class Virchow2(nn.Module):
    def __init__(self, pretrained=True, freeze=True):
        super().__init__()

        # Build Virchow2 model from Paige AI
        # NOTE: This is a gated model. You need to request access at:
        # https://huggingface.co/paige-ai/Virchow2
        # Virchow2 uses SwiGLU MLP and requires specific initialization
        self.encoder = timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=pretrained,
            mlp_layer=SwiGLUPacked,
            act_layer=torch.nn.SiLU
        )
        self.processor = create_transform(**resolve_data_config(self.encoder.pretrained_cfg, model=self.encoder))


        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x

        outputs = self.encoder(x)
        # Virchow2 output: (batch, 261, 1280)
        # Token 0: class token
        # Tokens 1-4: register tokens (ignored)
        # Tokens 5-260: patch tokens (256 patches)

        cls_token = outputs[:, 0]           # size: (batch, 1280)
        patch_tokens = outputs[:, 5:]       # size: (batch, 256, 1280)

        return self.fc(cls_token), self.fc(patch_tokens)


def get_virchow2_trans():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


if __name__ == '__main__':
    from PIL import Image

    # NOTE: Set pretrained=True only if you have access to the gated model
    # Request access at: https://huggingface.co/paige-ai/Virchow2
    model = Virchow2(pretrained=True)
    processor = get_virchow2_trans()
    print(model)
    print(processor)

    # Create dummy image
    img = Image.new('RGB', (224, 224))
    img = processor(img).unsqueeze(0)

    with torch.inference_mode():
        outputs = model(img)
    print(f"Output shape: {outputs.shape}")
    # With pretrained weights, output should be [batch_size, 1280]
    assert len(outputs.shape) == 2 and outputs.shape[1] == 1280
