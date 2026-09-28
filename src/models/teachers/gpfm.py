import torch
import torch.nn as nn
import timm
from huggingface_hub import hf_hub_download
from torchvision import transforms


class GPFM(nn.Module):
    def __init__(self, pretrained_path=None, freeze=True):
        super().__init__()
        
        # Download weights from HuggingFace if not provided
        if pretrained_path is None or pretrained_path == 'None':
            pretrained_path = hf_hub_download(repo_id="majiabo/GPFM", filename="GPFM.pth")
        
        # Build ViT-L/14 (DINOv2 config) model
        self.encoder = timm.create_model(
            'vit_large_patch14_dinov2.lvd142m',
            pretrained=False,
            img_size=224,
            init_values=1.0e-05,
        )
        state_dict = torch.load(pretrained_path, map_location='cpu')
        self.encoder.load_state_dict(state_dict, strict=True)
        
        # Preprocessing
        self.processor = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        

        outputs = self.encoder.forward_features(x)
        # print(f"Encoder output shape: {outputs.shape}") # torch.Size([1, 257, 1024])
        cls_token = outputs[:, 0]
        patch_tokens = outputs[:, 1:]
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_gpfm_trans():
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


if __name__ == '__main__':
    from PIL import Image
    
    model = GPFM()
    processor = get_gpfm_trans()
    print(model)
    print(processor)
    
    img = Image.open('/path/to/projects/med-encoder/modules/GPFM/docs/demo_pathology.jpg').convert('RGB')
    img = processor(img).unsqueeze(0)
    
    with torch.inference_mode():
        outputs = model(img)
    print(f"Output shapes: {[out.shape for out in outputs]}")