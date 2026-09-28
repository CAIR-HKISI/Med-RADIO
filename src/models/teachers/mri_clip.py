import torch
import torch.nn as nn
import torchvision.transforms as T

try:
    from src.models.teachers.open_clip_unimed import create_model
except ImportError:
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, project_root)
    from src.models.teachers.open_clip_unimed import create_model


class MRICLIP(nn.Module):
    def __init__(self, pretrained_path='/path/to/weights_or_project/src/pretrained_models/MRI-CLIP/checkpoints/epoch_40.pt', freeze=True):
        super().__init__()

        model = create_model('ViT-B-16-quickgelu', pretrained=pretrained_path, precision='amp', force_quick_gelu=True)
        print(f"Loaded MRI-CLIP pretrained weights from {pretrained_path}")
        self.encoder = model.visual
        self.processor = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        ])
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        
        cls_token, patch_tokens = self.encoder(x) # torch.Size([1, 512]), torch.Size([1, 196, 768])
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_mri_clip_trans():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = MRICLIP()
    processor = get_mri_clip_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")

