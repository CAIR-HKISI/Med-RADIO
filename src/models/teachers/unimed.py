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


class UniMed(nn.Module):
    def __init__(self, pretrained_path='/path/to/models/unimed/unimed_clip_vit_l14_base_text_encoder.pt', freeze=True):
        super().__init__()

        model = create_model('ViT-L-14-336-quickgelu', pretrained=pretrained_path, precision='amp', force_quick_gelu=True)
        self.encoder = model.visual
        self.processor = T.Compose([
            T.Resize((336, 336)),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        ])
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # interplote to 336*336 if not
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        if x.shape[-2:] != (336, 336):
            x = nn.functional.interpolate(x, size=(336, 336), mode='bilinear', align_corners=False)
            # print(f"Interpolated input tensor shape: {x.shape}")
        cls_token, patch_tokens = self.encoder(x)
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_unimed_trans():
    return T.Compose([
        T.Resize((336, 336)),
        T.ToTensor(),
        T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = UniMed()
    processor = get_unimed_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}") # [torch.Size([1, 768]), torch.Size([1, 1024])]

