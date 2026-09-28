import torch
import torch.nn as nn
import torchvision.transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
try:
    from src.models.teachers.EyeCLIP import eyeclip
except ImportError:
    # 直接运行脚本时的fallback
    import sys
    import os
    # 添加项目根目录到路径
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, project_root)
    from src.models.teachers.EyeCLIP import eyeclip


class EyeCLIP(nn.Module):
    def __init__(self, pretrained_path="/path/to/projects/med-encoder/pretrained_models/eyeclip_visual.pt", 
                 freeze=True):
        super().__init__()
            
        model, self.processor = eyeclip.load("ViT-B/32", device=torch.device('cpu'), jit=False)
        
        if pretrained_path is not None:
            checkpoint = torch.load(pretrained_path, map_location=torch.device('cpu'), weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print(f"Loaded pretrained EyeCLIP weights from {pretrained_path}")
        
        self.encoder = model.visual
        if hasattr(self.encoder, 'ln_post'):
            del self.encoder.ln_post
        if hasattr(self.encoder, 'decoder'):
            del self.encoder.decoder
        
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        x = self.encoder.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_embedding = self.encoder.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_embedding, x], dim=1)
        x = x + self.encoder.positional_embedding.to(x.dtype)
        x = self.encoder.ln_pre(x)
        x = self.encoder.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        # print(cls_token.shape, patch_tokens.shape) # torch.Size([1, 768]) torch.Size([1, 49, 768])
        return self.fc(cls_token), self.fc(patch_tokens)

def get_eyeclip_trans():
    return T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])

if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = EyeCLIP()
    processor = get_eyeclip_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")
