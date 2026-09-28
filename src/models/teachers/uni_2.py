import os
import requests
import torch
from torchvision import transforms
import timm


class UNI2(torch.nn.Module):
    def __init__(self, 
                 pretrained_path='/path/to/weights_or_project/src/pretrained_models/uni2/pytorch_model.bin', 
                 freeze=True):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24,
            init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667*2, num_classes=0, no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True
        )
        self.encoder.load_state_dict(torch.load(pretrained_path, map_location="cpu"), strict=True)
        self.fc = torch.nn.Identity()
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        
        outputs = self.encoder(x)
        
        return self.fc(outputs)

def get_uni2_trans():
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transform


if __name__ == '__main__':
    from PIL import Image
    from transformers.image_utils import load_image
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)
    
    model = UNI2(freeze=False)
    transform = get_uni2_trans()
    # Image (torch.Tensor) with shape [1, 3, 224, 224] following image resizing and normalization (ImageNet parameters)
    inputs = transform(image).unsqueeze(0)  
    with torch.inference_mode():
        outputs = model(inputs) 
    print(outputs.shape)  # Extracted features (torch.Tensor) with shape [1,1536]