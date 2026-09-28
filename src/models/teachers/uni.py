# https://huggingface.co/MahmoodLab/UNI
import requests

import timm
from torchvision import transforms
import torch


class UNI(torch.nn.Module):
    def __init__(self, device, freeze=True):
        super().__init__()
        self.encoder = timm.create_model(
        "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True)
        self.encoder.load_state_dict(
            torch.load('/path/to/weights_or_project/src/pretrained_models/uni/uni.bin', 
                       map_location="cpu"), strict=True)
        self.fc = torch.nn.Identity()
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):

        outputs = self.encoder(x)
        
        return self.fc(outputs)

def get_uni_trans():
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
    url = "https://raw.githubusercontent.com/MahmoodLab/UNI/main/assets/uni.png"
    image = Image.open(requests.get(url, stream=True)).convert("RGB")
    
    model = UNI(device=torch.device('cpu'))
    transform = get_uni_trans()
    # Image (torch.Tensor) with shape [1, 3, 224, 224] following image resizing and normalization (ImageNet parameters)
    inputs = transform(image).unsqueeze(0)  
    with torch.inference_mode():
        outputs = model(inputs) 
    print(outputs.shape)  # Extracted features (torch.Tensor) with shape [1,1024]