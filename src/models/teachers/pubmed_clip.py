import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class PubMedCLIP(nn.Module):
    def __init__(self, pretrained_path="flaviagiammarino/pubmed-clip-vit-base-patch32", freeze=True):
        super().__init__()

        self.model = CLIPModel.from_pretrained(pretrained_path)
        self.processor = CLIPProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()  # kept for cls_head, can be changed later

        if freeze:
            self.model.eval().requires_grad_(False)

    def forward(self, x):
        outputs = self.model.vision_model(pixel_values=x)
        return self.fc(outputs.pooler_output)


def get_pubmed_clip_trans():
    """返回兼容 torchvision 的 preprocess transform，用于线性探测"""
    processor = CLIPProcessor.from_pretrained("flaviagiammarino/pubmed-clip-vit-base-patch32")

    def transform(image):
        return processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

    return transform


if __name__ == '__main__':
    import requests

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model = PubMedCLIP(freeze=True).to(device)
    preprocess = get_pubmed_clip_trans()

    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(x)

    print(f"Image features shape: {features.shape}")# 768