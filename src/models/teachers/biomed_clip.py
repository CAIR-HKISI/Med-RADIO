import torch
import torch.nn as nn
from PIL import Image
from open_clip import create_model_and_transforms
from huggingface_hub import hf_hub_download


class BioMed_CLIP(nn.Module):
    def __init__(self, pretrained_path="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", freeze=True):
        super().__init__()

        ckpt_path = hf_hub_download(repo_id=pretrained_path, filename="open_clip_pytorch_model.bin")

        self.model, _, self.preprocess = create_model_and_transforms(
            model_name="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )

        self.fc = nn.Identity()

        if freeze:
            self.model.eval().requires_grad_(False)

    def forward(self, x):
        """
        Args:
            x: preprocessed image tensor [B, C, H, W]
        Returns:
            image_features: [B, D]
        """
        return self.fc(self.model.encode_image(x))


def get_biomed_clip_trans():
    """返回兼容 torchvision 的 preprocess transform，用于线性探测"""
    return BioMed_CLIP().preprocess


if __name__ == '__main__':
    import requests

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model = BioMed_CLIP(freeze=True).to(device)
    preprocess = model.preprocess

    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(x)

    print(f"Image features shape: {features.shape}") # 512