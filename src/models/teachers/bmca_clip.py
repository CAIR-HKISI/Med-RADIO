import torch
import torch.nn as nn
from PIL import Image
from open_clip import create_model_and_transforms
from huggingface_hub import hf_hub_download


class BMCACLIP(nn.Module):
    def __init__(self, pretrained_path="BIOMEDICA/BMC_CLIP_CF", freeze=True):
        super().__init__()

        self.model, _, self.preprocess = create_model_and_transforms("ViT-L-14")

        ckpt_path = hf_hub_download(repo_id=pretrained_path, filename="BMC_CLIP_CF.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # 去掉 DDP 训练产生的 module. 前缀
        state_dict = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
        self.model.load_state_dict(state_dict, strict=True)

        self.fc = nn.Identity()  # kept for cls_head, can be changed later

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


def get_bmca_clip_trans():
    """返回兼容 torchvision 的 preprocess transform，用于线性探测"""
    return BMCACLIP().preprocess


if __name__ == '__main__':
    import requests

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model = BMCACLIP(freeze=True).to(device)
    preprocess = model.preprocess

    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(x)

    print(f"Image features shape: {features.shape}") # 768