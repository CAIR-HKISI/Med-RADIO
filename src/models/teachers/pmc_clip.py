import sys
import types
import torch
import torch.nn as nn
from PIL import Image
from open_clip import create_model_and_transforms
from huggingface_hub import hf_hub_download


def _mock_openpmcvl():
    """伪造 openpmcvl 模块，绕过 ModuleNotFoundError"""
    for name in [
        'openpmcvl',
        'openpmcvl.experiment',
        'openpmcvl.experiment.modules',
        'openpmcvl.experiment.modules.scheduler',
    ]:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            sys.modules[name] = mod
            parent = name.rsplit('.', 1)
            if len(parent) == 2:
                setattr(sys.modules[parent[0]], parent[1], mod)

    class CosineAnnealingWarmupLR:
        pass

    sys.modules['openpmcvl.experiment.modules.scheduler'].CosineAnnealingWarmupLR = CosineAnnealingWarmupLR


class PMCCLIP(nn.Module):
    def __init__(self, pretrained_path="vector-institute/open-pmc-clip", freeze=True):
        super().__init__()

        self.model, _, self.preprocess = create_model_and_transforms("ViT-L-14")

        _mock_openpmcvl()
        ckpt_path = hf_hub_download(repo_id=pretrained_path, filename="OPEN_PMC_CLIP.ckpt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # 去掉 DDP 训练产生的 module. 前缀
        state_dict = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
        # strict=False 因为 checkpoint 包含自定义文本编码器等额外 key
        self.model.load_state_dict(state_dict, strict=False)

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


def get_pmc_clip_trans():
    """返回兼容 torchvision 的 preprocess transform，用于线性探测"""
    return PMCCLIP().preprocess


if __name__ == '__main__':
    import requests

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model = PMCCLIP(freeze=True).to(device)
    preprocess = model.preprocess

    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(x)

    print(f"Image features shape: {features.shape}") # 768