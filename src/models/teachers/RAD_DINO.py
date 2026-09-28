import torch
import torch.nn as nn

try:
    from rad_dino import RadDino as _RadDino
except ImportError:
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, project_root)
    from rad_dino import RadDino as _RadDino


class RAD_DINO(nn.Module):
    def __init__(self, pretrained_path=None, freeze=True):
        super().__init__()
        
        self.encoder = _RadDino()
        self.processor = self.encoder.processor
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # 兼容两种输入格式：tensor 或 dict
        if isinstance(x, dict):
            # 字典格式（processor直接输出）
            inputs = x
        else:
            # tensor格式（ProcessorWrapper提取后的pixel_values）
            inputs = {'pixel_values': x}
        
        cls_token, patch_tokens = self.encoder.encode(inputs)
            # print(cls_token.shape, patch_tokens.shape)  # torch.Size([1, 768]) torch.Size([1, 196, 768]  # 注释掉，避免训练日志冗余
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_rad_dino_trans():
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained("microsoft/rad-dino")


if __name__ == '__main__':
    from rad_dino.utils import download_sample_image
    
    model = RAD_DINO()
    processor = get_rad_dino_trans()
    print(processor)
    print(model)
    
    image = download_sample_image()
    inputs = processor(image, return_tensors="pt")
    
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")