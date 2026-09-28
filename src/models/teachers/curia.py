import os
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModel, AutoImageProcessor
import requests
from PIL import Image
import torchvision.transforms as T


class Curia(nn.Module):
    def __init__(self, pretrained_path="raidium/curia", freeze=True):
        super().__init__()
        
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path, trust_remote_code=True)
        self.encoder = AutoModel.from_pretrained(pretrained_path, trust_remote_code=True)
        self.fc = nn.Identity() # kept for cls_head, can be changed later
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # Extract pixel_values tensor from BatchFeature or dict
        if hasattr(x, 'pixel_values'):
            x = x.pixel_values  # BatchFeature 用属性访问
        elif isinstance(x, dict):
            x = x['pixel_values']  # 字典用键访问
        print(f"Input tensor shape: {x.shape}")
        x = x.squeeze(3)
        print(f"Input tensor shape: {x.shape}")
        # Remove extra dimensions if shape is [B, 1, C, H, W] -> [B, C, H, W]
        while x.dim() > 4:
            x = x.squeeze(1)
        if x.shape[1] == 3:
            # use T to convert RGB to grayscale
            x = T.functional.rgb_to_grayscale(x)
            # print(f"Converted to grayscale, new shape: {x.shape}")
        # interplote to 512*512 if not
        if x.shape[-2:] != (512, 512):
            x = nn.functional.interpolate(x, size=(512, 512), mode='bilinear', align_corners=False)
            # print(f"Interpolated input tensor shape: {x.shape}")


        outputs = self.encoder(pixel_values=x)
        cls_tokens = outputs.last_hidden_state[:, 0]

        return self.fc(cls_tokens)



def get_curia_trans():
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained("raidium/curia", trust_remote_code=True)

# def get_curia_trans():
#     """返回兼容torchvision的transform，用于线性探测
    
#     Curia基于DINOv2，使用单通道灰度图输入
#     需要确保processor输出1通道而不是3通道
#     """
#     base_processor = AutoImageProcessor.from_pretrained("raidium/curia", trust_remote_code=True)
    
#     class CuriaProcessorWrapper:
#         """Wrapper to ensure grayscale output for Curia model"""
#         def __init__(self, processor):
#             self.processor = processor
            
#         def __call__(self, images, **kwargs):
#             # 如果输入是PIL Image，转换为灰度
#             if isinstance(images, Image.Image):
#                 images = images.convert('L')  # 强制转为灰度
#             elif isinstance(images, list):
#                 images = [img.convert('L') if isinstance(img, Image.Image) else img for img in images]
            
#             # 使用原始processor处理（现在输入已经是灰度）
#             result = self.processor(images, **kwargs)
            
#             return result
        
#         def __getattr__(self, name):
#             # 转发其他属性访问到原始processor
#             return getattr(self.processor, name)
        
#         def __repr__(self):
#             return f"CuriaProcessorWrapper(\n  {repr(self.processor)}\n)"
    
#     return CuriaProcessorWrapper(base_processor)



if __name__ == '__main__':
    model = Curia(freeze=False)
    processor = get_curia_trans()
    print(processor)
    
    # Test RGB -> grayscale conversion
    # rgb = np.random.rand(256, 256, 3).astype(np.float32)
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)
    # print(f"Original image shape: {image.shape}")
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")
