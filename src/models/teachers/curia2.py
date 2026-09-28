import os
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModel, AutoImageProcessor
import requests
from PIL import Image
import torchvision.transforms as T


class Curia2(nn.Module):
    def __init__(self, pretrained_path="raidium/curia-2", freeze=True):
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
        # Remove all dimensions of size 1
        x = x.squeeze()
        # Ensure we have 4D tensor [B, C, H, W]
        if x.dim() == 2:  # [H, W]
            x = x.unsqueeze(0).unsqueeze(0)  # -> [1, 1, H, W]
        elif x.dim() == 3:  # [C, H, W]
            x = x.unsqueeze(0)  # -> [1, C, H, W]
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



def get_curia2_trans():
    """返回兼容torchvision的transform，用于线性探测
    
    Curia-2的processor需要numpy array输入，而torchvision DataLoader传递PIL Image
    使用wrapper自动转换PIL Image -> numpy array
    """
    base_processor = AutoImageProcessor.from_pretrained("raidium/curia-2", trust_remote_code=True)
    
    class Curia2ProcessorWrapper:
        """Wrapper to convert PIL Image to numpy array for Curia-2 processor"""
        def __init__(self, processor):
            self.processor = processor
            
        def __call__(self, images, **kwargs):
            # Convert PIL Image to numpy array (processor expects numpy array)
            if isinstance(images, Image.Image):
                images = np.array(images)
            elif isinstance(images, list):
                images = [np.array(img) if isinstance(img, Image.Image) else img for img in images]
            
            # Call original processor with numpy array
            return self.processor(images, **kwargs)
        
        def __getattr__(self, name):
            # Forward other attribute access to original processor
            return getattr(self.processor, name)
        
        def __repr__(self):
            return f"Curia2ProcessorWrapper(\n  {repr(self.processor)}\n)"
    
    return Curia2ProcessorWrapper(base_processor)





if __name__ == '__main__':
    model = Curia2(freeze=False)
    processor = get_curia2_trans()
    print(processor)
    
    print("\n=== Test 1: Single-channel grayscale image (official format) ===")
    # Simulate CT image: single axial slice, in PL orientation, Hounsfield units
    img_gray = 2048 * np.random.rand(256, 256) - 1024  # shape (H, W)
    print(f"Grayscale image shape: {img_gray.shape}")
    model_input = processor(img_gray)
    outputs = model(model_input)
    print(f"Output shape: {outputs.shape}")
    
    print("\n=== Test 2: RGB image (your dataset format) ===")
    # Test with real RGB image from COCO
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image_rgb = Image.open(requests.get(url, stream=True).raw)
    image_rgb = np.array(image_rgb)  # Convert PIL to numpy
    print(f"RGB image shape: {image_rgb.shape}")
    model_input_rgb = processor(image_rgb)
    outputs_rgb = model(model_input_rgb)
    print(f"Output shape: {outputs_rgb.shape}")
