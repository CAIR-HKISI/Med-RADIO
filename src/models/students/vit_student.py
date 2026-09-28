import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests


class ViTStudent(nn.Module):
    """
    Wrapper for transformers Vision Transformer as student model.
    Supports google/vit-base-patch16-224, google/vit-large-patch16-224, 'google/vit-huge-patch14-224-in21k etc.
    """
    def __init__(self, pretrained_path='google/vit-huge-patch14-224-in21k', freeze=False):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(pretrained_path)
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()
        if hasattr(self.encoder, 'pooler'):
            print("替换 pooler 为 Identity，保留属性但移除可学习参数")
            self.encoder.pooler = nn.Identity()               # 或 self.encoder.pooler = None
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # CRITICAL: Do NOT use no_grad here - we need gradients for training!
        # Only use no_grad during evaluation/inference
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            outputs = self.encoder(**x)
        else:
            # Assume tensor, wrap it
            outputs = self.encoder(pixel_values=x)
        
        sequence_output = outputs.last_hidden_state
        # print(sequence_output.shape)  # e.g., torch.Size([1, 197, 768])  # 注释掉，避免训练日志冗余
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 1:]
        
        return self.fc(cls_token), self.fc(patch_tokens.mean(dim=1))


def get_vit_student_trans():
    return ViTStudent().processor


if __name__ == '__main__':
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    processor = get_vit_student_trans()
    print(processor)
    model = ViTStudent()

    inputs = processor(images=image, return_tensors="pt")
    outputs = model(inputs)
    print(f"Output shapes: cls_token={outputs[0].shape}, patch_mean={outputs[1].shape}")
