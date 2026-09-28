import torch
import torch.nn as nn
from transformers import AutoImageProcessor, CLIPVisionModel, CLIPVisionConfig
from PIL import Image
import requests


class CLIPStudent(nn.Module):
    """
    Wrapper for transformers CLIP Vision Model as student model.
    Supports openai/clip-vit-base-patch32, openai/clip-vit-large-patch14 etc.
    """
    def __init__(self, pretrained_path='openai/clip-vit-large-patch14', freeze=True):
        super().__init__()
        if False:
            config = CLIPVisionConfig.from_pretrained(pretrained_path)
            self.encoder = CLIPVisionModel.from_config(config)  # 不加载预训练权重
        if True:  
            self.encoder = CLIPVisionModel.from_pretrained(pretrained_path)
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # Extract pixel_values from different input types
        if hasattr(x, 'pixel_values'):  # BatchFeature or dict with pixel_values
            pixel_values = x.pixel_values
        elif isinstance(x, dict):
            pixel_values = x['pixel_values']
        elif isinstance(x, torch.Tensor):
            pixel_values = x

        outputs = self.encoder(pixel_values=pixel_values)
        sequence_output = outputs.last_hidden_state
        cls_token = sequence_output[:, 0, :]
        patch_tokens = sequence_output[:, 1:, :].mean(dim=1)      # [B, hidden_size]
        return self.fc(cls_token)# , self.fc(patch_tokens)


def get_clip_student_trans():
    return CLIPStudent().processor


if __name__ == '__main__':
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    processor = get_clip_student_trans()
    print(processor)
    model = CLIPStudent()

    inputs = processor(images=image, return_tensors="pt")
    print(inputs.keys())  # dict_keys(['pixel_values'])
    outputs = model(inputs)
    # print(outputs)
    print(f"Output shapes: cls_token={outputs[0].shape}, patch_mean={outputs[1].shape}")
