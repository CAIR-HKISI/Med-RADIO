import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel, AutoConfig
from PIL import Image
import requests


class ViTStudent(nn.Module):
    """
    Wrapper for transformers Vision Transformer as student model.
    Supports google/vit-base-patch16-224, google/vit-large-patch16-224, google/vit-huge-patch14-224-in21k etc.
    """
    def __init__(self, pretrained_path='google/vit-large-patch16-224', freeze=True):
        super().__init__()
        if False:
            config = AutoConfig.from_pretrained(pretrained_path)
            self.encoder = AutoModel.from_config(config)  # 不加载预训练权重
        if True:  
            self.encoder = AutoModel.from_pretrained(pretrained_path)
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # inputs = x['pixel_values'] # .squeeze(1) if x['pixel_values'].dim() == 5 else x['pixel_values']    
        # outputs = self.encoder(pixel_values=x)
        outputs = self.encoder(x)
        sequence_output = outputs.last_hidden_state
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 1:]
        
        return self.fc(cls_token)# , self.fc(patch_tokens.mean(dim=1))


def get_vit_student_trans():
    return ViTStudent().processor


if __name__ == '__main__':
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    processor = get_vit_student_trans()
    print(processor)
    model = ViTStudent()

    # 加载自定义encoder权重前，打印部分参数
    encoder_ckpt_path = 'C:/LocalProject/SMG/med_encoder_ckp/epoch_050_encoder.pt'  # 路径根据实际情况修改
    param_name = 'embeddings.patch_embeddings.projection.weight'
    print(f"Before loading: {model.encoder.state_dict()[param_name].view(-1)[:5]}")

    encoder_state = torch.load(encoder_ckpt_path, map_location='cpu')
    load_result = model.encoder.load_state_dict(encoder_state, strict=False)  # strict=False可兼容部分缺失/多余参数
    print(f"load_state_dict result: {load_result}")
    print(f"After loading: {model.encoder.state_dict()[param_name].view(-1)[:5]}")

    num_classes = 5
    model.fc = nn.Linear(model.encoder.config.hidden_size, num_classes)
    print(model.encoder.config.hidden_size)
    inputs = processor(images=image, return_tensors="pt")
    logits, _ = model(inputs['pixel_values'])
    probs = nn.Softmax(dim=1)(logits)
    print(f"Predicted class probabilities: {probs}")
