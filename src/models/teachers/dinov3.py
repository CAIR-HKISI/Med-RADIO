import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel


class DinoV3(nn.Module):
    def __init__(self, pretrained_path='facebook/dinov3-vitl16-pretrain-lvd1689m', freeze=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_path)
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # DINOv3引入了register tokens来缓解高norm artifacts，所以序列长度是201而不是197。
        
        outputs = self.encoder(**x)
        # print(outputs.keys())  # odict_keys(['last_hidden_state', 'pooler_output'])
        # print(outputs.last_hidden_state.shape) # torch.Size([1, 201, 1024]), [1-cls_token, 4-register_tokens, 196patch_embeddings]  # 注释掉，避免训练日志冗余
        # print(outputs.pooler_output.shape)  # 注释掉，避免训练日志冗余

        sequence_output = outputs.last_hidden_state
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 5:]

        return self.fc(cls_token), self.fc(patch_tokens)


def get_dinov3_trans():
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained('facebook/dinov3-vitl16-pretrain-lvd1689m')


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    processor = get_dinov3_trans()
    model = DinoV3(freeze=True)
    print(model)
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")

