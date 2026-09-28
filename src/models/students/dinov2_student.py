import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests
import torch.nn as nn


class DinoV2(nn.Module):
    # dinov2 supports multi mid-stage features output, use "out_features=None,out_indices=None,"
    # 
    def __init__(self, pretrained_path='facebook/dinov2-large', freeze=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_path)
        self.processor = AutoImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity() # kept for cls_head, can be changed later
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # Ensure input is in dict format
        if isinstance(x, torch.Tensor):
            x = {'pixel_values': x}

        outputs = self.encoder(**x)
        # print(outputs.keys()) # odict_keys(['last_hidden_state', 'pooler_output'])
        # print(outputs.last_hidden_state.shape) # torch.Size([1, 257, 1024])
        # print(outputs.pooler_output.shape) # torch.Size([1, 1024])
        sequence_output = outputs.last_hidden_state
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 1:]

        return self.fc(cls_token)# , self.fc(patch_tokens.mean(dim=1))  # two-level output


def get_dinov2_trans():
    preprocess = DinoV2().processor
    return preprocess



if __name__ == '__main__':
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    image = Image.open(requests.get(url, stream=True).raw)

    processor = get_dinov2_trans()
    model = DinoV2(freeze=True)

    inputs = processor(images=image, return_tensors="pt")
    outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")