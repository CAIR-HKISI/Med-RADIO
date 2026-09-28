import torch
import torch.nn as nn
from transformers import SiglipImageProcessor, SiglipVisionModel


class SigLIP2(nn.Module):
    def __init__(self, pretrained_path="/path/to/models/siglip2-so400m-patch14-384", freeze=True):
        super().__init__()

        self.encoder = SiglipVisionModel.from_pretrained(pretrained_path)
        self.processor = SiglipImageProcessor.from_pretrained(pretrained_path)
        self.fc = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        # Ensure input is in dict format
        if isinstance(x, torch.Tensor):
            x = {'pixel_values': x}
        # with torch.no_grad():
        outputs = self.encoder(**x)
        # print(outputs.keys())  # dict_keys(['last_hidden_state', 'pooler_output'])
        sequence_output = outputs.last_hidden_state
        # print(sequence_output.shape)  # torch.Size([1, 729, 1152])
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 1:]
        # print(cls_token.shape, patch_tokens.shape)  # torch.Size([1, 1152]) torch.Size([1, 1152])
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_siglip2_trans():
    return SiglipImageProcessor.from_pretrained("/path/to/models/siglip2-so400m-patch14-384")


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = SigLIP2()
    processor = get_siglip2_trans()

    inputs = processor(image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")




