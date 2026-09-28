import torch
import torch.nn as nn
import torchvision.transforms as T
from transformers import AutoProcessor, AutoModelForZeroShotImageClassification



class Monet(nn.Module):
    def __init__(self, pretrained_path='chanwkim/monet', freeze=True):
        super().__init__()
        self.model = AutoModelForZeroShotImageClassification.from_pretrained(pretrained_path)
        self.encoder = self.model.vision_model
        self.processor = AutoProcessor.from_pretrained(pretrained_path )
        self.fc = nn.Identity()
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        device = next(self.encoder.parameters()).device
        # Extract pixel_values from different input types
        if hasattr(x, 'pixel_values'):  # BatchFeature or dict with pixel_values
            pixel_values = x.pixel_values
        elif isinstance(x, dict):
            pixel_values = x['pixel_values']
        elif isinstance(x, torch.Tensor):
            pixel_values = x
        else:
            raise ValueError(f"Unsupported input type: {type(x)}")
        if isinstance(pixel_values, list):
            pixel_values = torch.stack(pixel_values).squeeze(0)
        pixel_values = pixel_values.to(device)
        with torch.no_grad():
            outputs = self.encoder(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0]
        patch_tokens = outputs.last_hidden_state[:, 1:]
        
        return self.fc(cls_token), self.fc(patch_tokens)

def get_monet_trans():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained('chanwkim/monet')

if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = Monet()
    processor = get_monet_trans()
    inputs = processor(images=image, return_tensors="pt")# .unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs) 
    
    print(outputs.shape)  # torch.Size([1, num_labels])
