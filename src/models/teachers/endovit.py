import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from pathlib import Path
from timm.models.vision_transformer import VisionTransformer
from functools import partial
from huggingface_hub import snapshot_download

def load_model_from_huggingface(repo_id, model_filename):
    # Download model files
    model_path = snapshot_download(repo_id=repo_id, revision="main")
    model_weights_path = Path(model_path) / model_filename

    # Load model weights
    model_weights = torch.load(model_weights_path, map_location=torch.device('cpu'), weights_only=False)['model']

    # Define the model (ensure this matches your model's architecture)
    model = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6)).eval()

    # Load the weights into the model
    loading = model.load_state_dict(model_weights, strict=False)

    return model, loading


class EndoViT(nn.Module):
    def __init__(self, pretrained_path="egeozsoy/EndoViT", freeze=True):
        super().__init__()
        
        
        # Define model architecture
        self.encoder, _ = load_model_from_huggingface(pretrained_path, "pytorch_model.bin")
        self.fc = nn.Identity()

        if freeze:
            self.encoder.requires_grad_(False)
    
    def forward(self, x):

        # Extract features (includes CLS token at position 0)

        features = self.encoder.forward_features(x)
           
        cls_token = features[:, 0, :]
        patch_tokens = features[:, 1:, :]

        return self.fc(cls_token), self.fc(patch_tokens)  # two-level output

def get_endovit_trans():

    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.3464, 0.2280, 0.2228], std=[0.2520, 0.2128, 0.2093]),
    ])

if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = EndoViT()
    processor = get_endovit_trans()

    print(model)
    print(processor)
    inputs = processor(image).unsqueeze(0)  # Add batch dimension
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}") # [torch.Size([1, 768]), torch.Size([1, 768])]

