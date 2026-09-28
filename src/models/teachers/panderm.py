import torch
import torch.nn as nn

try:
    from PanDerm.classification.models import get_encoder
except ImportError:
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, project_root)
    from .PanDerm.classification.models import get_encoder # src/models/teachers/PanDerm


class PanDerm(nn.Module):
    def __init__(self, pretrained_path='/path/to/projects/med-encoder/pretrained_models/panderm_ll_data6_checkpoint-499.pth', 
                 freeze=True):
        super().__init__()
        
        class Args:
            pretrained_checkpoint = pretrained_path
        
        args = Args()
        self.encoder, self.processor = get_encoder(args, model_name="PanDerm_Large_LP")
        self.fc = nn.Identity()

        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        # Handle both dict and tensor inputs
        if isinstance(x, dict):
            x = x['pixel_values'] if 'pixel_values' in x else x
        
        # Extract features before lin_probe/finetune logic
        x = self.encoder.patch_embed(x)
        batch_size, seq_len, _ = x.size()
            
        cls_tokens = self.encoder.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        if self.encoder.pos_embed is not None:
            x = x + self.encoder.pos_embed.expand(batch_size, -1, -1).type_as(x).to(x.device).clone().detach()
            
        x = self.encoder.pos_drop(x)
            
        rel_pos_bias = self.encoder.rel_pos_bias() if self.encoder.rel_pos_bias is not None else None
        for blk in self.encoder.blocks:
            x = blk(x, rel_pos_bias=rel_pos_bias)
            
        x = self.encoder.norm(x)
        # print(x.shape)  # torch.Size([1, 197, 1024] )
            
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_panderm_trans():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.228, 0.224, 0.225)),
    ])


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = PanDerm()
    processor = get_panderm_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")