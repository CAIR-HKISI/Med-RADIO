import torch
import torch.nn as nn
from monai.networks.nets.swin_unetr import SwinTransformer
import torchvision.transforms as T

class EchoCare(nn.Module):
    def __init__(self, pretrained_path='/path/to/projects/med-encoder/pretrained_models/echocare_encoder.pth', 
                 freeze=True):
        super().__init__()
        
        self.encoder = SwinTransformer(
            in_chans=3,
            embed_dim=128,
            window_size=[8] * 2,
            patch_size=[2] * 2,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            mlp_ratio=4.0,
            qkv_bias=True,
            use_checkpoint=True,
            spatial_dims=2,
            use_v2=True
        )
        self.fc = nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        if pretrained_path is not None:
            model_dict = torch.load(pretrained_path, map_location=torch.device('cpu'))
            state_dict = model_dict
            if 'mask_token' in state_dict:
                state_dict.pop('mask_token')
            self.encoder.load_state_dict(state_dict, strict=True)
            print("Using pretrained self-supervised Swin Transformer backbone weights!")
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def forward(self, x):
        """
        Args:
            x: input image tensor [B, C, H, W]
        Returns:
            Multi-scale feature maps list:
            [B, 128, 128, 128], [B, 256, 64, 64], [B, 512, 32, 32], 
            [B, 1024, 16, 16], [B, 2048, 8, 8]
        """
        if x.shape[-2:] != (256, 256):
            x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
        _, _, _, _, z = self.encoder(x)
        x = self.avgpool(z)
        # print(x.shape)
        x = x.view(x.size(0), -1)
        # print(x.shape)
        x = self.fc(x)
        return x # only patch-level output

def get_echocare_trans():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])



if __name__ == '__main__':
    from transformers.image_utils import load_image
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    pretrained_path = '/path/to/projects/med-encoder/pretrained_models/echocare_encoder.pth'
    model = EchoCare(pretrained_path=pretrained_path, freeze=True)
    preprocess = get_echocare_trans()
    print(model)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*50}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    print(f"{'='*50}\n")

    x = preprocess(image).unsqueeze(0)
    fea = model(x)
    
    print(f"Output embedding shape: {fea.shape}")# torch.Size([1, 2048])