import torch
import torch.nn as nn
from torchvision import transforms as T

try:
    from Vision_FM import models
except ImportError:
    import sys
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, project_root)
    from src.models.teachers.Vision_FM import models


def get_stats(modality):
    stats = {"MRI": [(0.17368862, 0.17368862, 0.17368862), (0.16198656, 0.16198656, 0.16198656)],
             "Fundus": [(0.423737496137619, 0.2609460651874542, 0.128403902053833),
                        (0.29482534527778625, 0.20167365670204163, 0.13668020069599152)],
             "UBM": [(0.096110865, 0.096110865, 0.096110865), (0.20977867, 0.20977867, 0.20977867)],
             "Ultrasound": [(0.05989236, 0.05978666, 0.056694973), (0.154277, 0.15504874, 0.14464583)],
             "External": [(0.4936253, 0.36324808, 0.25956994), (0.32001, 0.27109432, 0.21991591)],
             "FFA": [(0.2020487, 0.20205145, 0.20201068), (0.17406046, 0.17404206, 0.17401208)],
             "SlitLamp": [(0.5556667, 0.40288574, 0.38857886), (0.26516676, 0.23311588, 0.23903583)],
             "OCT": [(0.21091926, 0.21091926, 0.21091919), (0.17598894, 0.17598891, 0.17598893)]}
    assert modality in stats.keys(), f'unsupported modality: {modality}'
    return stats[modality]


class VisionFM(nn.Module):
    def __init__(self, pretrained_path="/path/to/projects/med-encoder/pretrained_models/VFM_Fundus_weights.pth", 
                 freeze=True):
        super().__init__()
        
        self.encoder = models.__dict__['vit_base'](
            img_size=[224],
            patch_size=16,
            num_classes=0,
            return_all_tokens=True
        )
        
        mean, std = get_stats('Fundus')
        self.processor = T.Compose([
            T.Resize(size=(224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        
        self.fc = nn.Identity()
        
        if pretrained_path is not None:
            self._load_pretrained_weights(pretrained_path)
        
        if freeze:
            self.encoder.eval().requires_grad_(False)
    
    def _load_pretrained_weights(self, pretrained_path):
        checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
        if 'teacher' in checkpoint:
            state_dict = checkpoint['teacher']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        state_dict = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}
        self.encoder.load_state_dict(state_dict, strict=False)
    
    def forward(self, x):

        outputs = self.encoder(x)
        # print(outputs.shape)  # torch.Size([1, 197, 768])  # 注释掉，避免训练日志冗余
        cls_token = outputs[:, 0]
        patch_tokens = outputs[:, 1:]
        
        return self.fc(cls_token), self.fc(patch_tokens)


def get_visionfm_trans(modality='Fundus'):
    mean, std = get_stats(modality)
    return T.Compose([
        T.Resize(size=(224, 224), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


if __name__ == '__main__':
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)

    model = VisionFM()
    processor = get_visionfm_trans()

    inputs = processor(image).unsqueeze(0)
    with torch.inference_mode():
        outputs = model(inputs)
    print(f"Output shapes: {[out.shape for out in outputs]}")

    # /home/projects/med-multi-llm/chuzhang
    # /home/projects/med-multi-llm/chuzhang/med_encoder_data
    # /path/to/pretrain_data/med_encoder/ds_data
    # /path/to/pretrain_data/med_encoder/imagenet-1k-wds
    # /path/to/pretrain_data/med_encoder/multimodal-wds
    # /path/to/pretrain_data/med_encoder/unimodal-wds
    # 

