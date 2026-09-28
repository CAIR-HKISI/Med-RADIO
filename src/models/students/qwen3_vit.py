import torch
import torch.nn as nn
import einops
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor


class Qwen3ViT(nn.Module):
    def __init__(self, pretrained_path="/path/to/weights_or_project/src/pretrained_models/Qwen3-VL-8B-Instruct", 
                 freeze=True):
        super().__init__()

        self.encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            pretrained_path, torch_dtype="auto", device_map="auto"
        ).visual
        
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct").image_processor
        
        # Disable projector
        self.encoder.merger.ln = nn.Identity()
        self.encoder.merger.mlp = nn.Identity()
        
        if freeze:
            self.encoder.eval().requires_grad_(False)

    def forward(self, x):
        import torch
        pixel_values = x['pixel_values'] if isinstance(x, dict) else x.pixel_values
        image_grid_thw = x['image_grid_thw'] if isinstance(x, dict) else x.image_grid_thw
        n = image_grid_thw.shape[0]
        
        last_hidden_states, deepstack_feature_lists = self.encoder(pixel_values, grid_thw=image_grid_thw)
        cls_token = einops.rearrange(
            last_hidden_states, 
            '(n h w) (mh mw c) -> n (h mh w mw) c', 
            n=n, h=8, w=8, mh=2, mw=2, c=1024
        ).mean(dim=1)  # [n, 1024]
        deepstack_rearranged = []
        for layer_features in deepstack_feature_lists:
            rearranged = einops.rearrange(
                layer_features,
                '(n h w) (mh mw c) -> n (h mh w mw) c',
                n=n, h=8, w=8, mh=2, mw=2, c=1024
            )
            deepstack_rearranged.append(rearranged)
        patch_tokens_mean = torch.stack(deepstack_rearranged, dim=0).mean(dim=0).mean(dim=1)  # [n, 1024]
        return cls_token, patch_tokens_mean
       


import torchvision.transforms as T

def get_qwen3_vit_trans():
    processor = Qwen3ViT().processor
    resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC)
    # to_pil = T.ToPILImage()

    def preprocess(images, **kwargs):
        # 支持单张或多张图片
        if not isinstance(images, list):
            images = [images]
        # torchvision的Resize要求PIL或Tensor，保证输入为PIL
        images = [resize(im) for im in images]
        return processor(images=images, **kwargs)
    return preprocess


if __name__ == '__main__':
    import numpy as np
    from transformers.image_utils import load_image

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = load_image(url)
    # image = np.array(image.resize((224, 224)), dtype=np.single) / 255.0

    model = Qwen3ViT()
    processor = get_qwen3_vit_trans()
    print(processor)

    # Qwen3VL processor 需要 text 和 images
    inputs = processor(images=image, do_rescale=False)
    print(f"Input shapes: pixel_values={inputs['pixel_values'].shape}, image_grid_thw={inputs['image_grid_thw'].shape}")

    outputs = model(inputs)
    print(f"Output shapes: cls_token={outputs[0].shape}, patch_mean={outputs[1].shape}") 

