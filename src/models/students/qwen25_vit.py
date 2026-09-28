# import torch
# import torch.nn as nn
# import einops
# from transformers import Qwen2VLImageProcessor, Qwen2_5_VLForConditionalGeneration


# class Qwen25ViT(nn.Module):
#     def __init__(self, pretrained_path="/path/to/models/Qwen2.5-VL-7B-Instruct", freeze=True):
#         super().__init__()

#         self.encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#             pretrained_path, torch_dtype="auto", device_map="auto"
#         ).visual
        
#         self.processor = Qwen2VLImageProcessor.from_pretrained(pretrained_path, do_rescale=False)
        
#         # Disable projector
#         self.encoder.merger.ln = nn.Identity()
#         self.encoder.merger.mlp = nn.Identity()
        
#         if freeze:
#             self.encoder.eval().requires_grad_(False)

#     def forward(self, x):
#         pixel_values = x['pixel_values'] if isinstance(x, dict) else x.pixel_values
#         image_grid_thw = x['image_grid_thw'] if isinstance(x, dict) else x.image_grid_thw
#         n = image_grid_thw.shape[0]
        
        
#         output = self.encoder(pixel_values, grid_thw=image_grid_thw)
            
#         # Check if output is tuple (with deepstack_feature_lists) or single tensor
#         if isinstance(output, tuple):
#             last_hidden_states, deepstack_feature_lists = output
#         else:
#             last_hidden_states = output
#             deepstack_feature_lists = None
        
#         # Rearrange to extract features with dim=1280
#         # Pattern: (n*h*w, merge_h*merge_w*c) -> (n, h*merge_h*w*merge_w, c)
#         # 5120 = 2*2*1280, so c=1280
#         out_feas = einops.rearrange(
#             last_hidden_states, 
#             '(n h w) (mh mw c) -> n (h mh w mw) c', 
#             n=n, h=8, w=8, mh=2, mw=2, c=1280
#         ).mean(dim=1)  # [n, 1280]
        

        
#         return out_feas # out_feas=torch.Size([2, 1280])


# def get_qwen25_vit_trans():
#     return Qwen25ViT().processor

# if __name__ == '__main__':
#     import numpy as np
#     from transformers.image_utils import load_image

#     url = "http://images.cocodataset.org/val2017/000000039769.jpg"
#     image = load_image(url)
#     image = np.array(image.resize((224, 224)), dtype=np.single) / 255.0

#     model = Qwen25ViT()
#     processor = get_qwen25_vit_trans()
#     print(processor)

#     inputs = processor(images=[image, image], videos=None, return_tensors="pt")
#     print(f"Input shapes: pixel_values={inputs['pixel_values'].shape}, image_grid_thw={inputs['image_grid_thw'].shape}")

#     outputs = model(inputs)
#     print(f"Output shapes: out_feas={outputs.shape}") 

