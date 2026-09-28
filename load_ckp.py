import torch

# 加载预训练模型的state_dict
ckpt_path = '/path/to/experiments/setting2_medical_only_training_20260316_194824/checkpoints/epoch_006.pt'  # 请替换为实际路径
state = torch.load(ckpt_path, map_location='cpu')

# 打印所有key，观察结构
print('Checkpoint keys:')
for k in state.keys():
    print(k)
model_state = state['model']
for k in model_state.keys():
    print(k)


# 提取model_state中以'encoder.encoder.'开头的参数
encoder_state = {k.replace('encoder.encoder.', ''): v for k, v in model_state.items() if k.startswith('encoder.encoder.')}
for k in encoder_state.keys():
    print(k)
# 保存encoder部分
encoder_ckpt_path = ckpt_path.replace('.pt', '_encoder.pt')
torch.save(encoder_state, encoder_ckpt_path)
print(f'Encoder state_dict saved to {encoder_ckpt_path}')
