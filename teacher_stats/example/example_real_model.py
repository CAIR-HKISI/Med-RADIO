"""
真实教师模型使用示例
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加路径以便导入
sys.path.insert(0, str(Path(__file__).parent))

from teacher_stats.teacher_analyzer import TeacherAnalyzer


# 假设你有一个真实的教师模型
class YourTeacherModel(nn.Module):
    """占位：替换为你的真实教师模型"""
    def __init__(self, input_dim=2048, output_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, output_dim),
        )
    
    def forward(self, x):
        out = self.encoder(x)
        return out / torch.norm(out, dim=-1, keepdim=True)  # L2归一化


def analyze_real_teacher():
    """分析真实教师模型"""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}\n")
    
    # 加载教师模型
    teacher_model = YourTeacherModel().to(device)
    teacher_model.eval()
    
    # 定义数据加载器
    def dataloader(num_batches: int, batch_size: int):
        with torch.no_grad():
            for _ in range(num_batches):
                # 生成随机输入（替换为你的真实数据）
                inputs = torch.randn(batch_size, 2048).to(device)
                
                # 教师推理
                outputs = teacher_model(inputs)
                
                yield outputs
    
    # 创建分析器
    analyzer = TeacherAnalyzer(
        teacher_id="my_real_teacher",
        dataloader=dataloader,
        device=device,
        output_dir="results"
    )
    
    # 执行分析
    stats = analyzer.collect_and_analyze(
        num_samples=5000,
        batch_size=256
    )
    
    return stats


if __name__ == "__main__":
    analyze_real_teacher()
