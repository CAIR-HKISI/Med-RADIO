"""
使用示例：单教师离线统计分析
"""

import torch
import sys
from pathlib import Path

# 添加路径以便导入
sys.path.insert(0, str(Path(__file__).parent))

from teacher_stats.teacher_analyzer import TeacherAnalyzer


# ========== 示例1: 模拟教师数据源 ==========
def create_dummy_dataloader(dim: int = 512, dispersion: float = 0.1, device: str = 'cuda'):
    """
    创建模拟数据加载器
    
    Args:
        dim: 向量维度
        dispersion: 角度分散度（控制数据分散程度）
        device: 计算设备
    """
    def dataloader(num_batches: int, batch_size: int):
        # 固定平均方向
        mean_direction = torch.randn(dim, device=device)
        mean_direction = mean_direction / torch.norm(mean_direction)
        
        for _ in range(num_batches):
            # 在平均方向周围添加噪声
            noise = torch.randn(batch_size, dim, device=device) * dispersion
            vectors = mean_direction.unsqueeze(0) + noise
            
            # 归一化（模拟教师输出）
            vectors = vectors / torch.norm(vectors, dim=-1, keepdim=True)
            
            yield vectors
    
    return dataloader


# ========== 主分析流程 ==========
def main():
    """主分析流程"""
    
    # 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    print(f"{'='*60}\n")
    
    # 配置
    TEACHER_CONFIGS = [
        {"id": "teacher_low_dispersion", "dim": 512, "dispersion": 0.05},
        {"id": "teacher_medium_dispersion", "dim": 512, "dispersion": 0.15},
        {"id": "teacher_high_dispersion", "dim": 512, "dispersion": 0.30},
    ]
    
    NUM_SAMPLES = 2000
    BATCH_SIZE = 128
    
    # 逐个分析教师
    all_results = []
    
    for config in TEACHER_CONFIGS:
        # 创建数据源
        dataloader = create_dummy_dataloader(
            dim=config["dim"],
            dispersion=config["dispersion"],
            device=device
        )
        
        # 创建分析器
        analyzer = TeacherAnalyzer(
            teacher_id=config["id"],
            dataloader=dataloader,
            device=device,
            output_dir="results"
        )
        
        # 执行分析
        stats = analyzer.collect_and_analyze(
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            save_vectors=False  # 设为 True 可保存原始向量用于调试
        )
        
        all_results.append(stats)
    
    # 对比分析
    print("\n" + "="*60)
    print("多教师对比分析（核心统计量）:")
    print("="*60)
    print(f"{'教师ID':<30} {'Disp(Θ_y) [rad²]':<20} {'Disp(Θ_y) [deg²]':<20}")
    print("-" * 60)
    for stats in all_results:
        disp_rad = stats['angular_dispersion']
        disp_deg = disp_rad * (180/3.14159)**2
        print(f"{stats['teacher_id']:<30} {disp_rad:<20.6f} {disp_deg:<20.2f}")
    print("="*60)
    
    print("\n说明：")
    print("  - 每个教师有两个核心统计量：")
    print("    1) μ_y: 平均方向（单位向量），保存在 mean_direction 字段")
    print("    2) Disp(Θ_y): 角度分散度，保存在 angular_dispersion 字段")
    print("\n✓ 分析完成！详细结果已保存到 results/ 目录")


if __name__ == "__main__":
    main()
