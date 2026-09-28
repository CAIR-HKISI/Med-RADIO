"""
核心统计计算模块 - 教师模型输出的离线统计（GPU加速版）

实现：
1. 平均方向 μ_y = E[y] / ||E[y]||（单位向量）
2. 角度分散度 Disp(Θ_y) = E[Θ(y, μ_y)^2]
"""

import torch
from typing import Optional


def compute_angle(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    epsilon: float = 1e-8
) -> torch.Tensor:
    """
    计算两个向量之间的角度
    Θ(a, b) = arccos(clip((a·b) / (|a||b|), -1, 1))
    
    Args:
        vec_a: 向量a, shape (..., D)
        vec_b: 向量b, shape (..., D)
        epsilon: 数值稳定性参数
    Returns:
        角度（弧度）, 范围 [0, π]
    """
    norm_a = torch.clamp(torch.norm(vec_a, dim=-1, keepdim=True), min=epsilon)
    norm_b = torch.clamp(torch.norm(vec_b, dim=-1, keepdim=True), min=epsilon)
    
    cos_sim = torch.sum(vec_a * vec_b, dim=-1) / (norm_a.squeeze(-1) * norm_b.squeeze(-1))
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    
    return torch.acos(cos_sim)


def compute_average_direction(
    vectors: torch.Tensor,
    epsilon: float = 1e-8
) -> torch.Tensor:
    """
    计算平均方向（单位向量）
    μ_y = E[y] / ||E[y]||
    
    Args:
        vectors: 向量数组, shape (N, D)
        epsilon: 数值稳定性参数
    Returns:
        单位向量, shape (D,)
    """
    if len(vectors) == 0:
        raise ValueError("向量集合不能为空")
    
    mean_vector = torch.mean(vectors, dim=0)
    norm = torch.norm(mean_vector)
    
    if norm < epsilon:
        return mean_vector
    
    return mean_vector / norm


def compute_angular_dispersion(
    vectors: torch.Tensor,
    mean_direction: Optional[torch.Tensor] = None,
    epsilon: float = 1e-8
) -> float:
    """
    计算角度分散度
    Disp(Θ_y) = E[Θ(y, μ_y)^2]
    
    Args:
        vectors: 向量数组, shape (N, D)
        mean_direction: 预计算的平均方向（可选）
        epsilon: 数值稳定性参数
    Returns:
        角度分散度（弧度²）
    """
    if len(vectors) == 0:
        raise ValueError("向量集合不能为空")
    
    if mean_direction is None:
        mean_direction = compute_average_direction(vectors, epsilon=epsilon)
    
    mean_direction_expanded = mean_direction.unsqueeze(0)
    angles = compute_angle(vectors, mean_direction_expanded, epsilon=epsilon)
    
    return float(torch.mean(angles ** 2).item())


def compute_teacher_statistics(
    vectors: torch.Tensor,
    teacher_id: str,
    epsilon: float = 1e-8,
    include_auxiliary: bool = True
) -> dict:
    """
    计算教师模型的统计信息
    
    核心统计量：
    - μ_y (mean_direction): 平均方向单位向量
    - Disp(Θ_y) (angular_dispersion): 角度分散度
    
    Args:
        vectors: 输出向量数组, shape (N, D)
        teacher_id: 教师ID
        epsilon: 数值稳定性参数
        include_auxiliary: 是否包含辅助统计信息（mean_norm, std_norm）
    Returns:
        包含统计信息的字典
    """
    # 核心统计量
    mean_direction = compute_average_direction(vectors, epsilon=epsilon)
    angular_dispersion = compute_angular_dispersion(
        vectors, mean_direction=mean_direction, epsilon=epsilon
    )
    
    result = {
        "teacher_id": teacher_id,
        "num_samples": len(vectors),
        "mean_direction": mean_direction.cpu(),  # μ_y
        "angular_dispersion": angular_dispersion,  # Disp(Θ_y)
    }
    
    # 可选的辅助统计信息
    if include_auxiliary:
        norms = torch.norm(vectors, dim=-1)
        result.update({
            "mean_norm": float(torch.mean(norms).item()),
            "std_norm": float(torch.std(norms).item()),
        })
    
    return result
