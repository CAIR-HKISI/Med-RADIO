"""
 - GPU

1. μ_y = E[y] / ||E[y]||
2. Disp(Θ_y) = E[Θ(y, μ_y)^2]
"""

import torch
from typing import Optional


def compute_angle(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    epsilon: float = 1e-8
) -> torch.Tensor:
    """
    Θ(a, b) = arccos(clip((a·b) / (|a||b|), -1, 1))
    
    Args:
 vec_a: a, shape (..., D)
 vec_b: b, shape (..., D)
 epsilon: 
    Returns:
 , [0, π]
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
    μ_y = E[y] / ||E[y]||
    
    Args:
 vectors: , shape (N, D)
 epsilon: 
    Returns:
 , shape (D,)
    """
    if len(vectors) == 0:
        raise ValueError("")
    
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
    Disp(Θ_y) = E[Θ(y, μ_y)^2]
    
    Args:
 vectors: , shape (N, D)
 mean_direction: 
 epsilon: 
    Returns:
 ²
    """
    if len(vectors) == 0:
        raise ValueError("")
    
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
    
 - μ_y (mean_direction): 
 - Disp(Θ_y) (angular_dispersion): 
    
    Args:
 vectors: , shape (N, D)
 teacher_id: ID
 epsilon: 
 include_auxiliary: mean_norm, std_norm
    Returns:
    """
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
    
    if include_auxiliary:
        norms = torch.norm(vectors, dim=-1)
        result.update({
            "mean_norm": float(torch.mean(norms).item()),
            "std_norm": float(torch.std(norms).item()),
        })
    
    return result
