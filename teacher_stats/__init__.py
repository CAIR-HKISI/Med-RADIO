"""
单教师 Summary Token 离线统计包（GPU加速）

用于估计每个teacher的：
1) 平均方向 μ_y = E[y] / ||E[y]||（单位向量）
2) 角度分散度 Disp(Θ_y) = E[Θ(y, μ_y)^2]

使用方式：
    from teacher_statistics import TeacherAnalyzer
    
    analyzer = TeacherAnalyzer(teacher_id="my_teacher", dataloader=dataloader)
    stats = analyzer.collect_and_analyze(num_samples=1000)
"""

from .core_statistics import (
    compute_angle,
    compute_average_direction,
    compute_angular_dispersion,
    compute_teacher_statistics,
)

from .teacher_analyzer import TeacherAnalyzer

__version__ = "2.0.0"

__all__ = [
    "compute_angle",
    "compute_average_direction",
    "compute_angular_dispersion",
    "compute_teacher_statistics",
    "TeacherAnalyzer",
]
