"""Teacher-stats package: offline angular-dispersion estimation for frozen teachers.

Typical usage::

    from teacher_stats import TeacherAnalyzer
    analyzer = TeacherAnalyzer(teacher_id="urfm", dataloader=dataloader)
    stats = analyzer.collect_and_analyze(num_samples=10000)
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
