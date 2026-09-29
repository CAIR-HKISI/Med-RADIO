"""Re-export dataset paths and modality→teacher maps from ``src.data.wds_streams``.

Teacher-stats CLIs should import from here or directly from ``src.data.wds_streams``.
"""

from src.data.wds_streams import (  # noqa: F401
    MODALITY_TO_MODEL,
    STUDENT_MODEL_MAP,
    get_modality_transforms,
    train_dir,
    train_num_records,
)

__all__ = [
    "MODALITY_TO_MODEL",
    "STUDENT_MODEL_MAP",
    "get_modality_transforms",
    "train_dir",
    "train_num_records",
]
