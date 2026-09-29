"""Analyze angular dispersion of frozen teachers on each modality stream.

Loads configs under configs/teacher/, samples WebDataset shards, and writes
Disp(Θ) / mean-direction stats via TeacherAnalyzer.

Example::

    python teacher_stats/analyze_all_teachers.py --modalities CT MRI US Derm Histo multi_modal
"""

from __future__ import annotations

import argparse
import glob
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
import webdataset as wds

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from teacher_stats.teacher_analyzer import TeacherAnalyzer
from teacher_stats.paths import MODALITY_TO_MODEL, train_dir
from src.models import build_model_from_config_file, get_model_transform

warnings.filterwarnings("ignore")


class TeacherDataLoader:
    """WebDataset feature iterator for one teacher / modality."""

    def __init__(self, modality: str, model_name: str, device: str = "cuda"):
        self.modality = modality
        self.model_name = model_name
        self.device = device

        config_path = project_root / f"configs/teacher/{model_name}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        self.teacher_model = build_model_from_config_file(str(config_path), device=device)
        self.teacher_model.eval()
        self.transform = get_model_transform(model_name)
        self.data_urls = glob.glob(train_dir[modality])
        if not self.data_urls:
            raise FileNotFoundError(f"No tar files for pattern: {train_dir[modality]}")

    def create_dataloader(self, num_batches: int, batch_size: int):
        """Yield L2-normalized teacher feature batches."""
        num_shards = len(self.data_urls)
        num_workers = min(4, max(0, num_shards - 1))

        dataset = (
            wds.WebDataset(self.data_urls, shardshuffle=True, empty_check=False)
            .decode("pil", handler=wds.warn_and_continue)
            .to_tuple("jpg;png;jpeg", handler=wds.warn_and_continue)
            .map_tuple(self._process_image)
        )

        def collate_fn(batch):
            return [item[0] for item in batch]

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            drop_last=True,
        )

        with torch.no_grad():
            try:
                from transformers.image_processing_base import BatchFeature
            except ImportError:
                BatchFeature = dict

            for i, batch in enumerate(loader):
                if i >= num_batches:
                    break
                valid = [
                    img for img in batch
                    if img is not None and isinstance(img, (torch.Tensor, dict, BatchFeature))
                ]
                if not valid:
                    continue

                processed = []
                for img in valid:
                    if isinstance(img, torch.Tensor):
                        processed.append(img)
                    elif isinstance(img, (dict, BatchFeature)):
                        pv = img.get("pixel_values", None)
                        if isinstance(pv, list) and pv:
                            import numpy as np
                            if isinstance(pv[0], np.ndarray):
                                pv = torch.from_numpy(pv[0])
                            elif isinstance(pv[0], torch.Tensor):
                                pv = pv[0]
                        elif not isinstance(pv, torch.Tensor):
                            import numpy as np
                            if isinstance(pv, np.ndarray):
                                pv = torch.from_numpy(pv)
                        if isinstance(pv, torch.Tensor):
                            if pv.dim() == 4 and pv.shape[0] == 1:
                                pv = pv.squeeze(0)
                            processed.append(pv)

                if not processed:
                    continue
                inputs = {"pixel_values": torch.stack(processed).to(self.device)}
                outputs = self.teacher_model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                if outputs.dim() > 2:
                    outputs = outputs.flatten(start_dim=1)
                yield F.normalize(outputs, p=2, dim=-1)

    def _process_image(self, img):
        try:
            return None if img is None else self.transform(img)
        except Exception as e:
            print(f"  Image transform error: {type(e).__name__}: {e}")
            return None


def analyze_teacher(
    modality: str,
    num_samples: int = 5000,
    batch_size: int = 128,
    device: Optional[str] = None,
    output_dir: str = "teacher_stats/results",
) -> Optional[Dict]:
    """Analyze one modality stream; return stats dict or None on failure."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_name = MODALITY_TO_MODEL.get(modality)
    if model_name is None:
        raise ValueError(f"No teacher mapping for modality: {modality}")

    print(f"\n{'=' * 70}")
    print(f"Analyzing: {modality} -> {model_name}")
    print(f"{'=' * 70}")

    try:
        data_loader = TeacherDataLoader(modality, model_name, device)
    except Exception as e:
        print(f"Failed to init loader: {e}")
        return None

    def dataloader(num_batches: int, batch_size: int):
        return data_loader.create_dataloader(num_batches, batch_size)

    analyzer = TeacherAnalyzer(
        teacher_id=f"{modality}_{model_name}",
        dataloader=dataloader,
        device=device,
        output_dir=output_dir,
    )

    try:
        stats = analyzer.collect_and_analyze(
            num_samples=num_samples,
            batch_size=batch_size,
            save_vectors=False,
        )
        print(f"Done: {modality}")
        return stats
    except Exception as e:
        print(f"Failed: {modality}: {e}")
        import traceback
        traceback.print_exc()
        return None


def analyze_all_teachers(
    modalities: Optional[list] = None,
    num_samples: int = 5000,
    batch_size: int = 128,
    device: Optional[str] = None,
    output_dir: str = "teacher_stats/results",
) -> Dict[str, Dict]:
    """Run analysis for each requested modality."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if modalities is None:
        modalities = list(MODALITY_TO_MODEL.keys())

    print("\n" + "=" * 70)
    print("Batch teacher analysis")
    print("=" * 70)
    print(f"Modalities: {modalities}")
    print(f"Samples: {num_samples}  batch={batch_size}  device={device}")
    print(f"Output: {output_dir}")

    all_stats = {}
    for modality in modalities:
        stats = analyze_teacher(
            modality=modality,
            num_samples=num_samples,
            batch_size=batch_size,
            device=device,
            output_dir=output_dir,
        )
        if stats is not None:
            all_stats[modality] = stats

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for modality, stats in all_stats.items():
        print(f"\n{modality} ({MODALITY_TO_MODEL[modality]}):")
        print(f"  samples={stats['num_samples']}")
        print(f"  Disp(Θ)={stats['angular_dispersion']:.6f} rad²")
        print(f"  mean_norm={stats.get('mean_norm', 'N/A')}")
    print(f"\nFinished {len(all_stats)}/{len(modalities)} modalities -> {output_dir}")
    return all_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze teacher angular dispersion")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=None,
        choices=list(MODALITY_TO_MODEL.keys()),
        help="Modalities to analyze (default: all in MODALITY_TO_MODEL)",
    )
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None, help="Default: cuda if available")
    parser.add_argument("--output_dir", type=str, default="teacher_stats/results")
    args = parser.parse_args()

    analyze_all_teachers(
        modalities=args.modalities,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )
