"""
 - 
"""

import torch
import json
from pathlib import Path
from typing import Callable, Optional
from tqdm import tqdm
from .core_statistics import compute_teacher_statistics


class TeacherAnalyzer:
    """"""
    
    def __init__(
        self,
        teacher_id: str,
        dataloader: Callable,
        device: Optional[str] = None,
        output_dir: str = "results"
    ):
        """
 Args:
 teacher_id: 
 dataloader: yield torch.Tensor, shape (batch_size, dim)
 device: 'cuda' 'cpu'
 output_dir: 
 """
        self.teacher_id = teacher_id
        self.dataloader = dataloader
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"[{teacher_id}] : {self.device}")
    
    def collect_and_analyze(
        self,
        num_samples: int,
        batch_size: int = 128,
        save_vectors: bool = False
    ) -> dict:
        """
 
 
 Args:
 num_samples: 
 batch_size: 
 save_vectors: 
 Returns:
 
 """
        print(f"\n{'='*60}")
        print(f": {self.teacher_id}")
        print(f": {num_samples}, : {batch_size}")
        print(f"{'='*60}\n")
        
        #
        vectors = self._collect_vectors(num_samples, batch_size)
        
        #
        print(f"\n...")
        stats = compute_teacher_statistics(
            vectors=vectors,
            teacher_id=self.teacher_id
        )
        
        #
        self._save_results(stats, save_vectors=save_vectors, vectors=vectors if save_vectors else None)
        
        #
        self._print_summary(stats)
        
        return stats
    
    def _collect_vectors(self, num_samples: int, batch_size: int) -> torch.Tensor:
        """"""
        all_vectors = []
        collected = 0
        
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        with tqdm(total=num_samples, desc=f"[{self.teacher_id}] ") as pbar:
            batch_idx = 0
            try:
                for batch_idx, batch_vectors in enumerate(self.dataloader(num_batches, batch_size)):
                    #
                    if not isinstance(batch_vectors, torch.Tensor):
                        batch_vectors = torch.tensor(batch_vectors, device=self.device)
                    else:
                        batch_vectors = batch_vectors.to(self.device)
                    
                    #
                    remaining = num_samples - collected
                    if len(batch_vectors) > remaining:
                        batch_vectors = batch_vectors[:remaining]
                    
                    all_vectors.append(batch_vectors)
                    collected += len(batch_vectors)
                    pbar.update(len(batch_vectors))
                    
                    if collected >= num_samples:
                        break
            except Exception as e:
                print(f"\n❌ Error during data collection at batch {batch_idx}: {e}")
                raise
        
        if len(all_vectors) == 0:
            raise ValueError(
                f"No vectors collected! The dataloader did not yield any data. "
                f"Expected {num_batches} batches, but got 0. "
                f"Please check if the dataloader is correctly configured."
            )
        
        return torch.cat(all_vectors, dim=0)
    
    def _save_results(self, stats: dict, save_vectors: bool = False, vectors: Optional[torch.Tensor] = None):
        """"""
        output_file = self.output_dir / f"teacher_{self.teacher_id}.json"
        
        #
        save_data = {
            "teacher_id": stats["teacher_id"],
            "num_samples": stats["num_samples"],
            "mean_direction": stats["mean_direction"].tolist(),
            "angular_dispersion": stats["angular_dispersion"],
            "mean_norm": stats["mean_norm"],
            "std_norm": stats["std_norm"],
        }
        
        if save_vectors and vectors is not None:
            save_data["vectors"] = vectors.cpu().tolist()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ : {output_file}")
    
    def _print_summary(self, stats: dict):
        """"""
        print(f"\n{'='*60}")
        print(f" [{self.teacher_id}] :")
        print(f"{'='*60}")
        print(f" : {stats['num_samples']}")
        print(f"\n ")
        print(f" μ_y (): ={len(stats['mean_direction'])}, ={torch.norm(stats['mean_direction']):.6f}")
        print(f"  Disp(Θ_y):       {stats['angular_dispersion']:.6f} rad²")
        print(f"                   ({stats['angular_dispersion'] * (180/3.14159)**2:.2f} deg²)")
        
        if 'mean_norm' in stats:
            print(f"\n ")
            print(f" : {stats['mean_norm']:.6f} ± {stats['std_norm']:.6f}")
        print(f"{'='*60}\n")
