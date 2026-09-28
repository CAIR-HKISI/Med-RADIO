"""Offline distillation trainer.

Differences from :class:`src.trainer.distillation_trainer.DistillationTrainer`:

* No teacher modules in memory: teacher features are loaded from disk via
  :class:`src.data.cached_dataset_manager.CachedMultiDatasetManager`.
* Adds two extra losses on top of the per-teacher cls (``angle``) loss:
    - **Spatial loss** between the student adapter-projected patch grid and
      a single chosen *spatial teacher*'s patch grid (default: ``unimed_b``).
      We follow MedAlign: bilinearly upsample both grids to a common
      ``spatial_size`` (default 24x24 = 576 tokens), L2-normalise, take
      ``P @ P^T`` to obtain a ``(N, N)`` cosine-sim matrix per sample, and
      MSE against the teacher matrix.
    - **Orthogonality loss** on the student spatial adapter weight ``W``:
      ``\|W W^T - I\|_F^2 / D^2`` to regularise feature decorrelation.
* Student is :class:`MedencoderOffline`, whose ``forward`` returns a dict
  with ``cls``, ``patch_tokens``, ``patch_tokens_adapted``, and the two
  projection lists used for cls distillation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from accelerate import Accelerator
from tqdm import tqdm

from src.trainer.base_trainer import BaseTrainer
from src.trainer.distillation_trainer import angular_distance
from src.balancing import build_stream_balancer, AdaLossStreamBalancer


# ---------------------------------------------------------------------------
# Loss primitives
# ---------------------------------------------------------------------------
def _to_grid(x: torch.Tensor, side: int) -> torch.Tensor:
    """Reshape a flat patch tensor ``(B, N, D)`` into ``(B, D, side, side)``.

    Asserts ``N == side * side``.
    """
    b, n, d = x.shape
    assert n == side * side, f'expected N={side*side}, got {n}'
    return x.transpose(1, 2).reshape(b, d, side, side)


def _from_grid(x: torch.Tensor) -> torch.Tensor:
    b, d, h, w = x.shape
    return x.reshape(b, d, h * w).transpose(1, 2)  # (B, N, D)


def _resample_patches(x: torch.Tensor, target_side: int) -> torch.Tensor:
    """Bilinear-resample patch tokens to a ``target_side x target_side`` grid.

    Args:
        x: ``(B, N, D)`` with ``N`` a perfect square.
    """
    b, n, d = x.shape
    side = int(math.isqrt(n))
    if side * side != n:
        raise ValueError(f'patch count {n} is not a perfect square')
    grid = _to_grid(x, side)
    if side != target_side:
        grid = F.interpolate(
            grid, size=(target_side, target_side),
            mode='bilinear', align_corners=False,
        )
    return _from_grid(grid)


def spatial_similarity_loss(
    student_patch: torch.Tensor,
    teacher_patch: torch.Tensor,
    target_side: int = 24,
) -> torch.Tensor:
    """MedAlign-style cosine-similarity-matrix MSE.

    Both inputs are ``(B, N, D_*)``. Each is resampled to a common
    ``target_side`` grid, L2-normalised along D, then ``sim = P @ P^T`` is
    computed in fp32 and compared via MSE.
    """
    s = _resample_patches(student_patch.float(), target_side)
    t = _resample_patches(teacher_patch.float(), target_side)
    s = F.normalize(s, dim=-1)
    t = F.normalize(t, dim=-1)
    sim_s = torch.matmul(s, s.transpose(1, 2))  # (B, N, N)
    sim_t = torch.matmul(t, t.transpose(1, 2))
    return F.mse_loss(sim_s, sim_t)


def orthogonality_loss(weight: torch.Tensor) -> torch.Tensor:
    """``\|W W^T - I\|_F^2 / D^2``."""
    w = weight.float()
    d = w.shape[0]
    wwt = torch.matmul(w, w.transpose(0, 1))
    eye = torch.eye(d, device=w.device, dtype=w.dtype)
    return torch.sum((wwt - eye) ** 2) / (d * d)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class OfflineDistillationTrainer(BaseTrainer):
    """Offline distillation with cached teacher features."""

    def __init__(
        self,
        config: Dict[str, Any],
        model: nn.Module,
        teacher_weights: Dict[str, Any],
        teacher_configs: Dict[str, Any],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        accelerator: Optional[Accelerator] = None,
        balancer: Optional[nn.Module] = None,
    ):
        super().__init__(config, model, optimizer, scheduler, accelerator)

        self.imagenet_weight = teacher_weights.get('imagenet_weight', 1.0)
        self.medical_general_weights = teacher_weights.get('medical_general_weights', {})
        self.medical_specific_weights = teacher_weights.get('medical_specific_weights', {})

        # Teacher index mapping (used to pick the right student projector).
        self.modality_to_specific_teacher: Dict[str, int] = {}
        for idx, tc in enumerate(teacher_configs.get('medical_specific', [])):
            mod = tc.get('modality')
            if mod:
                self.modality_to_specific_teacher[mod] = idx

        # Teacher *name* mapping — used to pull the right entry out of the
        # cached ``teacher_feats`` dict per modality.
        self.imagenet_teacher_name = teacher_configs.get('imagenet_name', 'vit_b_16')
        self.medical_general_teacher_name = teacher_configs.get(
            'medical_general_name', 'unimed_b'
        )
        # modality -> specific teacher cache name
        self.medical_specific_names: Dict[str, str] = teacher_configs.get(
            'medical_specific_names', {}
        )

        loss_cfg = config.get('loss', {})
        self.cls_loss_type = loss_cfg.get('type', 'angle')
        self.spatial_weight = float(loss_cfg.get('spatial_weight', 1.0))
        self.orthogonality_weight = float(loss_cfg.get('orthogonality_weight', 0.01))
        self.spatial_target_side = int(loss_cfg.get('spatial_target_side', 24))
        # which cached teacher provides the spatial gt
        self.spatial_teacher_name = loss_cfg.get('spatial_teacher_name', 'unimed_b')

        # cache projector references through unwrap
        unwrapped = self.accelerator.unwrap_model(self.model)
        self.cached_general_projectors = getattr(unwrapped, 'general_projectors', None)
        self.cached_medical_projectors = getattr(unwrapped, 'medical_projectors', None)

        if self.accelerator.is_main_process:
            print('=== OfflineDistillationTrainer ===')
            print(f'  cls_loss_type:        {self.cls_loss_type}')
            print(f'  spatial_weight:       {self.spatial_weight}')
            print(f'  spatial_target_side:  {self.spatial_target_side}')
            print(f'  spatial_teacher:      {self.spatial_teacher_name}')
            print(f'  orthogonality_weight: {self.orthogonality_weight}')
            print(f'  imagenet teacher:     {self.imagenet_teacher_name}')
            print(f'  medical_general:      {self.medical_general_teacher_name}')
            print(f'  medical_specific:     {self.medical_specific_names}')

        # ------------------------------------------------------------- #
        # Stream-level multi-teacher balancer
        # ------------------------------------------------------------- #
        # Same naming convention as the online trainer. Streams that never
        # appear in the cache simply never get a loss; the balancer is
        # robust to that (it skips inactive streams per step).
        stream_names: List[str] = []
        static_weights: Dict[str, float] = {}

        # Imagenet stream is only meaningful if its name was registered.
        if teacher_configs.get('imagenet_name'):
            stream_names.append('imagenet')
            static_weights['imagenet'] = float(self.imagenet_weight)

        if teacher_configs.get('medical_general_name'):
            for modality, w in self.medical_general_weights.items():
                key = f'medical_general_{modality}'
                stream_names.append(key)
                static_weights[key] = float(w)

        for modality in self.modality_to_specific_teacher.keys():
            key = f'medical_specific_{modality}'
            stream_names.append(key)
            static_weights[key] = float(self.medical_specific_weights.get(modality, 1.0))

        balancer_cfg = dict(loss_cfg.get('balancer', {})) or {}
        balancer_name = balancer_cfg.pop('name', 'uniform')

        if balancer_name == 'uniform' and 'weights' not in balancer_cfg:
            balancer_cfg['weights'] = static_weights

        if balancer is not None:
            self.balancer = balancer
        elif len(stream_names) > 0:
            self.balancer = build_stream_balancer(
                balancer_name, stream_names, **balancer_cfg
            )
        else:
            self.balancer = None
        self.balancer_name = balancer_name
        self.stream_names = stream_names

        if self.accelerator.is_main_process:
            print(f'\n=== Stream Balancer (offline) ===')
            print(f'  Type: {balancer_name}')
            for n in stream_names:
                print(f'    - {n}  (static_weight={static_weights[n]:.3f})')

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_projector(self, kind: str, idx: int):
        projs = (
            self.cached_general_projectors if kind == 'general'
            else self.cached_medical_projectors
        )
        if projs is None or idx >= len(projs):
            return None
        return projs[idx]

    def _cls_loss(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        s = F.normalize(student_feat.float(), dim=-1)
        t = F.normalize(teacher_feat.float(), dim=-1)
        if self.cls_loss_type == 'cosine':
            return 1.0 - F.cosine_similarity(s, t, dim=-1).mean()
        if self.cls_loss_type == 'mse':
            return F.mse_loss(s, t)
        if self.cls_loss_type == 'l1':
            return F.l1_loss(s, t)
        if self.cls_loss_type == 'smooth_l1':
            return F.smooth_l1_loss(s, t)
        # default: angular distance squared
        return angular_distance(s, t, dim=-1).mean()

    @staticmethod
    def _move(t: torch.Tensor, device, dtype=None) -> torch.Tensor:
        t = t.to(device, non_blocking=True)
        if dtype is not None:
            t = t.to(dtype)
        return t

    # ------------------------------------------------------------------
    # Train loop
    # ------------------------------------------------------------------
    def train_epoch_combined_cached(
        self,
        epoch: int,
        combined_iter,
        num_batches: int,
        dataset_names: List[str],
    ):
        self.model.train()
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            pbar = tqdm(total=num_batches, desc=f'Epoch {epoch}')

        running = {'total': 0.0}

        for step, (x_enc, teacher_feats_per_mod, modality_labels) in enumerate(combined_iter):
            if step >= num_batches:
                break

            self.optimizer.zero_grad()

            x_enc = self._move(x_enc, self.device) if isinstance(x_enc, torch.Tensor) else x_enc
            student_out = self.model(x_enc)
            if not isinstance(student_out, dict):
                raise RuntimeError(
                    'OfflineDistillationTrainer expects MedencoderOffline that '
                    'returns a dict; got ' + str(type(student_out))
                )

            student_cls = student_out['cls']
            student_patch_adapted = student_out['patch_tokens_adapted']

            # 始终带梯度的初始 loss（避免 backward 时 grad_out 为 None）
            total_loss = 0.0 * student_cls.mean()
            stream_losses: Dict[str, torch.Tensor] = {}
            metrics: Dict[str, float] = {}

            # 拼接了多个模态，按顺序切片
            offset = 0
            for modality in dataset_names:
                bs_mod = sum(1 for m in modality_labels if m == modality)
                if bs_mod == 0:
                    continue

                start = offset
                end = start + bs_mod
                offset = end

                s_cls = student_cls[start:end]
                s_patch = student_patch_adapted[start:end]

                feats = teacher_feats_per_mod.get(modality, {})

                # ---------------- cls losses ---------------- #
                # Layer 1: ImageNet（当前实验未使用，可保留）
                if modality == 'imagenet' and self.imagenet_teacher_name in feats:
                    t = self._move(feats[self.imagenet_teacher_name]['cls'], self.device, torch.float32)
                    if 'projections' in student_out and self.imagenet_teacher_name in student_out['projections']:
                        sp = student_out['projections'][self.imagenet_teacher_name][start:end]
                    else:
                        sp = s_cls
                    l = self._cls_loss(sp.float(), t)
                    stream_losses['imagenet'] = l
                    metrics['stream/imagenet/raw'] = l.item()

                # Layer 2: medical_general（当前为 None，不触发）
                if (modality != 'imagenet'
                        and self.medical_general_teacher_name
                        and self.medical_general_teacher_name in feats
                        and modality in self.medical_general_weights):
                    t = self._move(feats[self.medical_general_teacher_name]['cls'],
                                self.device, torch.float32)
                    if 'projections' in student_out and self.medical_general_teacher_name in student_out['projections']:
                        sp = student_out['projections'][self.medical_general_teacher_name][start:end]
                    else:
                        sp = s_cls
                    l = self._cls_loss(sp.float(), t)
                    stream_losses[f'medical_general_{modality}'] = l
                    metrics[f'stream/medical_general_{modality}/raw'] = l.item()

                # Layer 3: medical_specific
                spec_name = self.medical_specific_names.get(modality)
                if spec_name and spec_name in feats:
                    # 从 student 的 projections 字典中取该教师的投影，并切片
                    if 'projections' in student_out and spec_name in student_out['projections']:
                        sp = student_out['projections'][spec_name][start:end]
                    else:
                        sp = s_cls
                    t = self._move(feats[spec_name]['cls'], self.device, torch.float32)
                    # print(f"Processing {spec_name}, sp.shape: {sp.shape}, t.shape: {t.shape}")
                    l = self._cls_loss(sp.float(), t)
                    stream_losses[f'medical_specific_{modality}'] = l
                    metrics[f'stream/medical_specific_{modality}/raw'] = l.item()

                # ---------------- spatial loss ---------------- #
                if (self.spatial_weight > 0
                        and modality != 'imagenet'
                        and self.spatial_teacher_name in feats
                        and 'patch' in feats[self.spatial_teacher_name]):
                    t_patch = self._move(
                        feats[self.spatial_teacher_name]['patch'],
                        self.device, torch.float32,
                    )
                    l_sp = spatial_similarity_loss(
                        s_patch, t_patch,
                        target_side=self.spatial_target_side,
                    )
                    total_loss = total_loss + self.spatial_weight * l_sp
                    metrics[f'aux/spatial/{modality}'] = l_sp.item()

            # ---------------- balancer combine of cls streams ---------------- #
            if self.balancer is not None and len(stream_losses) > 0:
                balancer_inner = self.accelerator.unwrap_model(self.balancer)
                if isinstance(balancer_inner, AdaLossStreamBalancer) and self.accelerator.num_processes > 1:
                    reduced: Dict[str, torch.Tensor] = {
                        k: self.accelerator.reduce(v.detach(), reduction='mean')
                        for k, v in stream_losses.items()
                    }
                    cls_total, used_w = self.balancer(stream_losses, update_ema=False)
                    active_idx = [balancer_inner.name_to_idx[k] for k in stream_losses.keys()]
                    det = torch.stack([reduced[k].float() for k in stream_losses.keys()])
                    balancer_inner._update_ema(active_idx, det)
                else:
                    cls_total, used_w = self.balancer(stream_losses)
                total_loss = total_loss + cls_total
                for k, w in used_w.items():
                    metrics[f'stream/{k}/weight'] = float(w)
                    metrics[f'stream/{k}/weighted'] = float(w) * stream_losses[k].item()
                if hasattr(balancer_inner, 'sigma'):
                    sig = balancer_inner.sigma.detach().cpu().tolist()
                    for i, n in enumerate(balancer_inner.stream_names):
                        metrics[f'balancer/sigma/{n}'] = float(sig[i])
                if hasattr(balancer_inner, 'loss_ema'):
                    ema = balancer_inner.loss_ema.detach().cpu().tolist()
                    for i, n in enumerate(balancer_inner.stream_names):
                        metrics[f'balancer/ema/{n}'] = float(ema[i])

            # ---------------- orthogonality loss ---------------- #
            if self.orthogonality_weight > 0:
                unwrapped = self.accelerator.unwrap_model(self.model)
                if hasattr(unwrapped, 'spatial_adapter') and unwrapped.spatial_adapter is not None:
                    w = unwrapped.spatial_adapter.weight
                    l_ortho = orthogonality_loss(w)
                    total_loss = total_loss + self.orthogonality_weight * l_ortho
                    metrics['aux/ortho'] = l_ortho.item()

            # 确保所有投影器参数都参与梯度图（避免 DDP 报 unused parameters）
            if 'projections' in student_out:
                for proj_name, proj_tensor in student_out['projections'].items():
                    # proj_tensor 形状为 (B_mod, dim)，取均值得到一个标量，乘 0 不改变 loss
                    total_loss = total_loss + 0.0 * proj_tensor.mean()
            # ---------------- backward ---------------- #
            # self.accelerator.backward(total_loss)
            # grad_clip = self.config.get('advanced', {}).get(
            #     'gradient_clip', self.config.get('grad_clip', 0)
            # )
            # if grad_clip and grad_clip > 0:
            #     self.accelerator.clip_grad_norm_(self.model.parameters(), grad_clip)
            # self.optimizer.step()
            # if self.scheduler is not None:
            #     self.scheduler.step()

            # ---------------- backward ---------------- #
            self.accelerator.backward(total_loss)

            # ==================== 调试：打印未收到梯度的参数名 ====================
            if self.accelerator.is_main_process:   # 只在主进程打印，避免刷屏
                import torch.distributed as dist
                unused_names = []
                for name, param in self.model.named_parameters():
                    if param.grad is None and param.requires_grad:
                        unused_names.append(name)
                if unused_names:
                    print(f'[Rank {dist.get_rank()}] Unused parameters (no grad):')
                    for n in unused_names:
                        print(f'  - {n}')
                    # 如果想直接报错并退出，可以打开下面这行
                    # raise RuntimeError(f'Unused parameters detected: {unused_names}')
            # ======================================================================

            grad_clip = self.config.get('advanced', {}).get(
                'gradient_clip', self.config.get('grad_clip', 0)
            )

            if grad_clip and grad_clip > 0:
                self.accelerator.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            running['total'] += total_loss.item()
            self.global_step += 1

            if self.accelerator.is_main_process:
                pbar.update(1)
                if step % 16 == 0:
                    log_metrics = dict(metrics)
                    log_metrics['loss/total'] = total_loss.item()
                    if self.scheduler is not None:
                        log_metrics['lr'] = self.scheduler.get_last_lr()[0]
                    self.log_metrics(log_metrics, self.global_step)

        if self.accelerator.is_main_process:
            pbar.close()
            self.log(
                f'[Epoch {epoch}] avg_total_loss={running["total"] / max(1, num_batches):.4f}'
            )
        return running

    # ------------------------------------------------------------------
    # Top-level driver mirroring DistillationTrainer.train.
    # ------------------------------------------------------------------
    def train(
        self,
        dataset_manager,
        image_size: int,
        batch_size: int,
        num_workers: int = 4,
        resume_from: Optional[str] = None,
    ):
        if resume_from and hasattr(self, 'load_checkpoint'):
            self.load_checkpoint(resume_from)

        epochs = self.config.get('epochs',
                                 self.config.get('training', {}).get('epochs', 100))
        save_freq = self.config.get('save_freq', 1)

        self.log(
            f'Offline distillation: epoch {self.current_epoch}->{epochs}; '
            f'datasets={dataset_manager.dataset_names}'
        )
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            combined_iter, num_batches, dataset_names = (
                dataset_manager.get_combined_loader(
                    epoch=epoch,
                    size=image_size,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    is_pretrain=True,
                )
            )
            metrics = self.train_epoch_combined_cached(
                epoch, combined_iter, num_batches, dataset_names,
            )
            self.log(f'Epoch {epoch}: train={metrics}')
            if (epoch + 1) % save_freq == 0 and hasattr(self, 'save_checkpoint'):
                self.save_checkpoint(epoch)
        self.log('Offline distillation: training complete.')
