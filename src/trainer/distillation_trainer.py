"""Distillation trainer for medical encoder."""

from typing import Dict, Any, List, Optional
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from .base_trainer import BaseTrainer
from src.balancing import build_stream_balancer, AdaLossStreamBalancer


def angular_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12
) -> torch.Tensor:
    """
    Compute squared angular distance between student and teacher features.
    
    Mathematical Formula:
        θ(x,y)² where θ(x,y) = arccos(clip(x·y / (||x|| ||y||), -1, 1))
    
    Args:
        x: Student features [batch_size, feature_dim]
        y: Teacher features [batch_size, feature_dim]
        dim: Dimension along which to compute the distance
        eps: Small epsilon for numerical stability
        
    Returns:
        Squared angular distance θ(x,y)² of shape [batch_size]
    """
    if x.shape != y.shape:
        raise ValueError(
            f"Input tensors must have the same shape. Got x: {x.shape}, y: {y.shape}"
        )
    
    # Compute dot product along the feature dimension
    dot_product = torch.sum(x * y, dim=dim)
    
    # Compute norms with epsilon for numerical stability
    x_norm = torch.sqrt(torch.sum(x ** 2, dim=dim) + eps)
    y_norm = torch.sqrt(torch.sum(y ** 2, dim=dim) + eps)
    
    # Compute cosine similarity
    cos_sim = dot_product / (x_norm * y_norm)
    
    # Clamp to [-1, 1] to prevent NaN in arccos
    cos_sim = torch.clamp(cos_sim, min=-1.0, max=1.0)
    
    # Compute angular distance in radians
    theta = torch.acos(cos_sim)
    
    return theta ** 2

def _freeze_teacher(teacher, device):
    """准备教师：移到设备、eval模式、冻结参数"""
    if teacher is None:
        return None
    if isinstance(teacher, list):
        return [_freeze_teacher(t, device) for t in teacher]
        
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
         p.requires_grad = False
    return teacher

class DistillationTrainer(BaseTrainer):
    """Trainer for knowledge distillation with three-layer teacher structure."""
    
    def __init__(
        self,
        config: Dict[str, Any],
        model: nn.Module,
        imagenet_teacher: Optional[nn.Module],
        medical_general_teacher: Optional[nn.Module],
        medical_specific_teachers: List[nn.Module],
        teacher_configs: Dict[str, Any],
        teacher_weights: Dict[str, Any],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        accelerator: Optional[Accelerator] = None,
        ema: Optional[Any] = None,
        balancer: Optional[nn.Module] = None,
    ):
        """
        Args:
            config: Training configuration
            model: Student model to train
            imagenet_teacher: ImageNet general teacher (Layer 1)
            medical_general_teacher: Medical general teacher (Layer 2)
            medical_specific_teachers: List of modality-specific teachers (Layer 3)
            teacher_configs: Dict with teacher configs
            teacher_weights: Dict with weight configurations
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            accelerator: Accelerate instance
            ema: EMA model (optional)
        """
        super().__init__(config, model, optimizer, scheduler, accelerator)
        
        # Three-layer teacher structure
        # self.imagenet_teacher = imagenet_teacher
        # self.medical_general_teacher = medical_general_teacher
        # self.medical_specific_teachers = medical_specific_teachers
        device = self.accelerator.device
        self.imagenet_teacher = _freeze_teacher(imagenet_teacher, device)
        self.medical_general_teacher = _freeze_teacher(medical_general_teacher, device)
        self.medical_specific_teachers = _freeze_teacher(medical_specific_teachers, device)
        self.ema = ema
        
        # Parse teacher weights
        self.imagenet_weight = teacher_weights.get('imagenet_weight', 1.0)
        self.medical_general_weights = teacher_weights.get('medical_general_weights', {})
        self.medical_specific_weights = teacher_weights.get('medical_specific_weights', {})
        
        # Build modality-to-teacher-index mapping for Layer 3
        self.modality_to_specific_teacher = {}  # {modality: teacher_idx}
        for idx, teacher_config in enumerate(teacher_configs.get('medical_specific', [])):
            modality = teacher_config.get('modality')
            if modality:
                self.modality_to_specific_teacher[modality] = idx
        
        # Set teachers to eval mode
        if self.imagenet_teacher:
            self.imagenet_teacher.eval()
        if self.medical_general_teacher:
            self.medical_general_teacher.eval()
        for teacher in self.medical_specific_teachers:
            teacher.eval()
        
        # Log three-layer teacher structure
        if self.accelerator.is_main_process:
            print("\n=== Three-Layer Teacher Structure ===")
            
            if self.imagenet_teacher:
                print(f"Layer 1 - ImageNet Teacher:")
                print(f"  Model: {teacher_configs.get('imagenet', {}).get('target', 'N/A').split('.')[-1]}")
                print(f"  Weight: {self.imagenet_weight:.3f}")
            
            if self.medical_general_teacher:
                print(f"\nLayer 2 - Medical General Teacher:")
                print(f"  Model: {teacher_configs.get('medical_general', {}).get('target', 'N/A').split('.')[-1]}")
                print(f"  Per-modality weights:")
                for modality, weight in sorted(self.medical_general_weights.items()):
                    print(f"    {modality}: {weight:.3f}")
            
            if self.medical_specific_teachers:
                print(f"\nLayer 3 - Modality-Specific Teachers:")
                for modality, teacher_idx in sorted(self.modality_to_specific_teacher.items()):
                    teacher_cfg = teacher_configs.get('medical_specific', [])[teacher_idx]
                    teacher_name = teacher_cfg.get('target', 'N/A').split('.')[-1]
                    weight = self.medical_specific_weights.get(modality, 1.0)
                    print(f"  {modality}: {teacher_name} (weight: {weight:.3f})")
        
        # Get loss weights (removed general_weight/medical_weight, use balanced_weights only)
        
        # Get loss configuration from unified structure
        loss_config = config.get('loss', config.get('token_config', {}).get('loss', {}))
        
        # Support both 'type' and 'loss_type' keys
        loss_type_raw = loss_config.get('type', loss_config.get('loss_type', 'cosine'))
        
        # Handle loss configuration based on mode
        if loss_type_raw == 'balanced':
            # 'balanced' mode: use single loss type with per-teacher balanced weights
            # Default to 'cosine' loss for balanced mode
            self.loss_type = 'angle' # todo: replace with angle loss later
            self.loss_weights = None  # Don't use mixed loss
        elif loss_type_raw == 'mixed':
            # 'mixed' mode: use multiple loss types weighted (ignores balanced_weights)
            self.loss_type = 'mixed'
            self.loss_weights = loss_config.get('weights', loss_config.get('loss_weights', None))
        else:
            # Single loss type specified directly (cosine, mse, l1, angle, etc.)
            self.loss_type = loss_type_raw
            self.loss_weights = None
        
        if self.accelerator.is_main_process:
            print(f"\n=== Loss Configuration ===")
            print(f"  Loss mode: {loss_type_raw}")
            if loss_type_raw == 'balanced':
                print(f"  Single loss type: {self.loss_type}")
                print(f"  Per-teacher balanced weights will be applied in train loop")
            elif self.loss_type == 'mixed' and self.loss_weights:
                print(f"  Mixed loss configuration:")
                for loss_name, weight in self.loss_weights.items():
                    print(f"    - {loss_name}: {weight:.2f} ({weight*100:.0f}%)")
                print(f"  Balanced weights are IGNORED in mixed mode (mutually exclusive)")
            else:
                print(f"  Single loss type: {self.loss_type}")
            print(f"  Feature normalization: enabled (default)")
        
        if hasattr(self.model, 'medical_projectors'):
            target_param = next(self.model.parameters())
            target_dtype = target_param.dtype
            target_device = target_param.device
            for projector in self.model.medical_projectors:
                projector.to(dtype=target_dtype, device=target_device)
        self._setup_projector_cache()

        # ------------------------------------------------------------- #
        # Stream-level multi-teacher balancer
        # ------------------------------------------------------------- #
        # Build the set of stream names that the trainer can actually
        # produce a loss for in this run.  The naming convention matches
        # the keys used downstream for logging.
        stream_names: List[str] = []
        static_weights: Dict[str, float] = {}

        if self.imagenet_teacher is not None:
            stream_names.append("imagenet")
            static_weights["imagenet"] = float(self.imagenet_weight)

        if self.medical_general_teacher is not None:
            for modality, w in self.medical_general_weights.items():
                key = f"medical_general_{modality}"
                stream_names.append(key)
                static_weights[key] = float(w)

        for modality in self.modality_to_specific_teacher.keys():
            key = f"medical_specific_{modality}"
            stream_names.append(key)
            static_weights[key] = float(self.medical_specific_weights.get(modality, 1.0))

        balancer_cfg = dict(loss_config.get('balancer', {})) or {}
        balancer_name = balancer_cfg.pop('name', 'uniform')

        if balancer_name == 'uniform' and 'weights' not in balancer_cfg:
            # Default: feed the static yaml weights so that exp1 (all 1.0)
            # and exp5 (handcrafted divergence-inverse) work unchanged.
            balancer_cfg['weights'] = static_weights

        if balancer is not None:
            self.balancer = balancer
        else:
            self.balancer = build_stream_balancer(
                balancer_name, stream_names, **balancer_cfg
            )
        self.balancer_name = balancer_name
        self.stream_names = stream_names

        if self.accelerator.is_main_process:
            print(f"\n=== Stream Balancer ===")
            print(f"  Type: {balancer_name}")
            print(f"  Streams ({len(stream_names)}):")
            for n in stream_names:
                print(f"    - {n}  (static_weight={static_weights[n]:.3f})")

        # ------------------------------------------------------------- #
        # Build NAME-keyed projector lookup tables.  The `medical_projectors`
        # ModuleList on the student is laid out as
        #     [medical_general?] + [specific_0, specific_1, ...]
        # in the same order the configs are read in `train_v1.create_model`.
        # We mirror that layout here so Layer-3 can look up the projector by
        # modality name and never desync from the teacher list.
        # ------------------------------------------------------------- #
        offset = 1 if self.medical_general_teacher is not None else 0
        self.specific_proj_idx: Dict[str, int] = {}
        for modality, t_idx in self.modality_to_specific_teacher.items():
            self.specific_proj_idx[modality] = offset + t_idx
        if self.accelerator.is_main_process and self.cached_medical_projectors is not None:
            print(f"\n=== Specific projector → teacher dim ===")
            for m, p_idx in sorted(self.specific_proj_idx.items()):
                proj = self.cached_medical_projectors[p_idx]
                # last Linear in the MLP carries the teacher dim
                last = [l for l in proj.modules() if isinstance(l, nn.Linear)][-1]
                print(f"  {m:<14s}  proj[{p_idx}] -> {last.out_features}")
    
    def _setup_projector_cache(self):
        """Cache projector references from unwrapped model to handle DDP."""
        # Get unwrapped model (works for both single-GPU and multi-GPU)
        unwrapped = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
        
        # Cache projector references
        self.cached_general_projectors = getattr(unwrapped, 'general_projectors', None)
        self.cached_medical_projectors = getattr(unwrapped, 'medical_projectors', None)
        
        if self.accelerator.is_main_process:
            if self.cached_general_projectors:
                print(f"[Projector Cache] general_projectors: {len(self.cached_general_projectors)} layers")
            if self.cached_medical_projectors:
                print(f"[Projector Cache] medical_projectors: {len(self.cached_medical_projectors)} layers")

    def _get_projector(self, projector_type: str, index: int):
        """Safely get projector with bounds checking.
        
        Args:
            projector_type: 'general' or 'medical'
            index: Projector index
            
        Returns:
            Projector in fp32, or None if not available
        """
        projectors = self.cached_general_projectors if projector_type == 'general' else self.cached_medical_projectors
        
        if projectors is None or index >= len(projectors):
            return None
        
        return projectors[index]# .to(dtype=torch.float32)

    def compute_single_loss(
        self,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
        loss_type: str
    ) -> torch.Tensor:
        """Compute a single loss between student and teacher features.
        
        Args:
            student_feat: Student features (already normalized if needed)
            teacher_feat: Teacher features (already normalized if needed)
            loss_type: Type of loss - 'mse', 'cosine', 'smooth_l1', 'l1', 'angle'
        """
        if loss_type == 'cosine':
            # Cosine similarity loss (1 - cosine_similarity)
            loss = 1.0 - F.cosine_similarity(student_feat, teacher_feat, dim=-1).mean()
        elif loss_type == 'angle':
            # Angular distance loss: θ(x,y)² where θ is the angle between vectors
            # Uses the angular_distance function defined at the top of this file
            loss = angular_distance(student_feat, teacher_feat, dim=-1).mean()
        elif loss_type == 'smooth_l1':
            # Smooth L1 loss (Huber loss)
            loss = F.smooth_l1_loss(student_feat, teacher_feat, reduction='mean')
        elif loss_type == 'l1':
            # L1 loss
            loss = F.l1_loss(student_feat, teacher_feat, reduction='mean')
        elif loss_type == 'mse':
            # Mean squared error (L2 loss)
            loss = F.mse_loss(student_feat, teacher_feat, reduction='mean')
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        return loss
    
    def compute_distillation_loss(
        self,
        student_features: torch.Tensor,
        teacher_features: List[torch.Tensor]
    ) -> torch.Tensor:
        """Compute distillation loss with support for mixed loss types.
        
        Note:
            - If self.loss_type == 'mixed': Uses mixed loss (cosine+mse+l1 weighted by self.loss_weights),
              balanced_weights are NOT applied (mutually exclusive)
            - If self.loss_type != 'mixed': Uses single loss type, 
              balanced_weights are applied per-teacher in train_epoch_combined
        
        Args:
            student_features: Student model features
            teacher_features: List of teacher features
        
        Returns:
            Combined loss value
            
        Examples:
            # Single loss type (default)
            loss = compute_distillation_loss(student, teachers)
            
            # Mixed loss configured in config: loss.type='mixed', loss.weights={'cosine': 0.7, 'l1': 0.3}
            loss = compute_distillation_loss(student, teachers)
        """
        if len(teacher_features) == 0:
            return torch.tensor(0.0, device=self.device)
        
        # Normalize features once for all loss computations (always enabled)
        student_feat = F.normalize(student_features, dim=-1)
        teacher_feats = [F.normalize(tf, dim=-1) for tf in teacher_features]
        
        # Average teacher features
        if len(teacher_feats) > 1:
            teacher_feat = torch.stack(teacher_feats).mean(dim=0)
        else:
            teacher_feat = teacher_feats[0]
        
        # Compute loss based on self.loss_type
        if self.loss_type == 'mixed':
            # Mixed loss: compute multiple loss types and weight them
            # Balanced weights are ignored in this case (mutually exclusive)
            if self.loss_weights is None:
                raise ValueError("loss_weights must be provided when using mixed loss type")
            
            total_loss = 0.0
            total_weight = sum(self.loss_weights.values())
            
            for loss_name, weight in self.loss_weights.items():
                loss_value = self.compute_single_loss(student_feat, teacher_feat, loss_name)
                normalized_weight = weight / total_weight
                total_loss += normalized_weight * loss_value
            
            return total_loss
        else:
            # Single loss type
            # Balanced weights will be applied per-teacher in train_epoch_combined
            return self.compute_single_loss(student_feat, teacher_feat, self.loss_type)
    
    def train_epoch_combined(self, epoch: int, combined_iter, num_batches: int, dataset_names: List[str]):
        """
        Train one epoch with combined loader and three-layer teacher structure.

        Three-layer teacher architecture:
        - Layer 1 (ImageNet): Single teacher for ImageNet data, weight = imagenet_weight
        - Layer 2 (Medical General): Single teacher for all medical modalities, per-modality weights
        - Layer 3 (Medical Specific): Modality-specific teachers, per-modality single weight

        Args:
            epoch: Current epoch number
            combined_iter: Iterator from dataset_manager.get_combined_loader()
            num_batches: Total number of batches in this epoch
            dataset_names: List of all participating modality names (e.g., ['imagenet', 'CT', 'MRI', ...])

        Training flow:
        1. Get batch data: x_enc_combined (concatenated), x_dist_dict (per-modality), modality_labels
        2. Student forward pass on all data
        3. Split student features by modality
        4. Apply three-layer teachers to corresponding modalities with proper weights
        5. Accumulate weighted losses and backpropagate
        """
        self.model.train()
        # 添加epoch开始同步
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            pbar = tqdm(total=num_batches, desc=f'Epoch {epoch}')

        epoch_metrics = {'total_loss': 0.0}

        for step, (x_enc_combined, x_dist_dict, modality_labels) in enumerate(combined_iter):
            if step >= num_batches:
                break

            self.optimizer.zero_grad()

            # 1. Move student input to device
            if isinstance(x_enc_combined, torch.Tensor):
                x_enc_combined = x_enc_combined.to(self.device)
            elif isinstance(x_enc_combined, dict):
                x_enc_combined = {k: (v.to(self.device) if hasattr(v, 'to') else v)
                                  for k, v in x_enc_combined.items()}
            else:
                x_enc_combined = [img.to(self.device) if hasattr(img, 'to') else img for img in x_enc_combined]
            
            # check x_enc_combined shape
            print(f"\n Step {step}: x_enc_combined type: {type(x_enc_combined)}, shape: {x_enc_combined.shape if isinstance(x_enc_combined, torch.Tensor) else 'N/A'}")

            # ====== 修复：通过 unwrap_model 检查是否有 encoder 属性 ======
            # 但前向传播必须用 self.model（DDP-wrapped），不能用 unwrapped
            unwrapped = self.accelerator.unwrap_model(self.model)
            if hasattr(unwrapped, 'encoder'):
                student_features = self.model.module.encoder(x_enc_combined)  # DDP 下用 .module
            else:
                student_features = self.model(x_enc_combined)

            # 2. Student model forward pass - Use unwrapped model for DDP compatibility
            # unwrapped_model = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model

            # if hasattr(unwrapped_model, 'encoder') and hasattr(unwrapped_model.encoder, 'processor'):
            #     if isinstance(x_enc_combined, torch.Tensor):
            #         x_enc_combined = {'pixel_values': x_enc_combined}
            #     student_features = unwrapped_model.encoder(x_enc_combined)
            # elif hasattr(unwrapped_model, 'encoder'):
            #     student_features = unwrapped_model.encoder(x_enc_combined)
            # else:
            #     student_features = unwrapped_model(x_enc_combined)

            # check student_features format
            # print(student_features)


            # 3. Extract student features (handle dict/tuple/tensor/list)
            if isinstance(student_features, dict):
                student_feat = student_features.get('feat', student_features.get('cls'))
            elif isinstance(student_features, tuple):
                student_feat = student_features[0]
                
            # elif isinstance(student_features, list):
            #     student_feat = student_features[0]
            else:
                student_feat = student_features

            # total_loss = 0.0
            total_loss = torch.tensor(0.0, device=self.device, dtype=student_feat.dtype)
            teacher_losses = {}
            stream_losses: Dict[str, torch.Tensor] = {}
            idx = 0

            # 4. Process each modality with three-layer teacher structure
            for modality, x_dist in x_dist_dict.items():
                x_dist = x_dist.to(self.device)
                print(f"Processing modality: {modality}, x_dist shape: {x_dist.shape}")
                batch_size_mod = x_dist.shape[0]
                student_feat_mod = student_feat[idx:idx+batch_size_mod]
                idx += batch_size_mod

                # === Layer 1: ImageNet Teacher ===
                if modality == 'imagenet' and self.imagenet_teacher is not None:
                    with torch.no_grad():
                        # Convert Tensor to dict format for ViT models
                        teacher_input = x_dist
                        if hasattr(self.imagenet_teacher, 'processor') or 'ViT' in self.imagenet_teacher.__class__.__name__:
                            if isinstance(teacher_input, torch.Tensor):
                                teacher_input = {'pixel_values': teacher_input}

                        teacher_out = self.imagenet_teacher(teacher_input)

                        if isinstance(teacher_out, dict):
                            teacher_feat = teacher_out.get('feat', teacher_out.get('cls'))
                        elif isinstance(teacher_out, tuple):
                            teacher_cls, _ = teacher_out
                            teacher_feat = teacher_cls
                        else:
                            teacher_feat = teacher_out

                    # Project student features using general_projectors[0]
                    # if hasattr(self.model, 'general_projectors') and len(self.model.general_projectors) > 0:
                    #     projector = self.model.general_projectors[0].to(dtype=torch.float32)
                    #     student_feat_proj = projector(student_feat_mod.to(torch.float32))
                    # else:
                    #     student_feat_proj = student_feat_mod

                    projector = self._get_projector('general', 0)
                    if projector is not None:
                        student_feat_proj = projector(student_feat_mod.to(torch.float32))
                    else:
                        student_feat_proj = student_feat_mod


                    # Compute per-stream raw loss; the balancer combines all streams later.
                    loss_imagenet = self.compute_distillation_loss(student_feat_proj, [teacher_feat])
                    stream_losses['imagenet'] = loss_imagenet
                    teacher_losses['imagenet_raw'] = loss_imagenet.item()

                # === Layer 2 & 3: Medical Teachers (both general and specific) ===
                elif modality != 'imagenet':
                    # Layer 2: Medical General Teacher (applies to all medical modalities)
                    if self.medical_general_teacher is not None and modality in self.medical_general_weights:
                        with torch.no_grad():
                            # Convert Tensor to dict format for ViT models
                            teacher_input = x_dist
                            if hasattr(self.medical_general_teacher, 'processor') or 'ViT' in self.medical_general_teacher.__class__.__name__:
                                if isinstance(teacher_input, torch.Tensor):
                                    teacher_input = {'pixel_values': teacher_input}
                            teacher_out = self.medical_general_teacher(teacher_input)
                            if isinstance(teacher_out, dict):
                                teacher_feat = teacher_out.get('feat', teacher_out.get('cls'))
                            elif isinstance(teacher_out, tuple):
                                teacher_cls, _ = teacher_out
                                teacher_feat = teacher_cls
                            else:
                                teacher_feat = teacher_out

                        # Project student features using medical_projectors[0]
                        # if hasattr(self.model, 'medical_projectors') and len(self.model.medical_projectors) > 0:
                        #     projector = self.model.medical_projectors[0].to(dtype=torch.float32)
                        #     student_feat_proj = projector(student_feat_mod.to(torch.float32))
                        # else:
                        #     student_feat_proj = student_feat_mod

                        projector = self._get_projector('medical', 0)
                        if projector is not None:
                            student_feat_proj = projector(student_feat_mod.to(torch.float32))
                        else:
                            student_feat_proj = student_feat_mod

                        # Per-stream raw loss; balancer applies the weight.
                        loss_general = self.compute_distillation_loss(student_feat_proj, [teacher_feat])
                        stream_losses[f'medical_general_{modality}'] = loss_general
                        teacher_losses[f'{modality}_general_raw'] = loss_general.item()

                    # Layer 3: Medical Specific Teacher (if exists for this modality)
                    if modality in self.modality_to_specific_teacher:
                        teacher_idx = self.modality_to_specific_teacher[modality]
                        teacher = self.medical_specific_teachers[teacher_idx]
                        
                        with torch.no_grad():
                            # Convert Tensor to dict format for ViT models
                            teacher_input = x_dist
                            if hasattr(teacher, 'processor') or 'ViT' in teacher.__class__.__name__:
                                if isinstance(teacher_input, torch.Tensor):
                                    teacher_input = {'pixel_values': teacher_input}
                            teacher_out = teacher(teacher_input)
                            if isinstance(teacher_out, dict):
                                teacher_feat = teacher_out.get('feat', teacher_out.get('cls'))
                            elif isinstance(teacher_out, tuple):
                                teacher_cls, _ = teacher_out
                                teacher_feat = teacher_cls
                            else:
                                teacher_feat = teacher_out

                        # FIXED: Calculate projection index based on whether medical_general exists
                        # If medical_general_teacher exists: projectors[0] is for general, [1+] for specific
                        # If medical_general_teacher is None: projectors[0+] directly map to specific teachers
                        
                        if self.medical_general_teacher is not None:
                            medical_proj_idx = 1 + teacher_idx  # Offset by 1 (skip general teacher's projector)
                        else:
                            medical_proj_idx = teacher_idx  # No offset, direct mapping
                        # Override with the name-keyed table built in __init__
                        # (defensive: catches any drift between teacher list
                        # order and projector layout).
                        medical_proj_idx = self.specific_proj_idx.get(
                            modality, medical_proj_idx,
                        )

                        # if hasattr(self.model, 'medical_projectors') and medical_proj_idx < len(self.model.medical_projectors):
                        #     projector = self.model.medical_projectors[medical_proj_idx].to(dtype=torch.float32)
                        #     student_feat_proj = projector(student_feat_mod.to(torch.float32))
                        # else:
                        #     student_feat_proj = student_feat_mod

                        projector = self._get_projector('medical', medical_proj_idx)
                        if projector is not None:
                            student_feat_proj = projector(student_feat_mod.to(torch.float32))
                        else:
                            student_feat_proj = student_feat_mod

                        # Hard sanity check: student-side dim must match
                        # teacher-side dim before the angular distance.
                        # Mismatch ⇒ wrong projector slot was selected.
                        if student_feat_proj.shape[-1] != teacher_feat.shape[-1]:
                            raise RuntimeError(
                                f"[Layer-3 dim mismatch] modality={modality} "
                                f"teacher_idx={teacher_idx} proj_idx={medical_proj_idx} "
                                f"student_feat_proj={tuple(student_feat_proj.shape)} "
                                f"teacher_feat={tuple(teacher_feat.shape)}"
                            )

                        # Per-stream raw loss; balancer applies the weight.
                        loss_specific = self.compute_distillation_loss(student_feat_proj, [teacher_feat])
                        stream_losses[f'medical_specific_{modality}'] = loss_specific
                        teacher_losses[f'{modality}_specific_raw'] = loss_specific.item()

            # 5. Combine per-stream losses via the balancer
            if len(stream_losses) > 0:
                # Access the underlying module to read attributes (DDP wraps
                # only forward).  Forward dispatch still goes through
                # ``self.balancer`` so any DDP hooks fire correctly.
                balancer_inner = self.accelerator.unwrap_model(self.balancer)

                # AdaLoss does an internal EMA update; for DDP correctness
                # we feed it cross-rank-averaged scalars so all ranks share
                # the same buffer.  For other balancers the reduce is a
                # no-op as far as the optimization step is concerned.
                if isinstance(balancer_inner, AdaLossStreamBalancer) and self.accelerator.num_processes > 1:
                    reduced_for_ema: Dict[str, torch.Tensor] = {}
                    for k, v in stream_losses.items():
                        reduced_for_ema[k] = self.accelerator.reduce(v.detach(), reduction='mean')
                    # Run forward with EMA off, then explicitly update EMA
                    # using the reduced values.
                    total_loss, used_weights = self.balancer(stream_losses, update_ema=False)
                    active_idx = [balancer_inner.name_to_idx[k] for k in stream_losses.keys()]
                    det = torch.stack([reduced_for_ema[k].float() for k in stream_losses.keys()])
                    balancer_inner._update_ema(active_idx, det)
                else:
                    total_loss, used_weights = self.balancer(stream_losses)

                # Mirror weights into teacher_losses for backward-compatible logging
                # (used by the epoch-end summary print). The canonical
                # per-step metrics dict is built later from stream_losses /
                # used_weights directly so swanlab + jsonl get clean
                # ``stream/<name>/{raw,weight,weighted}`` keys.
                for k, w in used_weights.items():
                    teacher_losses[f'{k}_weight'] = float(w)
                    raw = stream_losses[k].item()
                    teacher_losses[f'{k}_weighted'] = float(w) * raw

            # 6. Backpropagation
            if len(stream_losses) > 0:
                loss = total_loss

                # Skip non-finite steps to avoid corrupting encoder weights.
                # An uncertainty/adaloss balancer with a runaway weight, or
                # a single bad batch, can produce inf/NaN loss; without this
                # guard one bad step poisons all downstream training.
                if not torch.isfinite(loss):
                    if self.accelerator.is_main_process:
                        print(
                            f"[WARN] non-finite loss={loss.item()} at "
                            f"step={self.global_step} epoch={self.current_epoch}; "
                            f"skipping optimizer step."
                        )
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    continue

                self.accelerator.backward(loss)
            # if len(teacher_losses) > 0:
            #     self.accelerator.backward(total_loss)
                
                # Gradient clipping
                grad_clip = self.config.get('advanced', {}).get('gradient_clip', 
                                                                  self.config.get('grad_clip', 0))
                if grad_clip > 0:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), grad_clip)
                
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                
                epoch_metrics['total_loss'] += loss.item()
                
                # EMA update
                if self.ema is not None:
                    self.ema.update(self.global_step * batch_size_mod * 2, batch_size_mod * 2)
                
                # Logging every 16 steps
                if self.accelerator.is_main_process and step % 16 == 0:
                    # Canonical metric keys (consumed by swanlab and
                    # metrics.jsonl). One series per stream per quantity.
                    metrics: Dict[str, float] = {
                        'loss/total': loss.item(),
                        'balancer/name': 0.0,  # placeholder; categorical
                                                # value is logged once via
                                                # config.
                    }
                    metrics.pop('balancer/name')

                    # Per-stream raw / weight / weighted (only for streams
                    # active in this step).
                    for sname, raw_t in stream_losses.items():
                        metrics[f'stream/{sname}/raw'] = raw_t.item()
                    for sname, w in used_weights.items():
                        metrics[f'stream/{sname}/weight'] = float(w)
                        raw_v = stream_losses[sname].item()
                        metrics[f'stream/{sname}/weighted'] = float(w) * raw_v

                    # Expose balancer's internal learnable / EMA state so
                    # users can plot how the dynamic weights drift over
                    # training. Cheap to do every 16 steps.
                    bal_inner = self.accelerator.unwrap_model(self.balancer)
                    if hasattr(bal_inner, 'sigma'):  # uncertainty
                        sig = bal_inner.sigma.detach().cpu().tolist()
                        for i, n in enumerate(bal_inner.stream_names):
                            metrics[f'balancer/sigma/{n}'] = float(sig[i])
                    if hasattr(bal_inner, 'loss_ema'):  # adaloss
                        ema = bal_inner.loss_ema.detach().cpu().tolist()
                        for i, n in enumerate(bal_inner.stream_names):
                            metrics[f'balancer/ema/{n}'] = float(ema[i])

                    if self.scheduler is not None:
                        metrics['lr'] = self.scheduler.get_last_lr()[0]

                    self.log_metrics(metrics, self.global_step)

                    # Compact progress bar: only show weighted streams.
                    pbar_metrics = {'total': f'{loss.item():.4f}'}
                    for sname, w in used_weights.items():
                        raw_v = stream_losses[sname].item()
                        # short label: drop the "medical_" prefix to keep pbar narrow
                        short = (sname
                                 .replace('medical_general_', 'gen_')
                                 .replace('medical_specific_', 'spc_'))
                        pbar_metrics[short] = f'{w * raw_v:.4f}'
                    pbar.set_postfix(pbar_metrics)
                
                self.global_step += 1
            # 在每个 step 结束后清理 GPU 缓存
            if step % 10 == 0:
                torch.cuda.empty_cache()

            if self.accelerator.is_main_process:
                pbar.update(1)
        
        if self.accelerator.is_main_process:
            pbar.close()
            
            # Print detailed loss summary at the end of epoch
            print("\n" + "=" * 80)
            print(f"Epoch {epoch} Loss Summary:")
            print("=" * 80)
            
            # Group losses by modality
            loss_groups = {}
            for key in teacher_losses.keys():
                # Extract modality name
                if key.startswith('imagenet'):
                    modality = 'ImageNet'
                else:
                    # Extract modality from key like 'CT_general_raw'
                    parts = key.split('_')
                    if len(parts) >= 2:
                        modality = parts[0]
                    else:
                        modality = 'Unknown'
                
                if modality not in loss_groups:
                    loss_groups[modality] = {}
                loss_groups[modality][key] = teacher_losses[key]
            
            # Print each modality's losses
            for modality in sorted(loss_groups.keys()):
                print(f"\n{modality}:")
                losses = loss_groups[modality]
                
                # Find raw, weight, and weighted values
                for base_name in sorted(set([k.rsplit('_', 1)[0] for k in losses.keys()])):
                    raw_key = f"{base_name}_raw"
                    weight_key = f"{base_name}_weight"
                    weighted_key = f"{base_name}_weighted"
                    
                    if raw_key in losses and weighted_key in losses:
                        raw_val = losses.get(raw_key, 0)
                        weight_val = losses.get(weight_key, 1.0)
                        weighted_val = losses.get(weighted_key, 0)
                        
                        teacher_type = base_name.replace(f'{modality}_', '').replace('imagenet_', '')
                        print(f"  {teacher_type:15s}: raw={raw_val:.6f} × weight={weight_val:.3f} = weighted={weighted_val:.6f}")
            
            print(f"\nTotal Loss: {epoch_metrics['total_loss']:.6f}")
            print("=" * 80 + "\n")
        
        # Average metrics
        epoch_metrics['total_loss'] /= num_batches
        # Gather metrics across all GPUs
        # if self.accelerator.num_processes > 1:
        # total_loss_tensor = torch.tensor(epoch_metrics['total_loss'], device=self.accelerator.device)
        # gathered_loss = self.accelerator.gather(total_loss_tensor)
        # epoch_metrics['total_loss'] = gathered_loss.mean().item()

            # epoch结束同步
        self.accelerator.wait_for_everyone()
        
        return epoch_metrics
    
    def train_epoch(self, epoch: int, dataloaders: Dict[str, Any]):
        """Deprecated: Use train_epoch_combined instead.
        
        This method is kept for BaseTrainer interface compatibility but is no longer used.
        The training pipeline now uses train_epoch_combined with MultiDatasetManager.
        """
        raise NotImplementedError(
            "train_epoch is deprecated. Please use train_epoch_combined with MultiDatasetManager instead. "
            "See the train() method for reference implementation."
        )
    
    def train(self, dataset_manager, image_size, batch_size, num_workers=4, val_loader=None, resume_from=None):
        """Main training loop with dataset manager (recommended for avoiding catastrophic forgetting).
        
        Args:
            dataset_manager: MultiDatasetManager instance
            image_size: Image size for training
            batch_size: Batch size per GPU
            num_workers: Number of data loading workers
            val_loader: Optional validation loader
            resume_from: Optional checkpoint path to resume from
        """
        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)
        
        epochs = self.config.get('epochs', 100)
        save_freq = self.config.get('save_freq', 1)
        val_freq = self.config.get('val_freq', 1)
        
        self.log(f"Starting training from epoch {self.current_epoch} to {epochs}")
        self.log(f"Training with dataset manager: {dataset_manager.dataset_names}")
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            
            # Get combined loader for this epoch (avoids catastrophic forgetting)
            combined_iter, num_batches, dataset_names = dataset_manager.get_combined_loader(
                epoch=epoch,
                size=image_size,
                batch_size=batch_size,
                num_workers=num_workers,
                is_pretrain=True
            )
            
            # Train
            train_metrics = self.train_epoch_combined(epoch, combined_iter, num_batches, dataset_names)
            
            # Validate
            if val_loader is not None and (epoch + 1) % val_freq == 0:
                val_metrics = self.validate(epoch, val_loader)
            else:
                val_metrics = {}
            
            # Log epoch metrics
            self.log(f"Epoch {epoch}: train={train_metrics}, val={val_metrics}")
            
            # Save checkpoint
            if (epoch + 1) % save_freq == 0:
                extra_state = {}
                if self.ema is not None:
                    extra_state['ema'] = self.ema.state_dict()
                self.save_checkpoint(epoch, extra_state=extra_state)
        
        self.log("Training completed!")
    
    def validate(self, epoch: int, val_loader):
        """Validate model."""
        self.model.eval()
        
        val_metrics = {'loss': 0.0}
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Add validation logic here if needed
                num_batches += 1
        
        if num_batches > 0:
            val_metrics['loss'] /= num_batches
        
        return val_metrics
