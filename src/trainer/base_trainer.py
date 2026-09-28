"""Base trainer class for all training tasks."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import swanlab
from accelerate import Accelerator


class BaseTrainer:
    """Base trainer with common training utilities."""
    
    def __init__(
        self,
        config: Dict[str, Any],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        accelerator: Optional[Accelerator] = None,
    ):
        """
        Args:
            config: Training configuration dictionary
            model: Model to train
            optimizer: Optimizer
            scheduler: Learning rate scheduler (optional)
            accelerator: Accelerate instance (optional)
        """
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        # Setup accelerator
        if accelerator is None:
            self.accelerator = Accelerator()
        else:
            self.accelerator = accelerator
        
        self.device = self.accelerator.device
        
        # Training state
        self.current_epoch = 0
        self.current_step = 0
        self.global_step = 0
        self.best_metric = float('inf')
        
        # Setup experiment directory
        self.setup_experiment_dir()
        
        # Setup logging
        self.setup_logging()
        
    def setup_experiment_dir(self):
        """Setup experiment directory structure."""
        exp_name = self.config.get('experiment_name', 'experiment')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Create experiment directory
        self.exp_dir = Path('experiments') / f"{exp_name}_{timestamp}"
        self.checkpoint_dir = self.exp_dir / 'checkpoints'
        self.log_dir = self.exp_dir / 'logs'
        
        # Create directories on main process only
        if self.accelerator.is_main_process:
            self.exp_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            
            # Save config
            import yaml
            config_path = self.exp_dir / 'config.yaml'
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
                
    def setup_logging(self):
        """Setup metric logging.

        Two sinks (each enabled independently):
          * **swanlab** -- primary online dashboard. Enabled by default;
            disable with ``logging.swanlab_enabled: false`` in the yaml or
            by setting ``SWANLAB_DISABLE=1``. Project / workspace are
            pinned to ``Med-RADIO`` / ``CHU`` (overridable via the yaml's
            ``swanlab_project`` / ``swanlab_workspace``).
          * **JSONL**   -- always-on local file
            ``<exp_dir>/logs/metrics.jsonl``. One json record per
            ``log_metrics`` call, suitable for downstream pandas analysis
            (see :mod:`src.balancing.analysis`).
        """
        self.swanlab_run = None
        self.metrics_jsonl = None

        if not self.accelerator.is_main_process:
            self.writer = None
            self.log_file = None
            return

        log_cfg = self.config.get('logging', {}) or {}
        exp_name = self.config.get('experiment_name', 'experiment')

        # ---------- swanlab ---------- #
        swanlab_enabled = log_cfg.get('swanlab_enabled', True) and (
            os.getenv('SWANLAB_DISABLE') in (None, '', '0')
        )
        if swanlab_enabled:
            try:
                self.swanlab_run = swanlab.init(
                    project=self.config.get('swanlab_project', 'Med-RADIO'),
                    workspace=self.config.get('swanlab_workspace', 'CHU'),
                    experiment_name=exp_name,
                    description=self.config.get(
                        'swanlab_description',
                        self.config.get('wandb_notes', ''),
                    ),
                    config=self.config,
                    logdir=str(self.log_dir),
                    mode=self.config.get('swanlab_mode', 'cloud'),
                )
            except Exception as e:
                print(f"[BaseTrainer] swanlab init failed: {e}")
                self.swanlab_run = None

        # writer is kept for legacy ``if self.writer:`` checks elsewhere.
        self.writer = self.swanlab_run

        # ---------- JSONL local dump ---------- #
        # Always on; trivially cheap and the canonical record for offline
        # cross-experiment analysis.
        self.metrics_jsonl = open(self.log_dir / 'metrics.jsonl', 'a')

        # ---------- text log ---------- #
        self.log_file = open(self.log_dir / 'train.log', 'w')

        # Persist the experiment directory path so launch scripts can find
        # the JSONL without parsing the timestamped folder name.
        try:
            (self.log_dir / 'EXP_DIR.txt').write_text(str(self.exp_dir))
        except Exception:
            pass
    
    def log(self, message: str, print_msg: bool = True):
        """Log message to file and optionally print."""
        if self.accelerator.is_main_process:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            log_msg = f"[{timestamp}] {message}"
            
            if print_msg:
                print(log_msg)
            
            if self.log_file:
                self.log_file.write(log_msg + '\n')
                self.log_file.flush()
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Fan a step's metrics out to all enabled sinks.

        Sinks: swanlab, and a local ``metrics.jsonl`` file under
        ``<exp_dir>/logs/``. Each sink is independently guarded with
        try/except so a logging hiccup never crashes training.

        ``metrics`` keys are passed through verbatim. Canonical naming used
        by :class:`DistillationTrainer` /
        :class:`OfflineDistillationTrainer`::

            loss/total
            stream/<stream_name>/raw       # raw per-stream scalar
            stream/<stream_name>/weight    # applied weight (static or learned)
            stream/<stream_name>/weighted  # weight * raw
            balancer/sigma/<stream_name>   # uncertainty internal state
            balancer/ema/<stream_name>     # adaloss internal state
            aux/spatial/<modality>         # offline spatial loss
            aux/ortho                      # offline orthogonality loss
            lr
        """
        if not self.accelerator.is_main_process:
            return
        step = step if step is not None else self.global_step

        log_dict: Dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            log_dict[key] = value

        # ---- swanlab ----
        if self.swanlab_run is not None:
            try:
                swanlab.log(log_dict, step=step)
            except Exception as e:
                print(f"[BaseTrainer] swanlab.log failed at step {step}: {e}")

        # ---- JSONL ----
        if self.metrics_jsonl is not None:
            record = {
                'step': int(step),
                'epoch': int(self.current_epoch),
                'time': time.time(),
                **log_dict,
            }
            try:
                self.metrics_jsonl.write(json.dumps(record) + '\n')
                self.metrics_jsonl.flush()
            except Exception as e:
                print(f"[BaseTrainer] metrics.jsonl write failed: {e}")
    
    def save_checkpoint(
        self, 
        epoch: int,
        is_best: bool = False,
        extra_state: Optional[Dict[str, Any]] = None
    ):
        """Save checkpoint."""
        if not self.accelerator.is_main_process:
            return
        
        # Prepare checkpoint
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model': self.accelerator.unwrap_model(self.model).state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler'] = self.scheduler.state_dict()
        
        if extra_state is not None:
            checkpoint.update(extra_state)
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / f'epoch_{epoch:03d}.pt'
        torch.save(checkpoint, checkpoint_path)
        self.log(f"Saved checkpoint to {checkpoint_path}")
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            self.log(f"Saved best checkpoint to {best_path}")
        
        # Keep only last N checkpoints
        max_keep = self.config.get('max_keep_ckpt', 10)
        checkpoints = sorted(self.checkpoint_dir.glob('epoch_*.pt'))
        if len(checkpoints) > max_keep:
            for ckpt in checkpoints[:-max_keep]:
                ckpt.unlink()
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint with automatic prefix handling for DDP/wrapper models."""
        self.log(f"Loading checkpoint from {checkpoint_path}")
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            self.log(f"Checkpoint loaded successfully from disk")
        except Exception as e:
            self.log(f"ERROR: Failed to load checkpoint file: {e}")
            raise
        
        # Load model - handle common wrapper prefixes
        try:
            model = self.accelerator.unwrap_model(self.model)
            state_dict = checkpoint['model']
            
            # Common prefixes from DDP, compiled models, etc.
            # Try to match the full model state dict by stripping wrapper prefixes
            target_keys = set(model.state_dict().keys())
            
            self.log(f"Model has {len(target_keys)} parameters")
            self.log(f"Checkpoint has {len(state_dict)} parameters")
            self.log(f"Sample checkpoint keys: {list(state_dict.keys())[:3]}")
            self.log(f"Sample model keys: {list(target_keys)[:3]}")
            
            # Try different prefix stripping strategies
            candidates = [
                ('_orig_mod.', {k[len('_orig_mod.'):]: v for k, v in state_dict.items() if k.startswith('_orig_mod.')}),
                ('module.', {k[len('module.'):]: v for k, v in state_dict.items() if k.startswith('module.')}),
                ('', state_dict),  # No prefix stripping
            ]
            
            # Pick the candidate with most matched keys
            valid_candidates = [(prefix, sd) for prefix, sd in candidates if sd]
            if valid_candidates:
                best_prefix, best_state = max(
                    valid_candidates, 
                    key=lambda c: len(target_keys & set(c[1].keys()))
                )
            else:
                best_prefix, best_state = '', state_dict
            
            n_matched = len(target_keys & set(best_state.keys()))
            self.log(f"Best prefix: '{best_prefix}', matched keys: {n_matched}/{len(target_keys)}")
            
            # Load state dict
            missing, unexpected = model.load_state_dict(best_state, strict=False)
            n_loaded = len(best_state) - len(unexpected)
            
            if best_prefix:
                self.log(f"Stripped prefix '{best_prefix}' from checkpoint keys")
            self.log(f"Loaded {n_loaded}/{len(best_state)} parameters, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected")
            
            if n_loaded == 0:
                raise RuntimeError(
                    f"No model weights matched from {checkpoint_path}. "
                    f"Sample checkpoint keys: {list(state_dict.keys())[:5]}, "
                    f"Sample model keys: {list(target_keys)[:5]}"
                )
        
        except Exception as e:
            self.log(f"ERROR during model state loading: {e}")
            raise
        
        # Load optimizer
        try:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.log(f"Optimizer state loaded")
        except Exception as e:
            self.log(f"WARNING: Failed to load optimizer state: {e}")
        
        # Load scheduler
        if self.scheduler is not None and 'scheduler' in checkpoint:
            try:
                self.scheduler.load_state_dict(checkpoint['scheduler'])
                self.log(f"Scheduler state loaded")
            except Exception as e:
                self.log(f"WARNING: Failed to load scheduler state: {e}")
        
        # Load training state
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_metric = checkpoint.get('best_metric', float('inf'))
        
        self.log(f"Resumed from epoch {self.current_epoch}, step {self.global_step}")
        
        # Return the starting epoch for training loop
        return self.current_epoch + 1  # Resume from next epoch
    
    def train_epoch(self, epoch: int, train_loader):
        """Train one epoch. Should be overridden by subclasses."""
        raise NotImplementedError("Subclass must implement train_epoch()")
    
    def validate(self, epoch: int, val_loader):
        """Validate. Should be overridden by subclasses."""
        raise NotImplementedError("Subclass must implement validate()")
    
    def train(
        self,
        train_loader,
        val_loader=None,
        resume_from: Optional[str] = None,
    ):
        """Main training loop."""
        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)
        
        epochs = self.config.get('epochs', 100)
        save_freq = self.config.get('save_freq', 1)
        val_freq = self.config.get('val_freq', 1)
        
        self.log(f"Starting training from epoch {self.current_epoch} to {epochs}")
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(epoch, train_loader)
            
            # Validate
            if val_loader is not None and (epoch + 1) % val_freq == 0:
                val_metrics = self.validate(epoch, val_loader)
            else:
                val_metrics = {}
            
            # Log epoch metrics
            self.log(f"Epoch {epoch}: train={train_metrics}, val={val_metrics}")
            
            # Save checkpoint
            if (epoch + 1) % save_freq == 0:
                is_best = False
                if val_metrics and 'loss' in val_metrics:
                    if val_metrics['loss'] < self.best_metric:
                        self.best_metric = val_metrics['loss']
                        is_best = True
                
                self.save_checkpoint(epoch, is_best=is_best)
        
        # Training finished
        self.log("Training completed!")
        if self.swanlab_run is not None:
            try:
                swanlab.finish()
            except Exception:
                pass
        if self.metrics_jsonl is not None:
            try:
                self.metrics_jsonl.close()
            except Exception:
                pass
        if self.log_file:
            self.log_file.close()
