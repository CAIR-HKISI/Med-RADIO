"""Linear classification trainer."""

from typing import Dict, Any, Optional
from tqdm import tqdm

import torch
import torch.nn as nn
from accelerate import Accelerator

from .base_trainer import BaseTrainer


class LinearClassificationTrainer(BaseTrainer):
    """Trainer for linear classification (evaluation)."""
    
    def __init__(
        self,
        config: Dict[str, Any],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        accelerator: Optional[Accelerator] = None,
        criterion: Optional[nn.Module] = None,
    ):
        """
        Args:
            config: Training configuration
            model: Model to train (encoder + classifier)
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            accelerator: Accelerate instance
            criterion: Loss function
        """
        super().__init__(config, model, optimizer, scheduler, accelerator)
        
        self.criterion = criterion if criterion else nn.CrossEntropyLoss()
        
    def train_epoch(self, epoch: int, train_loader):
        """Train one epoch (only compute loss)."""
        self.model.train()
        if self.accelerator.is_main_process:
            pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        else:
            pbar = train_loader
        epoch_loss = 0.0
        num_batches = 0
        for batch in pbar:
            images, targets = batch
            images = images.to(self.device)
            targets = targets.to(self.device)
            self.optimizer.zero_grad()
            outputs, _ = self.model(images)
            loss = self.criterion(outputs, targets)
            self.accelerator.backward(loss)
            if self.config.get('grad_clip', 0) > 0:
                self.accelerator.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            epoch_loss += loss.item()
            num_batches += 1
            # Log metrics
            if self.accelerator.is_main_process and self.global_step % 16 == 0:
                metrics = {
                    'train/loss': loss.item(),
                }
                if self.scheduler is not None:
                    metrics['lr'] = self.scheduler.get_last_lr()[-1]
                self.log_metrics(metrics, self.global_step)
                pbar.set_postfix({
                    'loss': loss.item(),
                })
            self.global_step += 1
        epoch_loss /= num_batches
        return {'loss': epoch_loss}
    
    def validate(self, epoch: int, val_loader, return_preds=False):
        """Validate model (only compute loss, optionally return preds/labels for external metric computation)."""
        self.model.eval()
        val_loss = 0.0
        num_batches = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                images, targets = batch
                images = images.to(self.device)
                targets = targets.to(self.device)
                outputs, _  = self.model(images)
                loss = self.criterion(outputs, targets)
                val_loss += loss.item()
                num_batches += 1
                if return_preds:
                    _, predicted = outputs.max(1)
                    all_preds.append(predicted.cpu())
                    all_labels.append(targets.cpu())
        val_loss /= num_batches
        if self.accelerator.is_main_process:
            self.log_metrics({
                'val/loss': val_loss,
            }, self.global_step)
        result = {'loss': val_loss}
        if return_preds:
            result['preds'] = torch.cat(all_preds).numpy()
            result['labels'] = torch.cat(all_labels).numpy()
        return result
