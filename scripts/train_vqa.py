# """
# VQA Training Script for OmniMed VQA benchmark.

# Usage:
#     # single modality
#     python scripts/train_vqa.py --modality MRI --image_model vit_student

#     # all modalities
#     python scripts/train_vqa.py --modality all --image_model vit_student
# """

# import argparse
# import json
# import os
# import sys
# import time
# from collections import defaultdict
# from typing import Dict, List, Optional, Tuple

# import torch
# import torch.nn as nn
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import CosineAnnealingLR
# from torch.utils.data import DataLoader
# from torchvision import transforms

# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# from src.data.dataset_vqa import load_vqa_dataloaders, MODALITIES, QUESTION_TYPES
# from src.models.vqa.meter_vqa import METERLight, ModelConfig


# # ─────────────────────────────────────────────────────────────
# # Transforms
# # ─────────────────────────────────────────────────────────────
# TRAIN_TRANSFORM = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.RandomHorizontalFlip(),
#     transforms.ColorJitter(brightness=0.2, contrast=0.2),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                          std=[0.229, 0.224, 0.225]),
# ])

# EVAL_TRANSFORM = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                          std=[0.229, 0.224, 0.225]),
# ])


# # ─────────────────────────────────────────────────────────────
# # Text encoding helper
# # ─────────────────────────────────────────────────────────────
# def encode_qa(
#     tokenizer,
#     questions: List[str],
#     options:   List[List[str]],   # B × 4
#     device:    torch.device,
#     max_length: int = 128,
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#     Concatenate each question with its 4 options into 4 candidate strings:
#         "Q: <question> A: <option>"
#     Returns shape [B*4, L] ids and mask, so each candidate is scored independently.
#     """
#     texts = []
#     for q, opts in zip(questions, options):
#         for opt in opts:
#             texts.append(f"Q: {q} A: {opt}")

#     enc = tokenizer(
#         texts,
#         padding    = 'max_length',
#         truncation = True,
#         max_length = max_length,
#         return_tensors = 'pt',
#     )
#     return enc['input_ids'].to(device), enc['attention_mask'].to(device)


# # ─────────────────────────────────────────────────────────────
# # Forward pass → per-sample 4-class logits
# # ─────────────────────────────────────────────────────────────
# def forward_vqa(
#     model:     METERLight,
#     batch:     dict,
#     device:    torch.device,
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#     Returns:
#         logits : [B, 4]   score for each option
#         labels : [B]      ground-truth option index (0-3)
#     """
#     B = batch['image'].size(0)

#     # images: repeat each image 4 times → [B*4, C, H, W]
#     images = batch['image'].to(device)                  # [B, C, H, W]
#     images = images.unsqueeze(1).repeat(1, 4, 1, 1, 1)  # [B, 4, C, H, W]
#     images = images.view(B * 4, *images.shape[2:])       # [B*4, C, H, W]

#     # text: encode Q+option pairs → [B*4, L]
#     text_ids, text_mask = encode_qa(
#         model.tokenizer,
#         batch['question'],
#         batch['options'],
#         device,
#     )

#     # forward once for all B*4 candidates
#     outputs = model(images, text_ids, text_mask, task='vqa')

#     # logits from VQAClassifier: [B*4, num_answers]
#     # We only need a single scalar score per candidate → take the max or first logit
#     raw_logits = outputs['logits']          # [B*4, num_answers]
#     scores     = raw_logits[:, 0]           # [B*4]  scalar score per candidate
#     logits     = scores.view(B, 4)          # [B, 4]

#     labels = batch['gt_option_idx'].to(device)   # [B]
#     return logits, labels


# # ─────────────────────────────────────────────────────────────
# # One epoch
# # ─────────────────────────────────────────────────────────────
# def run_epoch(
#     model:      METERLight,
#     loader:     DataLoader,
#     device:     torch.device,
#     optimizer:  Optional[torch.optim.Optimizer] = None,
#     desc:       str = 'train',
# ) -> Tuple[float, float]:
#     """Returns (avg_loss, accuracy)"""
#     is_train = optimizer is not None
#     model.train() if is_train else model.eval()

#     total_loss, total_correct, total_samples = 0.0, 0, 0
#     criterion = nn.CrossEntropyLoss()

#     ctx = torch.enable_grad() if is_train else torch.no_grad()
#     with ctx:
#         for batch in loader:
#             logits, labels = forward_vqa(model, batch, device)
#             loss = criterion(logits, labels)

#             if is_train:
#                 optimizer.zero_grad()
#                 loss.backward()
#                 nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#                 optimizer.step()

#             B = labels.size(0)
#             total_loss    += loss.item() * B
#             total_correct += (logits.argmax(dim=1) == labels).sum().item()
#             total_samples += B

#     avg_loss = total_loss / max(total_samples, 1)
#     accuracy = total_correct / max(total_samples, 1)
#     return avg_loss, accuracy


# # ─────────────────────────────────────────────────────────────
# # Per-task accuracy on test set
# # ─────────────────────────────────────────────────────────────
# @torch.no_grad()
# def evaluate_per_task(
#     model:  METERLight,
#     loader: DataLoader,
#     device: torch.device,
# ) -> Dict[str, float]:
#     model.eval()
#     task_correct = defaultdict(int)
#     task_total   = defaultdict(int)

#     for batch in loader:
#         logits, labels = forward_vqa(model, batch, device)
#         preds = logits.argmax(dim=1)

#         for i, meta in enumerate(batch['meta']):
#             qtype = meta['question_type']
#             task_total[qtype]   += 1
#             task_correct[qtype] += int(preds[i] == labels[i])

#     return {
#         t: task_correct[t] / max(task_total[t], 1)
#         for t in QUESTION_TYPES
#     }
# @torch.no_grad()
# def evaluate(
#     model   : nn.Module,
#     loader  : DataLoader,
#     device  : torch.device,
# ) -> Dict[str, float]:
#     model.eval()
#     criterion = nn.CrossEntropyLoss()

#     all_preds, all_labels, all_qtypes = [], [], []
#     total_loss = 0.0

#     for batch in loader:
#         logits, labels = forward_vqa(model, batch, device)   # [B,4], [B]
#         loss = criterion(logits, labels)

#         B = labels.size(0)
#         total_loss += loss.item() * B

#         preds = logits.argmax(dim=1).cpu().tolist()
#         all_preds  .extend(preds)
#         all_labels .extend(labels.cpu().tolist())
#         all_qtypes .extend([m['question_type'] for m in batch['meta']])

#     n = len(all_labels)

#     # overall
#     overall_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / n

#     # per task
#     per_task = compute_per_task_accuracy(all_preds, all_labels, all_qtypes)

#     metrics = {
#         'loss':         total_loss / n,
#         'accuracy':     overall_acc,
#         **{f'acc_{k}': v for k, v in per_task.items()},
#     }
#     return metrics


# # ─────────────────────────────────────────────────────────────
# # Early stopping state
# # ─────────────────────────────────────────────────────────────
# class EarlyStopper:
#     """
#     patience += 1 when:
#       - val_loss does NOT decrease, AND
#       - best_test_acc does NOT improve
#     """
#     def __init__(self, patience: int = 10):
#         self.patience      = patience
#         self.counter       = 0
#         self.best_val_loss = float('inf')
#         self.best_test_acc = 0.0

#     def step(self, val_loss: float, test_acc: float) -> bool:
#         """Returns True if training should stop."""
#         val_improved  = val_loss  < self.best_val_loss
#         test_improved = test_acc  > self.best_test_acc

#         if val_improved:
#             self.best_val_loss = val_loss
#         if test_improved:
#             self.best_test_acc = test_acc

#         if val_improved or test_improved:
#             self.counter = 0
#         else:
#             self.counter += 1

#         return self.counter >= self.patience


# # ─────────────────────────────────────────────────────────────
# # Training loop for one modality
# # ─────────────────────────────────────────────────────────────
# def train_one_modality(
#     modality:    str,
#     loaders:     Dict[str, DataLoader],
#     model:       METERLight,
#     device:      torch.device,
#     args:        argparse.Namespace,
#     output_dir:  str,
# ) -> Dict:
#     print(f"\n{'═'*60}")
#     print(f"  Training  [{modality}]")
#     print(f"{'═'*60}")

#     optimizer = AdamW(
#         filter(lambda p: p.requires_grad, model.parameters()),
#         lr=args.lr, weight_decay=args.weight_decay
#     )
#     scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
#     stopper   = EarlyStopper(patience=args.patience)

#     train_loader = loaders['train']
#     val_loader   = loaders['val']
#     test_loader  = loaders['test']

#     best_ckpt_path = os.path.join(output_dir, f'{modality}_best.pth')
#     history = []

#     for epoch in range(1, args.epochs + 1):
#         t0 = time.time()

#         # ── train ──────────────────────────────────────────────
#         train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, 'train')
#         scheduler.step()

#         # ── validate ───────────────────────────────────────────
#         val_loss, val_acc = run_epoch(model, val_loader, device, desc='val')

#         elapsed = time.time() - t0
#         print(f"  Epoch {epoch:>3d}/{args.epochs}  "
#               f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
#               f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  "
#               f"({elapsed:.1f}s)")

#         # ── test whenever val_loss improves ────────────────────
#         val_improved = val_loss < stopper.best_val_loss
#         if val_improved:
#             test_loss, test_acc = run_epoch(model, test_loader, device, desc='test')
#             per_task_acc = evaluate_per_task(model, test_loader, device)

#             task_str = '  '.join(f"{k[:8]}={v:.3f}" for k, v in per_task_acc.items())
#             print(f"  {'─'*56}")
#             print(f"  ★ val improved → test  loss={test_loss:.4f}  acc={test_acc:.3f}")
#             print(f"    [{task_str}]")
#             print(f"  {'─'*56}")

#             # save best checkpoint
#             if test_acc > stopper.best_test_acc:
#                 torch.save({
#                     'epoch':        epoch,
#                     'model_state':  model.state_dict(),
#                     'test_acc':     test_acc,
#                     'per_task_acc': per_task_acc,
#                     'val_loss':     val_loss,
#                 }, best_ckpt_path)
#                 print(f"  ✔ best ckpt saved  → {best_ckpt_path}")
#         else:
#             test_acc     = stopper.best_test_acc
#             per_task_acc = {}

#         # ── early stopping ────────────────────────────────────
#         stop = stopper.step(val_loss, test_acc)

#         history.append({
#             'epoch': epoch, 'train_loss': train_loss, 'train_acc': train_acc,
#             'val_loss': val_loss, 'val_acc': val_acc,
#             'test_acc': test_acc if val_improved else None,
#         })

#         print(f"  patience counter: {stopper.counter}/{args.patience}")

#         if stop:
#             print(f"\n  [EarlyStopping] patience exhausted at epoch {epoch}.")
#             break

#     # ── final summary ─────────────────────────────────────────
#     print(f"\n  [{modality}] Best test_acc = {stopper.best_test_acc:.4f}")
#     return {
#         'modality':      modality,
#         'best_test_acc': stopper.best_test_acc,
#         'best_val_loss': stopper.best_val_loss,
#         'history':       history,
#     }


# # ─────────────────────────────────────────────────────────────
# # Main
# # ─────────────────────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser(description='OmniMed VQA Training')

#     # ── data ──────────────────────────────────────────────────
#     parser.add_argument('--splits_dir',  default='data/OmniMedVQA/splits')
#     parser.add_argument('--image_root',  default='data/OmniMedVQA/images')
#     parser.add_argument('--output_dir',  default='outputs/vqa')
#     parser.add_argument('--modality',    default='all',
#                         help=f"One of {MODALITIES} or 'all'")

#     # ── model ─────────────────────────────────────────────────
#     parser.add_argument('--image_model',   default='vit_student')
#     parser.add_argument('--text_model',    default='bert-base-uncased')
#     parser.add_argument('--fusion_hidden', type=int, default=512)
#     parser.add_argument('--num_layers',    type=int, default=6)
#     parser.add_argument('--num_heads',     type=int, default=8)
#     parser.add_argument('--dropout',       type=float, default=0.1)

#     # ── training ──────────────────────────────────────────────
#     parser.add_argument('--epochs',       type=int,   default=50)
#     parser.add_argument('--batch_size',   type=int,   default=32)
#     parser.add_argument('--lr',           type=float, default=1e-4)
#     parser.add_argument('--weight_decay', type=float, default=1e-2)
#     parser.add_argument('--num_workers',  type=int,   default=4)
#     parser.add_argument('--patience',     type=int,   default=10)

#     args = parser.parse_args()

#     # ── setup ─────────────────────────────────────────────────
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Device: {device}")
#     os.makedirs(args.output_dir, exist_ok=True)

#     # ── dataloaders ───────────────────────────────────────────
#     target_mods = None if args.modality == 'all' else [args.modality]
#     loaders = load_vqa_dataloaders(
#         splits_dir      = args.splits_dir,
#         image_root      = args.image_root,
#         batch_size      = args.batch_size,
#         num_workers     = args.num_workers,
#         modalities      = target_mods,
#         train_transform = TRAIN_TRANSFORM,
#         eval_transform  = EVAL_TRANSFORM,
#     )

#     # ── model config ──────────────────────────────────────────
#     cfg = ModelConfig(
#         text_model     = args.text_model,
#         image_model    = args.image_model,
#         fusion_hidden  = args.fusion_hidden,
#         num_layers     = args.num_layers,
#         num_heads      = args.num_heads,
#         dropout        = args.dropout,
#         loss_weights   = {'vqa': 1.0},
#     )

#     # ── train per modality ────────────────────────────────────
#     modalities_to_train = (
#         [m for m in MODALITIES if m in loaders]
#         if args.modality == 'all'
#         else [args.modality]
#     )

#     all_results = {}
#     for modality in modalities_to_train:
#         # fresh model for each modality
#         model = METERLight(cfg).to(device)

#         result = train_one_modality(
#             modality   = modality,
#             loaders    = loaders[modality],
#             model      = model,
#             device     = device,
#             args       = args,
#             output_dir = args.output_dir,
#         )
#         all_results[modality] = result

#     # ── global summary ────────────────────────────────────────
#     print(f"\n{'═'*60}")
#     print("  Final Results")
#     print(f"{'═'*60}")
#     for mod, res in all_results.items():
#         print(f"  {mod:<16}  best_test_acc = {res['best_test_acc']:.4f}")

#     # save results JSON
#     results_path = os.path.join(args.output_dir, 'results.json')
#     with open(results_path, 'w') as f:
#         # history list is json-serializable (no tensors)
#         json.dump(all_results, f, indent=2)
#     print(f"\n  results → {results_path}")


# if __name__ == '__main__':
#     main()

"""
VQA Training Script for OmniMed VQA benchmark.

Usage:
    python scripts/train_vqa.py --modality MRI --image_model vit_student
    python scripts/train_vqa.py --modality all --image_model vit_student
"""

import os
# 屏蔽 huggingface tokenizers fork 导致的多线程死锁警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset_vqa import load_vqa_dataloaders, MODALITIES, QUESTION_TYPES
from src.models.vqa.meter_vqa import METERLight, ModelConfig


# ─────────────────────────────────────────────────────────────
# Logging & Utils
# ─────────────────────────────────────────────────────────────
def setup_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger('train_vqa')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s  %(message)s', datefmt='%H:%M:%S')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(log_path, mode='a')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total_params, trainable_params)"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ─────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────
# Text encoding
# ─────────────────────────────────────────────────────────────
def encode_text(
    tokenizer,
    texts:      List[str],
    device:     torch.device,
    max_length: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    enc = tokenizer(texts, padding='max_length', truncation=True,
                    max_length=max_length, return_tensors='pt')
    return enc['input_ids'].to(device), enc['attention_mask'].to(device)


# ─────────────────────────────────────────────────────────────
# Forward  →  logits [B, 4]  +  labels [B] (Zero-Shot Q+A Match)
# ─────────────────────────────────────────────────────────────
def forward_vqa(
    model:  nn.Module,
    batch:  dict,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = batch['image'].size(0)
    images = batch['image'].to(device)

    with torch.no_grad():
        # 1. 抽取图像特征
        img_feats = model.image_encoder(images)
        if isinstance(img_feats, tuple):
            img_feats = img_feats[0]
        if img_feats.dim() > 2:
            img_feats = img_feats[:, 0, :]  # 取 [CLS] 特征 [B, D_img]

        # 2. 拼接完整的 "Q + A" 句子并抽取特征
        texts = []
        for q, opts in zip(batch['question'], batch['options']):
            for opt in opts:
                texts.append(f"Q: {q} A: {opt}")

        # 完整句子较长，max_length 设为 128 以免截断
        text_ids, text_mask = encode_text(model.tokenizer, texts, device, max_length=128)
        
        text_outputs = model.text_encoder(text_ids, attention_mask=text_mask, output_hidden_states=True)
        txt_feats = text_outputs.hidden_states[-1][:, 0, :]  # [B*4, D_txt]
        txt_feats = txt_feats.view(B, 4, -1)                 # [B, 4, D_txt]

    # 3. 维度无参数对齐 (插值)
    D_img = img_feats.size(-1)
    D_txt = txt_feats.size(-1)
    
    if D_img != D_txt:
        # F.interpolate 需要 [Batch, Channels, Length] 格式
        # mode='linear' 会将 D_img 的特征强制拉伸/压缩到 D_txt 相同的长度
        img_feats = torch.nn.functional.interpolate(
            img_feats.unsqueeze(1),  # -> [B, 1, D_img]
            size=D_txt,
            mode='linear',
            align_corners=False
        ).squeeze(1)  # -> [B, D_txt]

    # 4. 计算纯粹的余弦相似度
    img_feats = torch.nn.functional.normalize(img_feats, p=2, dim=-1)
    txt_feats = torch.nn.functional.normalize(txt_feats, p=2, dim=-1)
    
    # img_feats: [B, D_txt], txt_feats: [B, 4, D_txt] -> bmm
    logits = torch.bmm(txt_feats, img_feats.unsqueeze(-1)).squeeze(-1) # [B, 4]

    # 乘倍数避免 loss 计算极小，保证预测时 logits 拉开间隙
    logits = logits * 100.0 

    labels = batch['gt_option_idx'].to(device)
    return logits, labels

# ─────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────
def compute_per_task_accuracy(
    all_preds:  List[int],
    all_labels: List[int],
    all_qtypes: List[str],
) -> Dict[str, float]:
    correct: Dict[str, int] = defaultdict(int)
    total:   Dict[str, int] = defaultdict(int)
    for pred, label, qtype in zip(all_preds, all_labels, all_qtypes):
        total[qtype]   += 1
        correct[qtype] += int(pred == label)
    # Only return tasks that actually exist in the evaluating dataset
    return {qt: correct[qt] / total[qt] for qt in total if total[qt] > 0}


# ─────────────────────────────────────────────────────────────
# Train one epoch
# ─────────────────────────────────────────────────────────────
def train_epoch(
    model:     METERLight,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    device:    torch.device,
    epoch:     int,
) -> Tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, total_correct, total_n = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Train Ep {epoch}", leave=False, dynamic_ncols=True)

    for batch in pbar:
        logits, labels = forward_vqa(model, batch, device)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        B               = labels.size(0)
        batch_loss      = loss.item() * B
        batch_correct   = (logits.argmax(dim=1) == labels).sum().item()

        total_loss     += batch_loss
        total_correct  += batch_correct
        total_n        += B

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{batch_correct/B:.4f}"})

    return total_loss / total_n, total_correct / total_n


# ─────────────────────────────────────────────────────────────
# Evaluate  →  loss + overall acc + per-task acc
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model:  METERLight,
    loader: DataLoader,
    device: torch.device,
    desc:   str = "Eval",
) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()

    all_preds, all_labels, all_qtypes = [], [], []
    total_loss, total_n = 0.0, 0

    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)

    for batch in pbar:
        logits, labels = forward_vqa(model, batch, device)
        loss = criterion(logits, labels)
        
        B = labels.size(0)
        total_loss += loss.item() * B
        total_n    += B
        
        preds = logits.argmax(dim=1)
        all_preds  .extend(preds.cpu().tolist())
        all_labels .extend(labels.cpu().tolist())
        all_qtypes .extend(m['question_type'] for m in batch['meta'])

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{(preds==labels).sum().item()/B:.4f}"})

    overall_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / total_n
    per_task    = compute_per_task_accuracy(all_preds, all_labels, all_qtypes)

    return {
        'loss'    : total_loss / total_n,
        'accuracy': overall_acc,
        **{f'acc_{k}': v for k, v in per_task.items()},
    }


# ─────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────
class EarlyStopper:
    def __init__(self, patience: int = 10):
        self.patience      = patience
        self.counter       = 0
        self.best_val_loss = float('inf')
        self.best_test_acc = 0.0

    def step(self, val_loss: float, test_acc: float) -> bool:
        val_improved  = val_loss < self.best_val_loss
        test_improved = test_acc > self.best_test_acc
        
        if val_improved: self.best_val_loss = val_loss
        if test_improved: self.best_test_acc = test_acc
        
        if val_improved and test_improved:
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ─────────────────────────────────────────────────────────────
# Training loop (one modality)
# ─────────────────────────────────────────────────────────────
# def train_one_modality(
#     modality:   str,
#     loaders:    Dict[str, DataLoader],
#     model:      METERLight,
#     device:     torch.device,
#     args:       argparse.Namespace,
#     output_dir: str,
#     logger:     logging.Logger,
# ) -> Dict:
#     logger.info(f"\n{'═'*60}")
#     logger.info(f"  Training Started [{modality}]")
#     logger.info(f"{'═'*60}")

#     optimizer = AdamW(
#         filter(lambda p: p.requires_grad, model.parameters()),
#         lr=args.lr, weight_decay=args.weight_decay,
#     )
#     scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
#     stopper   = EarlyStopper(patience=args.patience)

#     best_ckpt_path    = os.path.join(output_dir, f'{modality}_best.pth')
#     best_test_metrics: Dict = {}
#     history: List[Dict]     = []

#     for epoch in range(1, args.epochs + 1):
#         t0 = time.time()

#         # ── train ─────────────────────────────────────────────
#         train_loss, train_acc = train_epoch(model, loaders['train'], optimizer, device, epoch)
#         scheduler.step()

#         # ── validate ──────────────────────────────────────────
#         val_metrics = evaluate(model, loaders['val'], device, desc=f"Val Ep {epoch}")
#         val_loss    = val_metrics['loss']
#         val_acc     = val_metrics['accuracy']

#         elapsed = time.time() - t0
#         logger.info(
#             f"Epoch {epoch:>3d}/{args.epochs}  "
#             f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
#             f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
#             f"({elapsed:.1f}s)"
#         )

#         # ── test only when val_loss improves ──────────────────
#         val_improved = val_loss < stopper.best_val_loss
#         test_acc     = stopper.best_test_acc

#         if val_improved:
#             test_metrics = evaluate(model, loaders['test'], device, desc=f"Test Ep {epoch}")
#             test_acc     = test_metrics['accuracy']

#             logger.info(f"  {'─'*56}")
#             logger.info(
#                 f"  ★ val_loss improved → "
#                 f"test_loss={test_metrics['loss']:.4f}  test_acc={test_acc:.4f}"
#             )
#             for qt in QUESTION_TYPES:
#                 key = f'acc_{qt}'
#                 if key in test_metrics:
#                     logger.info(f"    {qt:<30}: {test_metrics[key]:.4f}")
#             logger.info(f"  {'─'*56}")

#             if test_acc > stopper.best_test_acc:
#                 best_test_metrics = test_metrics
#                 torch.save({
#                     'epoch':        epoch,
#                     'model_state':  model.state_dict(),
#                     'optimizer':    optimizer.state_dict(),
#                     'val_loss':     val_loss,
#                     'test_metrics': test_metrics,
#                     'args':         vars(args),
#                 }, best_ckpt_path)
#                 logger.info(f"  ✔ best ckpt saved → {best_ckpt_path}")

#         # ── early stopping ────────────────────────────────────
#         should_stop = stopper.step(val_loss, test_acc)
#         logger.info(
#             f"  patience {stopper.counter}/{args.patience}  "
#             f"best_val_loss={stopper.best_val_loss:.4f}  "
#             f"best_test_acc={stopper.best_test_acc:.4f}"
#         )

#         history.append({
#             'epoch': epoch, 'train_loss': train_loss, 'train_acc': train_acc,
#             'val_loss': val_loss, 'val_acc': val_acc,
#             'test_acc': test_acc if val_improved else None,
#         })

#         if should_stop:
#             logger.info(f"\n  [EarlyStopping] patience exhausted at epoch {epoch}.")
#             break

#     logger.info(f"\n  [{modality}] Best test_acc = {stopper.best_test_acc:.4f}")
#     if best_test_metrics:
#         for qt in QUESTION_TYPES:
#             key = f'acc_{qt}'
#             if key in best_test_metrics:
#                 logger.info(f"    {qt:<30}: {best_test_metrics[key]:.4f}")

#     return {
#         'modality':          modality,
#         'best_val_loss':     stopper.best_val_loss,
#         'best_test_acc':     stopper.best_test_acc,
#         'best_test_metrics': best_test_metrics,
#         'history':           history,
#     }
# ─────────────────────────────────────────────────────────────
# Zero-Shot Testing loop (取代原本的训练循环)
# ─────────────────────────────────────────────────────────────
def train_one_modality(
    modality:   str,
    loaders:    Dict[str, DataLoader],
    model:      nn.Module,
    device:     torch.device,
    args:       argparse.Namespace,
    output_dir: str,
    logger:     logging.Logger,
) -> Dict:
    logger.info(f"\n{'═'*60}")
    logger.info(f"  Zero-Shot Evaluation Started [{modality}]")
    logger.info(f"  (No training parameters, strictly visual-text cosine match)")
    logger.info(f"{'═'*60}")

    # 直接跳过所有 Train/Val 环节，直接在 Test集 上推断
    t0 = time.time()
    
    test_metrics = evaluate(model, loaders['test'], device, desc=f"Zero-Shot Test")
    test_acc     = test_metrics['accuracy']
    test_loss    = test_metrics['loss']
    
    elapsed = time.time() - t0

    logger.info(f"  {'─'*56}")
    logger.info(f"  ★ Evaluation Done ({elapsed:.1f}s) → loss={test_loss:.4f}  acc={test_acc:.4f}")
    for qt in QUESTION_TYPES:
        key = f'acc_{qt}'
        if key in test_metrics:
            logger.info(f"    {qt:<30}: {test_metrics[key]:.4f}")
    logger.info(f"  {'─'*56}")

    return {
        'modality':          modality,
        'best_val_loss':     test_loss,
        'best_test_acc':     test_acc,
        'best_test_metrics': test_metrics,
        'history':           [],
    }

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='OmniMed VQA Training')

    parser.add_argument('--splits_dir',  default='/path/to/ds_data/VQA/OmniMedVQA/splits')
    parser.add_argument('--image_root',  default='/path/to/ds_data/VQA/OmniMedVQA')
    parser.add_argument('--output_dir',  default='results_vqa')
    parser.add_argument('--modality',    default='all',
                        help=f"One of {MODALITIES + ['all']}")

    parser.add_argument('--image_model',      default='vit_student')
    parser.add_argument('--pretrained_image', default=None, type=str, help='Path to pre-trained vision encoder (.pth)')
    parser.add_argument('--unfreeze_image',   action='store_true', help='Set this to unfreeze the image encoder')
    parser.add_argument('--text_model',       default='microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext')
    
    parser.add_argument('--fusion_hidden', type=int,   default=512)
    parser.add_argument('--num_layers',    type=int,   default=6)
    parser.add_argument('--num_heads',     type=int,   default=8)
    parser.add_argument('--dropout',       type=float, default=0.1)

    parser.add_argument('--epochs',       type=int,   default=1)
    parser.add_argument('--batch_size',   type=int,   default=64)
    parser.add_argument('--lr',           type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--num_workers',  type=int,   default=8)
    parser.add_argument('--patience',     type=int,   default=0)
    parser.add_argument('--seed',         type=int,   default=42)

    return parser.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(os.path.join(args.output_dir, 'train.log'))
    logger.info(f"Device : {device}")
    
    # 打印参数
    logger.info("="*40)
    logger.info("Training Config:")
    for k, v in vars(args).items():
        logger.info(f"  {k:<20} {v}")
    logger.info("="*40)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    target_mods = None if args.modality == 'all' else [args.modality]
    loaders = load_vqa_dataloaders(
        splits_dir      = args.splits_dir,
        image_root      = args.image_root,
        batch_size      = args.batch_size,
        num_workers     = args.num_workers,
        modalities      = target_mods,
        train_transform = TRAIN_TRANSFORM,
        eval_transform  = EVAL_TRANSFORM,
    )

    cfg = ModelConfig(
        text_model       = args.text_model,
        image_model      = args.image_model,
        pretrained_image = args.pretrained_image,
        freeze_image     = not args.unfreeze_image,
        fusion_hidden    = args.fusion_hidden,
        num_layers       = args.num_layers,
        num_heads        = args.num_heads,
        dropout          = args.dropout,
        loss_weights     = {'vqa': 1.0},
    )

    # modalities_to_train = (
    #     [m for m in MODALITIES if m in loaders]
    #     if args.modality == 'all'
    #     else [args.modality]
    # )
    if args.modality == 'all':
        modalities_to_train = ['all']
    else:
        modalities_to_train = [args.modality]


    all_results: Dict = {}
    for modality in modalities_to_train:
        # Load fresh model
        model = METERLight(cfg).to(device)
        
        # Log model & params just once
        if modality == modalities_to_train[0]:
            logger.info("="*40)
            logger.info(model)
            total_p, trainable_p = count_parameters(model)
            logger.info(f"Total Params     : {total_p:,}")
            logger.info(f"Trainable Params : {trainable_p:,} ({trainable_p/total_p:.2%})")
            logger.info("="*40)

        result = train_one_modality(
            modality   = modality,
            loaders    = loaders[modality],
            model      = model,
            device     = device,
            args       = args,
            output_dir = args.output_dir,
            logger     = logger,
        )
        all_results[modality] = result
        del model
        torch.cuda.empty_cache()

    logger.info(f"\n{'═'*60}")
    logger.info("  Final Results")
    logger.info(f"{'═'*60}")
    for mod, res in all_results.items():
        logger.info(f"  {mod:<16}  best_test_acc = {res['best_test_acc']:.4f}")
        for qt in QUESTION_TYPES:
            key = f'acc_{qt}'
            if key in res['best_test_metrics']:
                val = res['best_test_metrics'][key]
                logger.info(f"    {qt:<30}: {val:.4f}")

    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    logger.info(f"\n  results → {results_path}")


if __name__ == '__main__':
    main()