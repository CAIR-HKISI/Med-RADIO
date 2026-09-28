import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
@Author: ZHANG Chu
@Description: Linear probing with pre-extracted features to avoid repeated encoder inference.
              Phase 1: extract and cache features for all splits.
              Phase 2: train/eval LP head purely on cached feature tensors.
@Usage:
    python scripts/train_lincls_cached.py --config configs/lincls/lincls_example.yaml
"""

# ==================================================================================
# 1. Global Setup & Imports
# ==================================================================================
import argparse
import yaml
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import wandb
from sklearn import metrics
from tqdm import tqdm
from datetime import datetime

from src.data.dataset_ds_config import DATASET_META
from src.data.dataset_ds import get_dataloader
from src.models import get_model_transform


# ==================================================================================
# 2. Utilities (shared with train_lincls_new.py)
# ==================================================================================

def fix_random_seeds():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def compute_metric(metric, outputs, targets):
    if metric == 'ACC':
        return accuracy(outputs, targets, topk=(1,))[0].item()
    elif metric == 'AUC':
        pos_score = outputs[:, 1] - outputs[:, 0]
        try:
            auc = metrics.roc_auc_score(targets.numpy(), pos_score.numpy())
            return 100 * auc
        except ValueError as e:
            if 'Only one class present in y_true' in str(e):
                return float('nan')
            raise
    elif metric == 'Recall':
        pred = outputs.argmax(1)
        return 100 * metrics.recall_score(targets.numpy(), pred.numpy())
    elif metric == 'F1':
        pred = outputs.argmax(1)
        return 100 * metrics.f1_score(targets.numpy(), pred.numpy())
    elif metric == 'Precision':
        pred = outputs.argmax(1)
        return 100 * metrics.precision_score(targets.numpy(), pred.numpy())
    else:
        raise ValueError(f"Unknown metric: {metric}")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class LPHead(nn.Module):
    def __init__(self, hidden_size, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.BatchNorm1d(hidden_size, affine=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_classes),
        )
        nn.init.normal_(self.fc[-1].weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x):
        return self.fc(x)


# ==================================================================================
# 3. Feature Extraction
# ==================================================================================

@torch.no_grad()
def extract_features(model, dataloader, device):
    """Run encoder once over a dataloader; return (feats [N,D], labels [N]).

    Uses float32 to avoid bf16 NaN/Inf in attention for some pretrained
    encoders (notably ViT-L after distillation). LP is run once per epoch
    so the memory/perf cost is negligible.
    """
    model.eval()
    all_feats, all_labels = [], []

    for images, targets in tqdm(dataloader, desc="Extracting features", leave=False):
        images = images.to(device, non_blocking=True)
        out = model(images)
        if isinstance(out, tuple):
            out = out[0]
        elif isinstance(out, dict):
            out = out.get('embeddings') or out.get('features') or out.get('pooler_output')
        out = out.float().cpu()
        if not torch.isfinite(out).all():
            n_bad = (~torch.isfinite(out)).any(dim=-1).sum().item()
            print(f"  [WARN] {n_bad}/{out.size(0)} feature rows non-finite \u2014 replacing with 0.")
            out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        all_feats.append(out)
        all_labels.append(targets)

    return torch.cat(all_feats), torch.cat(all_labels)


# ==================================================================================
# 4. Head Training on Cached Features
# ==================================================================================

def train_epoch(head, feats, labels, criterion, optimizer, batch_size, device):
    head.train()
    N = feats.size(0)
    idx = torch.randperm(N)
    loss_meter = AverageMeter()

    for start in range(0, N, batch_size):
        batch_idx = idx[start:start + batch_size]
        x = feats[batch_idx].to(device)
        y = labels[batch_idx].to(device)
        out = head(x)
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_meter.update(loss.item(), x.size(0))

    return loss_meter.avg


def eval_epoch(head, feats, labels, criterion, batch_size, device):
    head.eval()
    N = feats.size(0)
    all_out, all_y = [], []
    loss_meter = AverageMeter()

    with torch.no_grad():
        for start in range(0, N, batch_size):
            x = feats[start:start + batch_size].to(device)
            y = labels[start:start + batch_size].to(device)
            out = head(x)
            loss = criterion(out, y)
            loss_meter.update(loss.item(), x.size(0))
            all_out.append(out.cpu())
            all_y.append(y.cpu())

    return loss_meter.avg, torch.cat(all_out), torch.cat(all_y)


def train_head(train_feats, train_labels, val_feats, val_labels,
               hidden_size, num_classes, args, metric, device):
    head = LPHead(hidden_size, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()

    lr = getattr(args, 'lr', None)
    if lr is None:
        ngpu = int(os.getenv('WORLD_SIZE', '1'))
        blr = float(getattr(args, 'blr', 0.1))
        batch_size = int(getattr(args, 'batch_size', 128))
        lr = blr * ngpu * batch_size / 256
    print(f"=> Head learning rate: {lr}")

    optimizer = torch.optim.Adam(head.parameters(), lr=lr, betas=(0.9, 0.99),
                                 weight_decay=getattr(args, 'weight_decay', 0.0))

    max_epochs = getattr(args, 'epochs', 90)
    batch_size = int(getattr(args, 'batch_size', 128))
    best_val_loss = float('inf')
    best_state = None
    no_improve = 0
    patience = 10

    for epoch in range(max_epochs):
        train_loss = train_epoch(head, train_feats, train_labels, criterion,
                                 optimizer, batch_size, device)
        val_loss, val_out, val_y = eval_epoch(head, val_feats, val_labels,
                                              criterion, batch_size, device)
        val_score = compute_metric(metric, val_out, val_y)
        print(f"Epoch {epoch+1}: Train_Loss={train_loss:.4f}, Val_Loss={val_loss:.4f}, {metric}={val_score:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[Early Stop] {patience} epochs without improvement.")
                break

    head.load_state_dict(best_state)
    return head


# ==================================================================================
# 5. Model Loading (mirrors train_lincls_new.py)
# ==================================================================================

MODEL_REGISTRY = {
    # ── Students ──────────────────────────────────────────────────────────────
    "vit_student":      ("src.models.students.vit_student_lincls",  "ViTStudent",    None),
    "clip_student":     ("src.models.students.clip_student_lincls", "CLIPStudent",   None),
    "qwen3_vit":        ("src.models.students.qwen3_vit",           "Qwen3ViT",      None),
    # ── General ───────────────────────────────────────────────────────────────
    "siglip2":          ("src.models.teachers.siglip2",             "SigLIP2",       1152),
    "dinov2_vit":       ("src.models.teachers.dinov2",              "DinoV2",        None),
    # ── Pathology ─────────────────────────────────────────────────────────────
    "gpfm":             ("src.models.teachers.gpfm",                "GPFM",          1024),
    "panderm":          ("src.models.teachers.panderm",             "PanDerm",       1024),
    "monet":            ("src.models.teachers.monet",               "Monet",         1024),
    "mstar":            ("src.models.teachers.mstar",               "MSTAR",         1024),
    "h_optimus_1":      ("src.models.teachers.h_optimus_1",         "HOptimus1",     1536),
    "virchow2":         ("src.models.teachers.virchow2",            "Virchow2",      1280),
    # ── Radiology ─────────────────────────────────────────────────────────────
    "urfm":             ("src.models.teachers.urfm",                "URFM",          768),
    "usfm":             ("src.models.teachers.usfm",                "USFM",          768),
    "ultrafm":          ("src.models.teachers.ultra_fm",            "Ultra_FM",      768),
    "mri_clip":         ("src.models.teachers.mri_clip",            "MRICLIP",       512),
    "mr_clip":          ("src.models.teachers.mr_clip",             "MR_CLIP",       512),
    "rad_dino":         ("src.models.teachers.RAD_DINO",            "RAD_DINO",      768),
    "mmkd":             ("src.models.teachers.mmkd",                "MMKD",          512),
    # ── Ophthalmology ─────────────────────────────────────────────────────────
    "retizero":         ("src.models.teachers.retizero",            "RetiZero",      512),
    "retfound_mae":     ("src.models.teachers.retfound",            "RETFoundMAE",   1024),
    "retfound_dinov2":  ("src.models.teachers.retfound",            "RETFoundDINOv2",1024),
    "retfound_dinov3":  ("src.models.teachers.retfound",            "RETFoundDINOv3",1024),
    "eyeclip":          ("src.models.teachers.eyeclip",             "EyeCLIP",       768),
    # ── Chest X-Ray ───────────────────────────────────────────────────────────
    "chexfound":        ("src.models.teachers.chexfound",           "CheXFound",     1024),
    # ── Dermatology ───────────────────────────────────────────────────────────
    "visionfm":         ("src.models.teachers.visionfm",            "VisionFM",      768),
    # ── Echocardiography ──────────────────────────────────────────────────────
    "echocare":         ("src.models.teachers.echocare",            "EchoCare",      2048),
    # ── CT/MRI ────────────────────────────────────────────────────────────────
    "curia":            ("src.models.teachers.curia",               "Curia",         768),
    "curia2":           ("src.models.teachers.curia2",              "Curia2",        768),
    # ── CLIP variants ─────────────────────────────────────────────────────────
    "biomed_clip":      ("src.models.teachers.biomed_clip",         "BioMed_CLIP",   512),
    "pmc_clip":         ("src.models.teachers.pmc_clip",            "PMCCLIP",       768),
    "bmca_clip":        ("src.models.teachers.bmca_clip",           "BMCACLIP",      768),
    "pubmed_clip":      ("src.models.teachers.pubmed_clip",         "PubMedCLIP",    768),
    "unimed_b":         ("src.models.teachers.unimed_b",            "UniMed",        512),
    "unimed":           ("src.models.teachers.unimed",              "UniMed",        768),
}


# Models that support post-hoc external weight injection via args.pretrained
STUDENT_MODELS = {"vit_student", "clip_student", "dinov2_vit", "qwen3_vit"}


def load_encoder(model_name, freeze=True, pretrained_path=None):
    import importlib
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {model_name}")
    module_path, class_name, fixed_hidden = MODEL_REGISTRY[model_name]
    cls = getattr(importlib.import_module(module_path), class_name)

    model = cls(freeze=freeze)

    # Only inject external pretrained weights for student models
    if pretrained_path and model_name in STUDENT_MODELS:
        if hasattr(model, 'encoder'):
            from scripts.train_lincls_new import _load_encoder_weights
            _load_encoder_weights(model.encoder, pretrained_path)

    if fixed_hidden is not None:
        hidden_size = fixed_hidden
    elif hasattr(model, 'encoder') and hasattr(model.encoder, 'config'):
        hidden_size = model.encoder.config.hidden_size
    else:
        raise ValueError(f"Cannot infer hidden_size for '{model_name}'. Add it to MODEL_REGISTRY.")
    return model, hidden_size


# ==================================================================================
# 6. Main
# ==================================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--result_dir', type=str, default='results/cached')
    args_cmd = parser.parse_args()

    with open(args_cmd.config, 'r') as f:
        config = yaml.safe_load(f)

    class Args: pass
    args = Args()
    for k, v in config.items():
        setattr(args, k, v)
    if not hasattr(args, 'print_freq') or args.print_freq is None:
        args.print_freq = 10

    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wandb_project = getattr(args, 'wandb_project', None) or getattr(args, 'swanlab_project', 'med-encoder-lincls-cached')
    wandb_mode    = getattr(args, 'wandb_mode',    None) or getattr(args, 'swanlab_mode',    'online')
    wandb.init(
        project=wandb_project,
        mode=wandb_mode,
        name=getattr(args, 'experiment_name', None),
        notes=getattr(args, 'experiment_notes', None),
        config=vars(args),
    )

    experiment_name = getattr(args, 'experiment_name', 'exp')
    timestamp       = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(args_cmd.result_dir, exist_ok=True)
    results_json_path = os.path.join(
        args_cmd.result_dir, f'results_{experiment_name}_{timestamp}.json'
    )
    results_data = {'config': {k: str(v) for k, v in vars(args).items()}, 'results': []}

    # Normalise model_name → list so YAML can be either a string or a list
    raw_model_names = getattr(args, 'model_name', 'model')
    if isinstance(raw_model_names, str):
        raw_model_names = [raw_model_names]
    model_names = raw_model_names

    freeze_encoder = getattr(args, 'freeze', True)
    pretrained_path = getattr(args, 'pretrained', None) or None

    from transformers import ImageProcessingMixin
    from scripts.train_lincls_new import ProcessorWrapper

    # ------------------------------------------------------------------
    # Outer loop: one encoder at a time
    # ------------------------------------------------------------------
    for model_name in model_names:
        print(f"\n{'#'*60}\nModel: {model_name}\n{'#'*60}")

        encoder, hidden_size = load_encoder(model_name, freeze=freeze_encoder,
                                            pretrained_path=pretrained_path)
        encoder = encoder.to(args.device)
        encoder.eval()
        print(f"Encoder '{model_name}' loaded (hidden_size={hidden_size}).")

        # Val transform only — features are cached so no random augmentation
        base_transform = get_model_transform(model_name)

        if model_name in ('echocare', 'curia', 'curia2'):
            img_size = 256
        else:
            img_size = 224

        is_processor = isinstance(base_transform, ImageProcessingMixin) \
                       and model_name not in ('curia', 'curia2')

        if is_processor:
            pre = transforms.Resize((img_size, img_size), interpolation=3)
            feat_transform = ProcessorWrapper(base_transform, pre_transforms=pre)
        elif isinstance(base_transform, transforms.Compose):
            feat_transform = transforms.Compose(
                [transforms.Resize((img_size, img_size), interpolation=3)]
                + base_transform.transforms
            )
        else:
            feat_transform = transforms.Compose([
                transforms.Resize((img_size, img_size), interpolation=3),
                base_transform,
            ])

        # --------------------------------------------------------------
        # Per-dataset loop
        # --------------------------------------------------------------
        for dataset_name, dataset_cfg in DATASET_META.items():
            fix_random_seeds()
            print(f"\n{'='*40}\nDataset: {dataset_name}\n{'='*40}")
            num_classes = dataset_cfg['classes']
            metric      = dataset_cfg.get('metric', 'ACC')

            batch_size         = int(getattr(args, 'batch_size', 128))
            extract_batch_size = int(getattr(args, 'extract_batch_size', batch_size * 4))
            num_workers        = int(getattr(args, 'num_workers', 4))

            train_loader = get_dataloader(dataset_cfg, 'train', feat_transform,
                                          extract_batch_size, shuffle=False, num_workers=num_workers)
            val_loader   = get_dataloader(dataset_cfg, 'val',   feat_transform,
                                          extract_batch_size, shuffle=False, num_workers=num_workers)
            test_loader  = get_dataloader(dataset_cfg, 'test',  feat_transform,
                                          extract_batch_size, shuffle=False, num_workers=num_workers)

            # ---- Phase 1: Extract features ----------------------------
            t0 = time.time()
            print("Phase 1: Extracting features...")
            train_feats, train_labels = extract_features(encoder, train_loader, args.device)
            val_feats,   val_labels   = extract_features(encoder, val_loader,   args.device)
            test_feats,  test_labels  = extract_features(encoder, test_loader,  args.device)
            actual_dim = train_feats.shape[1]
            if actual_dim != hidden_size:
                print(f"  [WARN] Registry hidden_size={hidden_size} != actual feature dim={actual_dim}. "
                      f"Using actual dim.")
                hidden_size = actual_dim
            print(f"  Done in {time.time()-t0:.1f}s  "
                  f"train={train_feats.shape}, val={val_feats.shape}, test={test_feats.shape}")

            # ---- Phase 2: Train LP head --------------------------------
            print("Phase 2: Training LP head...")
            head = train_head(train_feats, train_labels, val_feats, val_labels,
                              hidden_size, num_classes, args, metric, args.device)

            # ---- Test -------------------------------------------------
            _, test_out, test_y = eval_epoch(head, test_feats, test_labels,
                                             nn.CrossEntropyLoss(), batch_size, args.device)
            _, val_out,  val_y  = eval_epoch(head, val_feats,  val_labels,
                                             nn.CrossEntropyLoss(), batch_size, args.device)

            best_val_score  = compute_metric(metric, val_out,  val_y)
            best_test_score = compute_metric(metric, test_out, test_y)

            print(f"\n{'-'*40}")
            print(f"[{model_name}] {dataset_name}: Val {metric}={best_val_score:.4f}, Test {metric}={best_test_score:.4f}")
            print(f"{'-'*40}")

            wandb.log({
                'model_name':                      model_name,
                'dataset':                         dataset_name,
                f'val_{metric.lower()}':           best_val_score,
                f'best_test_{metric.lower()}':     best_test_score,
            })

            results_data['results'].append({
                'model_name':                  model_name,
                'dataset':                     dataset_name,
                f'val_{metric.lower()}':       best_val_score,
                f'best_test_{metric.lower()}': best_test_score,
            })
            with open(results_json_path, 'w') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)

        # Release GPU memory before loading the next encoder
        del encoder
        torch.cuda.empty_cache()

    print(f"\n{'='*80}\nAll models & datasets completed! Results saved to {results_json_path}\n{'='*80}")


if __name__ == '__main__':
    main()
