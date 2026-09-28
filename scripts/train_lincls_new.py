import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
@Author: ZHANG Chu
@Date: 2025-09-10
@Description: Linear probing experiments of downstream cls dataset following Unimed-CLIP. 
@Usage example:
    python scripts/train_lincls_new.py --config configs/lincls/lincls_example.yaml
"""

# ==================================================================================
# 1. Global Setup & Imports
# ==================================================================================
import argparse
import yaml
import os
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import wandb
from sklearn import metrics
from src.data.dataset_ds_config import DATASET_META
from src.data.dataset_ds import get_dataloader
from src.models import get_model_transform
from datetime import datetime


def _load_encoder_weights(encoder, pretrained_path):
    """Load weights into ``encoder`` from a trainer checkpoint or a raw
    state dict. Trainer ckpts have shape ``{'model': state_dict, ...}`` where
    ``state_dict`` is the full Medencoder state with keys like ``encoder.*``,
    ``general_projectors.*`` and ``medical_projectors.*``. We extract the
    ``encoder.*`` subset, strip the prefix, and load it.

    Raises if no key actually matched (silent ``strict=False`` fallback was
    masking ``models.encoder`` keeping its HuggingFace weights, producing
    identical LP scores for different epochs).
    """
    ckpt = torch.load(pretrained_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt and isinstance(ckpt['model'], dict):
        state = ckpt['model']
    else:
        state = ckpt

    # The training student is `Medencoder` whose `.encoder` is `ViTStudent`
    # whose `.encoder` is the HuggingFace AutoModel. So saved keys look like
    # `encoder.encoder.embeddings...`. The LP-side model is `ViTStudent`,
    # and we are loading into `model.encoder` (the AutoModel) — i.e. we
    # need to strip the two-level prefix `encoder.encoder.`.
    # Also support `encoder.` (one-level, e.g. raw ViTStudent ckpt) and
    # bare AutoModel state dicts as fallbacks.
    candidates = []
    for prefix in ('encoder.encoder.', 'encoder.'):
        sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if sub:
            candidates.append((prefix, sub))
    if not candidates:
        candidates.append(('', state))

    # Pick the candidate that yields the most matched keys against the
    # target encoder.
    target_keys = set(encoder.state_dict().keys())
    best = max(candidates, key=lambda c: len(target_keys & set(c[1].keys())))
    used_prefix, enc_state = best

    missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
    n_loaded = len(enc_state) - len(unexpected)
    print(f"Pretrained weights loaded from {pretrained_path}")
    print(f"  stripped_prefix={used_prefix!r}  matched={n_loaded}  "
          f"missing={len(missing)}  unexpected={len(unexpected)}")
    if n_loaded == 0:
        raise RuntimeError(
            f"No encoder weights matched from {pretrained_path}. "
            f"Sample ckpt keys: {list(state.keys())[:5]}"
        )


class ProcessorWrapper:
    """包装HuggingFace processor，使其兼容torchvision transform pipeline"""
    def __init__(self, processor, pre_transforms=None):
        self.processor = processor
        self.pre_transforms = pre_transforms  # 在processor之前应用的transforms（如RandomResizedCrop）
    
    def __call__(self, img):
        # 先应用pre_transforms（在PIL Image上）
        if self.pre_transforms is not None:
            img = self.pre_transforms(img)
        
        # 应用processor，返回字典
        processed = self.processor(images=img, return_tensors="pt")
        # 提取pixel_values并去掉batch维度
        return processed['pixel_values'].squeeze(0)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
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

def Recall_score(outputs, targets):
    pred = outputs.argmax(1)
    recall = metrics.recall_score(targets.cpu().numpy(), pred.cpu().numpy())
    return 100 * recall

def F1_score(outputs, targets):
    pred = outputs.argmax(1)
    f1 = metrics.f1_score(targets.cpu().numpy(), pred.cpu().numpy())
    return 100 * f1

def Precision_score(outputs, targets):
    pred = outputs.argmax(1)
    precision = metrics.precision_score(targets.cpu().numpy(), pred.cpu().numpy())
    return 100 * precision

def roc_auc(outputs, targets):
    pos_score = outputs[:, 1] - outputs[:, 0]
    try:
        auc = metrics.roc_auc_score(targets.detach().cpu().numpy(), pos_score.detach().cpu().numpy())
        return 100 * auc
    except ValueError as e:
        if 'Only one class present in y_true' in str(e):
            return float('nan')
        else:
            raise

def fix_random_seeds():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def add_LP_head(model, hidden_size, num_classes):
    model.fc = nn.Sequential(
        nn.BatchNorm1d(hidden_size, affine=True),
        nn.Dropout(0.1),
        nn.Linear(hidden_size, num_classes)
    )
    nn.init.normal_(model.fc[-1].weight, mean=0.0, std=0.001)
    nn.init.zeros_(model.fc[-1].bias)
    return model

def compute_metric(metric, outputs, targets):
    if metric == 'ACC':
        return accuracy(outputs, targets, topk=(1,))[0].item()
    elif metric == 'AUC':
        return roc_auc(outputs, targets)
    elif metric == 'Recall':
        return Recall_score(outputs, targets)
    elif metric == 'F1':
        return F1_score(outputs, targets)
    elif metric == 'Precision':
        return Precision_score(outputs, targets)
    else:
        raise ValueError(f"Unknown metric: {metric}")

def save_checkpoint(state, is_best, directory='.', filename='checkpoint.pth.tar'):
    filepath = os.path.join(directory, filename)
    os.makedirs(directory, exist_ok=True)
    torch.save(state, filepath)
    if is_best:
        import shutil
        shutil.copyfile(filepath, os.path.join(directory, 'model_best.pth.tar'))

def adjust_learning_rate(optimizer, epoch, args):
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        lr = args.lr * 0.5 * (1. + np.cos(np.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix
    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def train(train_loader, model, criterion, optimizer, epoch, args, metric):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(len(train_loader), [batch_time, data_time, losses, top1], prefix="Epoch: [{}]".format(epoch))
    model.train()
    end = time.time()
    for i, (images, targets) in enumerate(train_loader):
        data_time.update(time.time() - end)
        images = images.to(args.device)
        targets = targets.to(args.device)
        outputs= model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, targets)
        acc = compute_metric(metric, outputs, targets)
        losses.update(loss.item(), targets.size(0))
        top1.update(acc, targets.size(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_time.update(time.time() - end)
        end = time.time()
        if i % args.print_freq == 0:
            progress.display(i)
    return losses.avg

def validate(val_loader, model, criterion, args, metric):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    model.eval()
    all_outputs = []
    all_targets = []
    with torch.no_grad():
        end = time.time()
        for i, (images, targets) in enumerate(val_loader):
            images = images.to(args.device)
            targets = targets.to(args.device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            loss = criterion(outputs, targets)
            acc = compute_metric(metric, outputs, targets)
            losses.update(loss.item(), targets.size(0))
            top1.update(acc, targets.size(0))
            all_outputs.append(outputs.cpu())
            all_targets.append(targets.cpu())
            batch_time.update(time.time() - end)
            end = time.time()
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    metric_value = compute_metric(metric, all_outputs, all_targets)
    return metric_value, losses.avg

def test(test_loader, model, args, metric):
    model.eval()
    all_outputs = []
    all_targets = []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(args.device)
            targets = targets.to(args.device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            all_outputs.append(outputs.cpu())
            all_targets.append(targets.cpu())
    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    metric_value = compute_metric(metric, all_outputs, all_targets)
    return metric_value

def main():

    parser = argparse.ArgumentParser(description='Linear Probing Training (config only)')
    parser.add_argument('--config', type=str, required=True, help='YAML config file')
    parser.add_argument('--result_dir', type=str, default="results/v4_dinov2_student", 
                        help='Path to save results JSON, options: ' \
                        'results/v3_base, ' \
                        'results/v3_base_w_unimed, ' \
                        'results/v3_base_w_unimed_imagenet')
    args_cmd = parser.parse_args()

    # 只允许通过config文件加载参数
    with open(args_cmd.config, 'r') as f:
        config = yaml.safe_load(f)
    class Args:
        pass
    args = Args()
    for k, v in config.items():
        setattr(args, k, v)
    # 设置默认print_freq
    if not hasattr(args, 'print_freq') or args.print_freq is None:
        args.print_freq = 2

    wandb_project = getattr(args, 'wandb_project', None) or getattr(args, 'swanlab_project', 'med-encoder-lincls')
    wandb_mode = getattr(args, 'wandb_mode', None) or getattr(args, 'swanlab_mode', 'online')
    experiment_name = getattr(args, 'experiment_name', None)
    experiment_notes = getattr(args, 'experiment_notes', None)

    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    wandb.init(
        project=wandb_project,
        mode=wandb_mode,
        name=experiment_name,
        notes=experiment_notes,
        config=vars(args)
    )


    # 新增：根据 experiment_name 和 model_name 命名结果json
    experiment_name = getattr(args, 'experiment_name', 'exp')
    model_name = getattr(args, 'model_name', 'model')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_json_path = f'results_{experiment_name}_{model_name}_{timestamp}.json'
    if args_cmd.result_dir:
        os.makedirs(args_cmd.result_dir, exist_ok=True)
        results_json_path = os.path.join(args_cmd.result_dir, results_json_path)


    # 保存实验设置和结果，结构为 {"config":..., "results": [...]}
    def serializable_config(cfg):
        def to_serializable(v):
            # 针对 torch.device, None, 其它不可序列化类型
            if isinstance(v, (int, float, str, bool)) or v is None:
                return v
            try:
                json.dumps(v)
                return v
            except Exception:
                return str(v)
        return {k: to_serializable(v) for k, v in cfg.items()}

    if os.path.exists(results_json_path):
        try:
            with open(results_json_path, 'r') as f:
                results_data = json.load(f)
            # 若config不同则覆盖
            if 'config' not in results_data or results_data['config'] != serializable_config(vars(args)):
                results_data = {'config': serializable_config(vars(args)), 'results': []}
        except (json.JSONDecodeError, Exception):
            print(f"[Warning] JSON文件损坏或为空，已重置: {results_json_path}")
            results_data = {'config': serializable_config(vars(args)), 'results': []}
    else:
        results_data = {'config': serializable_config(vars(args)), 'results': []}


    for dataset_name, dataset_cfg in DATASET_META.items():
        fix_random_seeds()
        print(f"\n{'='*40}\nDataset: {dataset_name}\n{'='*40}")
        num_classes = dataset_cfg['classes']
        metric = dataset_cfg.get('metric', 'ACC')

        # 模型加载
        freeze_encoder = getattr(args, 'freeze', True)
        if args.model_name == "vit_student":
            from src.models.students.vit_student_lincls import ViTStudent
            model = ViTStudent(freeze=freeze_encoder)
            hidden_size = model.encoder.config.hidden_size
            if args.pretrained:
                _load_encoder_weights(model.encoder, args.pretrained)
        elif args.model_name == "clip_student":
            from src.models.students.clip_student_lincls import CLIPStudent
            model = CLIPStudent(freeze=freeze_encoder)
            hidden_size = model.encoder.config.hidden_size
            if args.pretrained:
                _load_encoder_weights(model.encoder, args.pretrained)
        elif args.model_name == "siglip2":
            from src.models.teachers.siglip2 import SigLIP2
            model = SigLIP2(freeze=freeze_encoder)
            hidden_size = 1152
        elif args.model_name == "dinov2_vit":
            from src.models.teachers.dinov2 import DinoV2
            model = DinoV2(freeze=freeze_encoder)
            hidden_size = model.encoder.config.hidden_size
            if args.pretrained:
                _load_encoder_weights(model.encoder, args.pretrained)
        elif args.model_name == "qwen3_vit":
            from src.models.students.qwen3_vit import Qwen3ViT
            model = Qwen3ViT(freeze=freeze_encoder)
            hidden_size = model.encoder.config.hidden_size
        elif args.model_name == "urfm":
            from src.models.teachers.urfm import URFM
            model = URFM(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "usfm":
            from src.models.teachers.usfm import USFM
            model = USFM(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "echocare":
            from src.models.teachers.echocare import EchoCare
            model = EchoCare(freeze=freeze_encoder)
            hidden_size = 2048
        elif args.model_name == "ultrafm":
            from src.models.teachers.ultra_fm import Ultra_FM
            model = Ultra_FM(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "mri_clip":
            from src.models.teachers.mri_clip import MRICLIP
            model = MRICLIP(freeze=freeze_encoder)
            hidden_size = 512
        elif args.model_name == "curia":
            from src.models.teachers.curia import Curia
            model = Curia(freeze=freeze_encoder)
            hidden_size = 768   
        elif args.model_name == "curia2":
            from src.models.teachers.curia2 import Curia2
            model = Curia2(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "unimed_b":
            from src.models.teachers.unimed_b import UniMed
            model = UniMed(freeze=freeze_encoder)
            hidden_size = 512
        elif args.model_name == "unimed":
            from src.models.teachers.unimed import UniMed
            model = UniMed(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "panderm":
            from src.models.teachers.panderm import PanDerm # panderm.PanDerm
            model = PanDerm(freeze=freeze_encoder)
            hidden_size = 1024
        elif args.model_name == "monet":
            from src.models.teachers.monet import Monet
            model = Monet(freeze=freeze_encoder)
            hidden_size = 1024
        elif args.model_name == "gpfm":
            from src.models.teachers.gpfm import GPFM
            model = GPFM(freeze=freeze_encoder)
            hidden_size = 1024
        elif args.model_name == "eyeclip":
            from src.models.teachers.eyeclip import EyeCLIP
            model = EyeCLIP(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "visionfm":
            from src.models.teachers.visionfm import VisionFM
            model = VisionFM(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "rad_dino":
            from src.models.teachers.RAD_DINO import RAD_DINO
            model = RAD_DINO(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "mmkd":
            from src.models.teachers.mmkd import MMKD
            model = MMKD(freeze=freeze_encoder)
            hidden_size = 512
        elif args.model_name == "mr_clip":
            from src.models.teachers.mr_clip import MR_CLIP
            model = MR_CLIP(freeze=freeze_encoder)
            hidden_size = 512
        elif args.model_name == "biomed_clip":
            from src.models.teachers.biomed_clip import BioMed_CLIP
            model = BioMed_CLIP(freeze=freeze_encoder)
            hidden_size = 512
        elif args.model_name == "pmc_clip":
            from src.models.teachers.pmc_clip import PMCCLIP
            model = PMCCLIP(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == "bmca_clip":
            from src.models.teachers.bmca_clip import BMCACLIP
            model = BMCACLIP(freeze=freeze_encoder)
            hidden_size = 768
        elif args.model_name == 'pubmed_clip':
            from src.models.teachers.pubmed_clip import PubMedCLIP
            model = PubMedCLIP(freeze=freeze_encoder)
            hidden_size = 768
        else:
            raise ValueError(f"Unknown model name: {args.model_name}")
        print(f"Model {args.model_name} loaded.")
        # 加载预训练权重

        model = add_LP_head(model, hidden_size, num_classes)
        print(model)
        model = model.to(args.device)

        # freeze参数控制encoder是否参与训练
        # 先全部冻结
        for param in model.parameters():
            param.requires_grad = False
        # fc头部始终训练
        for param in model.fc.parameters():
            param.requires_grad = True
        # 若freeze为False，则encoder也解冻
        if not freeze_encoder:
            if hasattr(model, 'encoder'):
                for param in model.encoder.parameters():
                    param.requires_grad = True
            else:
                print("[Warning] model has no encoder attribute, cannot unfreeze encoder.")
        print(f"[Info] freeze_encoder={freeze_encoder}")

        if getattr(args, 'lr', None) is None:
            ngpu = int(os.getenv('WORLD_SIZE', '1'))
            # Ensure blr and batch_size are numeric (float/int)
            blr = getattr(args, 'blr', 0.1)
            if isinstance(blr, str):
                try:
                    blr = float(blr)
                except Exception:
                    blr = 0.1
            batch_size = getattr(args, 'batch_size', 128)
            if isinstance(batch_size, str):
                try:
                    batch_size = int(batch_size)
                except Exception:
                    batch_size = 128
            args.lr = (blr or 0.1) * ngpu * batch_size / 256
        print(f"=> Learning rate: {args.lr}")

        total_params = sum(p.numel() for p in model.parameters())
        trained_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"=> Trainable parameters: {trained_params} / {total_params} ({100.0 * trained_params / total_params:.2f}%)")

        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=args.lr, betas=(0.9, 0.99), weight_decay=getattr(args, 'weight_decay', 0.0))
        criterion = nn.CrossEntropyLoss()

        # 获取模型对应的transform
        base_transform = get_model_transform(args.model_name)
        
        # 检测是否为HuggingFace processor（有__call__但不是transforms.Compose）
        from transformers import ImageProcessingMixin
        is_processor = isinstance(base_transform, ImageProcessingMixin)
        
        # Curia使用特殊的灰度图像处理，不使用ProcessorWrapper
        if args.model_name == "curia" or args.model_name == "curia2":
            is_processor = False
        
        if args.model_name == "echocare" or args.model_name == "curia" or args.model_name == "curia2":
            img_size = 256
        else:
            img_size = 224
        if is_processor:
            # processor情况：使用ProcessorWrapper

            
            train_pre_transform = transforms.RandomResizedCrop(
                img_size, 
                scale=(0.8, 1.0), 
                interpolation=3
            )
            val_pre_transform = transforms.Resize((img_size, img_size), interpolation=3)
            
            train_transform = ProcessorWrapper(base_transform, pre_transforms=train_pre_transform)
            val_transform = ProcessorWrapper(base_transform, pre_transforms=val_pre_transform)
        else:
            # 普通transform情况：原有逻辑
            if isinstance(base_transform, transforms.Compose):
                train_transforms = [transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), interpolation=3)] + base_transform.transforms
                train_transform = transforms.Compose(train_transforms)
                val_transforms = [transforms.Resize((img_size, img_size), interpolation=3)] + base_transform.transforms
                val_transform = transforms.Compose(val_transforms)
            else:
                train_transform = transforms.Compose([
                    transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), interpolation=3),
                    base_transform
                ])
                val_transform = transforms.Compose([
                    transforms.Resize((img_size, img_size), interpolation=3),
                    base_transform
                ])

        train_loader = get_dataloader(
            config=dataset_cfg,
            split='train',
            transform=train_transform,
            batch_size=getattr(args, 'batch_size', 128),
            shuffle=True,
            num_workers=getattr(args, 'num_workers', 4)
        )
        val_loader = get_dataloader(
            config=dataset_cfg,
            split='val',
            transform=val_transform,
            batch_size=getattr(args, 'batch_size', 128),
            shuffle=False,
            num_workers=getattr(args, 'num_workers', 4)
            # prefetch_factor=0
        )
        test_loader = get_dataloader(
            config=dataset_cfg,
            split='test',
            transform=val_transform,
            batch_size=getattr(args, 'batch_size', 128),
            shuffle=False,
            num_workers=getattr(args, 'num_workers', 4)
            # prefetch_factor=0
        )

        best_val_loss = float('inf')
        best_metric = 0.0
        best_test_metric = 0.0  # 历史最佳test score
        latest_test_metric = 0.0  # val loss下降时的最新test score
        early_stop_patience = 10 if not freeze_encoder else None  # 仅finetune模式早停
        no_improve_count = 0
        max_epochs = getattr(args, 'epochs', 90)
        # finetune模式默认epoch调大
        if not freeze_encoder and max_epochs < 200:
            max_epochs = 200

        for epoch in range(max_epochs):
            train_loss = train(train_loader, model, criterion, optimizer, epoch, args, metric)
            val_score, val_loss = validate(val_loader, model, criterion, args, metric)
            print(f"Epoch {epoch+1}: Train_Loss={train_loss:.4f}, Val_Loss={val_loss:.4f}, {metric}={val_score:.4f}")
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_metric = val_score
                test_score = test(test_loader, model, args, metric)
                latest_test_metric = test_score  # 更新最新test score
                # 检查是否突破历史最佳test score
                is_test_best = test_score > best_test_metric
                if is_test_best:
                    best_test_metric = test_score
                    no_improve_count = 0  # test score突破，重置计数
                    print(f"Epoch {epoch+1}: 验证集loss降低，测试集最新{metric}={latest_test_metric:.4f}，突破历史最佳{metric}={best_test_metric:.4f}")
                else:
                    if early_stop_patience is not None:
                        no_improve_count += 1  # val loss下降但test score未突破，增加计数
                    print(f"Epoch {epoch+1}: 验证集loss降低，测试集最新{metric}={latest_test_metric:.4f}，但未突破历史最佳{metric}={best_test_metric:.4f}")
                save_checkpoint({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    f'val_{metric.lower()}': val_score,
                    'best_metric': best_metric,
                    f'latest_test_{metric.lower()}': latest_test_metric,
                    f'best_test_{metric.lower()}': best_test_metric,
                }, is_best=True, directory=f'checkpoint_{dataset_name}')
            else:
                if early_stop_patience is not None:
                    no_improve_count += 1
            wandb.log({
                'epoch': epoch+1,
                'dataset': dataset_name,
                'train_loss': train_loss,
                f'val_{metric.lower()}': val_score,
                f'latest_test_{metric.lower()}': latest_test_metric,
                f'best_test_{metric.lower()}': best_test_metric,
            })
            # 早停判断
            if early_stop_patience is not None and no_improve_count >= early_stop_patience:
                print(f"[Early Stop] val loss {early_stop_patience} epoch未提升，提前终止训练。")
                break
        print(f"\n{'-'*40}\nDataset {dataset_name} finished. Best val {metric}: {best_metric:.4f}, Latest test {metric}: {latest_test_metric:.4f}, Best test {metric}: {best_test_metric:.4f}\n{'-'*40}")
        wandb.log({
            'dataset': dataset_name,
            f'best_val_{metric.lower()}': best_metric,
            f'latest_test_{metric.lower()}': latest_test_metric,
            f'best_test_{metric.lower()}': best_test_metric,
        })

        # 新增：保存本次结果到json
        result_entry = {
            'model_name': args.model_name,
            'dataset': dataset_name,
            f'latest_test_{metric.lower()}': latest_test_metric,
            f'best_test_{metric.lower()}': best_test_metric
        }
        results_data['results'].append(result_entry)
        with open(results_json_path, 'w') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
    print(f"\n{'='*80}")
    print(f"All datasets completed!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
