
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import sys
import warnings
import glob
from pathlib import Path
from typing import Dict, List, Tuple
import webdataset as wds
from tqdm import tqdm
from sklearn.metrics import silhouette_score, davies_bouldin_score
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from teacher_stats.data_serial import (
    MODALITY_TO_MODEL_0, 
    MODALITY_TO_MODEL_1, 
    MODALITY_TO_MODEL_2,
    MODALITY_TO_MODEL_3,
    MODALITY_TO_MODEL_4,
    MODALITY_TO_MODEL_5,
    MODALITY_TO_MODEL_6,
    MODALITY_TO_MODEL_7,
    train_dir
)
from src.models import build_model_from_config_file, get_model_transform

warnings.filterwarnings("ignore")
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("⚠️ UMAP not installed. Please run: pip install umap-learn")

class EmbeddingExtractor:
    """提取教师模型的embedding"""
    def __init__(self, modality: str, model_name: str, device: str = 'cuda'):
        """
        Args:
            modality: 模态名称（如 'CT', 'MRI'）
            model_name: 教师模型名称（如 'unimed', 'vit_l_16'）
            device: 计算设备
        """
        self.modality = modality
        self.model_name = model_name
        self.device = device
        
        # 加载教师模型
        config_path = project_root / f"configs/teacher/{model_name}.yaml"
        if model_name == 'vit_l_16':
            config_path = project_root / f"configs/teacher/{model_name}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        
        self.teacher_model = build_model_from_config_file(str(config_path), device=device)
        if model_name == 'vit_l_16':
            # 加载预训练权重（如果是vit_l_16）
            ckp_path = project_root / f"weights/v_3_bs24_sota_unimed_l/epoch_006_encoder.pt"
            if not ckp_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckp_path}")
            state = torch.load(ckp_path, map_location='cpu')
            self.teacher_model.encoder.load_state_dict(state, strict=False)
            print(f"✓ Loaded pretrained weights for {model_name} from {ckp_path}")
        self.teacher_model.eval()
        self.transform = get_model_transform(model_name)
        
        # 获取数据路径
        data_pattern = train_dir[modality]
        self.data_urls = glob.glob(data_pattern)
        if not self.data_urls:
            raise FileNotFoundError(f"No tar files found matching pattern: {data_pattern}")

    def extract_embeddings(self, num_samples: int, batch_size: int = 32, seed: int = 42) -> Tuple[np.ndarray, List]:
        """
        提取指定数量的embeddings
        
        Args:
            num_samples: 要提取的样本数量
            batch_size: 批次大小
            seed: 随机种子
            
        Returns:
            embeddings: (num_samples, feature_dim) numpy array
            image_paths: 图像路径列表（如果可用）
        """
        print(f"  Extracting {num_samples} embeddings from {self.modality} (seed={seed})...")
        
        # 设置随机种子
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # 创建数据集
        num_shards = len(self.data_urls)
        num_workers = min(4, max(0, num_shards - 1))
        
        # 打乱数据URL顺序（使用种子）
        shuffled_urls = self.data_urls.copy()
        random.Random(seed).shuffle(shuffled_urls)
        
        dataset = (
            wds.WebDataset(shuffled_urls, shardshuffle=True, empty_check=False)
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
            drop_last=False
        )
        
        embeddings = []
        collected = 0
        
        with torch.no_grad():
            try:
                from transformers.image_processing_base import BatchFeature
            except ImportError:
                BatchFeature = dict
            
            for batch in tqdm(loader, desc=f"  {self.modality}", leave=False):
                if collected >= num_samples:
                    break
                
                # 处理batch
                valid_imgs = [img for img in batch if img is not None and isinstance(img, (torch.Tensor, dict, BatchFeature))]
                if not valid_imgs:
                    continue
                
                processed_imgs = []
                for img in valid_imgs:
                    if isinstance(img, torch.Tensor):
                        processed_imgs.append(img)
                    elif isinstance(img, (dict, BatchFeature)):
                        pv = img.get('pixel_values', None)
                        if isinstance(pv, list):
                            # import numpy as np
                            if len(pv) > 0:
                                if isinstance(pv[0], np.ndarray):
                                    pv = torch.from_numpy(pv[0])
                                elif isinstance(pv[0], torch.Tensor):
                                    pv = pv[0]
                        if isinstance(pv, torch.Tensor):
                            if pv.dim() == 4 and pv.shape[0] == 1:
                                pv = pv.squeeze(0)
                            processed_imgs.append(pv)
                
                if not processed_imgs:
                    continue
                
                # 截断到目标数量
                remaining = num_samples - collected
                processed_imgs = processed_imgs[:remaining]
                
                # 前向推理
                # inputs_tensor = torch.stack(processed_imgs).to(self.device)
                # inputs = {'pixel_values': inputs_tensor}
                # outputs = self.teacher_model(inputs)
                # 前向推理
                inputs_tensor = torch.stack(processed_imgs).to(self.device)
                
                # 尝试不同的输入格式以兼容各种模型
                try:
                    # 优先尝试字典格式（适用于大多数模型）
                    inputs = {'pixel_values': inputs_tensor}
                    outputs = self.teacher_model(inputs)
                except (TypeError, AttributeError):
                    # 如果失败，尝试直接传入 tensor（适用于 BiomedCLIP 等）
                    outputs = self.teacher_model(inputs_tensor)
                
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                if outputs.dim() > 2:
                    outputs = outputs.flatten(start_dim=1)
                
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                if outputs.dim() > 2:
                    outputs = outputs.flatten(start_dim=1)
                
                # L2归一化
                outputs = F.normalize(outputs, p=2, dim=-1)
                
                embeddings.append(outputs.cpu().numpy())
                collected += len(processed_imgs)
        
        if len(embeddings) == 0:
            raise ValueError(f"Failed to extract any embeddings from {self.modality}")
        
        embeddings = np.concatenate(embeddings, axis=0)[:num_samples]
        print(f"  ✓ Extracted {len(embeddings)} embeddings, shape: {embeddings.shape}")
        
        return embeddings, []

    def _process_image(self, img):
        """处理单张图片"""
        try:
            if img is None:
                return None
            result = self.transform(img)
            if result is None:
                return None
            return result
        except Exception as e:
            return None

def extract_all_embeddings(
    modalities: List[str],
    num_samples: int,
    device: str = 'cuda',
    model_mapping: Dict[str, str] = None,  # 添加这个参数
    seed: int = 42  # 添加seed参数
) -> Dict[str, np.ndarray]:
    """
    提取所有模态的embeddings
    Args:
        modalities: 模态列表
        num_samples: 每个模态的样本数
        device: 计算设备
        model_mapping: 模态到模型的映射字典
        seed: 随机种子
    Returns:    {modality: embeddings} 字典
    """
    if model_mapping is None:
        model_mapping = MODALITY_TO_MODEL  # 默认使用 MODALITY_TO_MODEL

    all_embeddings = {}

    for modality in modalities:
        model_name = model_mapping.get(modality)  # 使用传入的映射
        if model_name is None:
            print(f"⚠️ Skipping {modality}: no model mapping")
            continue
        
        try:
            extractor = EmbeddingExtractor(modality, model_name, device)
            embeddings, _ = extractor.extract_embeddings(num_samples, seed=seed)
            all_embeddings[modality] = embeddings
        except Exception as e:
            print(f"❌ Failed to extract embeddings from {modality}: {e}")
            import traceback
            traceback.print_exc()

    return all_embeddings

# def plot_umap_comparison(embeddings_100: Dict[str, np.ndarray],embeddings_1000: Dict[str, np.ndarray],output_path: str = "teacher_stats/results/umap_comparison.png"):
#     """
#     绘制UMAP对比图（100 vs 1000样本）
#     Args:
#     embeddings_100: 100样本的embeddings字典
#     embeddings_1000: 1000样本的embeddings字典
#     output_path: 输出图片路径
#     """
#     if not UMAP_AVAILABLE:
#         print("❌ UMAP not available, skipping visualization")
#         return

#     # 准备数据
#     modalities = sorted(embeddings_100.keys())

#     # 创建子图
#     fig, axes = plt.subplots(1, 2, figsize=(16, 7))
#     fig.suptitle('UMAP Visualization: Teacher Model Embeddings Comparison', 
#                 fontsize=16, fontweight='bold')

#     # 颜色映射
#     colors = plt.cm.tab10(np.linspace(0, 1, len(modalities)))
#     color_map = {mod: colors[i] for i, mod in enumerate(modalities)}

#     for idx, (embeddings_dict, n_samples, ax) in enumerate([
#         (embeddings_100, 100, axes[0]),
#         (embeddings_1000, 1000, axes[1])
#     ]):
#         # 合并所有模态的embeddings
#         all_embs = []
#         all_labels = []
        
#         for modality in modalities:
#             if modality in embeddings_dict:
#                 embs = embeddings_dict[modality]
#                 all_embs.append(embs)
#                 all_labels.extend([modality] * len(embs))
        
#         if not all_embs:
#             print(f"⚠️ No embeddings for {n_samples} samples")
#             continue
        
#         all_embs = np.vstack(all_embs)
        
#         # UMAP降维
#         print(f"\nComputing UMAP for {n_samples} samples ({all_embs.shape})...")
#         reducer = umap.UMAP(
#             n_neighbors=min(15, len(all_embs) - 1),
#             min_dist=0.1,
#             n_components=2,
#             metric='cosine',
#             random_state=42
#         )
#         embedding_2d = reducer.fit_transform(all_embs)
        
#         # 计算聚类指标（添加这部分）
#         # metrics = compute_clustering_metrics(embeddings_dict)
#         # silhouette = metrics['silhouette_score']
#         # davies_bouldin = metrics['davies_bouldin_index']
#         # 计算原始空间和UMAP空间的指标
#         metrics_orig = compute_clustering_metrics(embeddings_dict, space='original')
#         metrics_umap = compute_clustering_metrics(embeddings_dict, embedding_2d, space='umap')
        
#         # 绘制散点图
#         for modality in modalities:
#             if modality not in embeddings_dict:
#                 continue
#             mask = np.array(all_labels) == modality
#             ax.scatter(
#                 embedding_2d[mask, 0],
#                 embedding_2d[mask, 1],
#                 c=[color_map[modality]],
#                 label=f'{modality} ({MODALITY_TO_MODEL[modality]})',
#                 alpha=0.6,
#                 s=30,
#                 edgecolors='white',
#                 linewidth=0.5
#             )
        
#         # ax.set_title(
#         #     f'{n_samples} Samples per Modality\n'
#         #     f'Silhouette: {silhouette:.3f} | Davies-Bouldin: {davies_bouldin:.3f}',
#         #     fontsize=14, fontweight='bold'
#         # )
#                 # 在标题中显示UMAP空间的指标（更符合视觉）
#         ax.set_title(
#             f'{n_samples} Samples per Modality\n'
#             f'Silhouette: {metrics_umap["silhouette_score"]:.3f} | '
#             f'Davies-Bouldin: {metrics_umap["davies_bouldin_index"]:.3f} | '
#             f'Sep. Ratio: {metrics_umap["separation_ratio"]:.2f}',
#             fontsize=13, fontweight='bold'
#         )
#         ax.set_xlabel('UMAP Dimension 1', fontsize=11)
#         ax.set_ylabel('UMAP Dimension 2', fontsize=11)
#         ax.legend(loc='best', fontsize=9, framealpha=0.9)
#         ax.grid(True, alpha=0.3, linestyle='--')
#         ax.set_aspect('equal', adjustable='box')

#     plt.tight_layout()

#     # 保存图片
#     output_path = Path(output_path)
#     output_path.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     print(f"\n✓ UMAP comparison saved to: {output_path}")
#     plt.close()


def plot_umap_comparison(
    embeddings_model1: Dict[str, np.ndarray],
    embeddings_model2: Dict[str, np.ndarray],
    model1_name: str = "Unimed-CLIP",
    model2_name: str = "Med-RADIO(Ours)",
    output_path: str = "teacher_stats/results/umap_comparison.png"
):
    """
    绘制UMAP对比图（Model 1 vs Model 2）
    Args:
        embeddings_model1: 第一种模型的embeddings字典
        embeddings_model2: 第二种模型的embeddings字典
        model1_name: 第一种模型的名称
        model2_name: 第二种模型的名称
        output_path: 输出图片路径
    """
    if not UMAP_AVAILABLE:
        print("❌ UMAP not available, skipping visualization")
        return

    # 准备数据
    modalities = sorted(embeddings_model1.keys())

    # 创建子图 - 使用 constrained_layout 确保尺寸一致
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), constrained_layout=True)
    # fig.suptitle(f'UMAP Visualization: {model1_name} vs {model2_name}', 
    #             fontsize=18, fontweight='bold', y=0.98)

    # 颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, len(modalities)))
    color_map = {mod: colors[i] for i, mod in enumerate(modalities)}

    for idx, (embeddings_dict, model_name, ax) in enumerate([
        (embeddings_model1, model1_name, axes[0]),
        (embeddings_model2, model2_name, axes[1])
    ]):
        # 合并所有模态的embeddings
        all_embs = []
        all_labels = []
        
        for modality in modalities:
            if modality in embeddings_dict:
                embs = embeddings_dict[modality]
                all_embs.append(embs)
                all_labels.extend([modality] * len(embs))
        
        if not all_embs:
            print(f"⚠️ No embeddings for {model_name}")
            continue
        
        all_embs = np.vstack(all_embs)
        
        # UMAP降维
        print(f"\nComputing UMAP for {model_name} ({all_embs.shape})...")
        reducer = umap.UMAP(
            n_neighbors=min(15, len(all_embs) - 1),
            min_dist=0.1,
            n_components=2,
            metric='cosine',
            random_state=42
        )
        embedding_2d = reducer.fit_transform(all_embs)
        
        # 计算原始空间和UMAP空间的指标
        metrics_orig = compute_clustering_metrics(embeddings_dict, space='original')
        metrics_umap = compute_clustering_metrics(embeddings_dict, embedding_2d, space='umap')
        
        # 绘制散点图
        for modality in modalities:
            if modality not in embeddings_dict:
                continue
            mask = np.array(all_labels) == modality
            ax.scatter(
                embedding_2d[mask, 0],
                embedding_2d[mask, 1],
                c=[color_map[modality]],
                label=f'{modality}',  # 只显示模态名称，不显示模型名
                alpha=0.7,
                s=40,
                edgecolors='white',
                linewidth=0.5
            )
        
        # 在标题中显示UMAP空间的指标
        ax.set_title(
            f'{model_name}\n'
            f'Silhouette: {metrics_umap["silhouette_score"]:.3f} | '
            f'Davies-Bouldin: {metrics_umap["davies_bouldin_index"]:.3f} | '
            f'Sep. Ratio: {metrics_umap["separation_ratio"]:.2f}',
            fontsize=16, fontweight='bold', pad=15
        )
        ax.set_xlabel('UMAP Dimension 1', fontsize=14)
        ax.set_ylabel('UMAP Dimension 2', fontsize=14)
        ax.legend(loc='best', fontsize=12, framealpha=0.95, edgecolor='gray', fancybox=True)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 确保两个子图有相同的坐标范围
        if idx == 0:
            xlim_0, ylim_0 = ax.get_xlim(), ax.get_ylim()
        else:
            xlim_1, ylim_1 = ax.get_xlim(), ax.get_ylim()
            # 使用两个子图的最大范围
            x_min = min(xlim_0[0], xlim_1[0])
            x_max = max(xlim_0[1], xlim_1[1])
            y_min = min(ylim_0[0], ylim_1[0])
            y_max = max(ylim_0[1], ylim_1[1])
            axes[0].set_xlim(x_min, x_max)
            axes[0].set_ylim(y_min, y_max)
            axes[1].set_xlim(x_min, x_max)
            axes[1].set_ylim(y_min, y_max)
        
        ax.set_aspect('equal', adjustable='box')

    # 保存图片
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ UMAP comparison saved to: {output_path}")
    plt.close()

def plot_umap_multi_comparison(
    all_embeddings: Dict[str, Dict[str, np.ndarray]],
    model_names: List[str],
    output_path: str = "teacher_stats/results/umap_multi_comparison.png"
):
    """
    绘制多个模型的UMAP对比图（1x3布局）
    Args:
        all_embeddings: {model_id: {modality: embeddings}} 嵌套字典
        model_names: 模型名称列表
        output_path: 输出图片路径
    """
    if not UMAP_AVAILABLE:
        print("❌ UMAP not available, skipping visualization")
        return

    n_models = len(all_embeddings)
    modalities = sorted(list(all_embeddings.values())[0].keys())

    # 创建1x3子图
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), constrained_layout=True)
    
    # 颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, len(modalities)))
    color_map = {mod: colors[i] for i, mod in enumerate(modalities)}

    # 收集所有坐标范围用于统一尺度
    all_xlims, all_ylims = [], []

    for idx, (model_id, embeddings_dict) in enumerate(all_embeddings.items()):
        ax = axes[idx]
        model_name = model_names[idx]
        
        # 合并所有模态的embeddings
        all_embs = []
        all_labels = []
        
        for modality in modalities:
            if modality in embeddings_dict:
                embs = embeddings_dict[modality]
                all_embs.append(embs)
                all_labels.extend([modality] * len(embs))
        
        if not all_embs:
            print(f"⚠️ No embeddings for {model_name}")
            continue
        
        all_embs = np.vstack(all_embs)
        
        # UMAP降维
        print(f"\nComputing UMAP for {model_name} ({all_embs.shape})...")
        reducer = umap.UMAP(
            n_neighbors=min(15, len(all_embs) - 1),
            min_dist=0.1,
            n_components=2,
            metric='cosine',
            random_state=42
        )
        embedding_2d = reducer.fit_transform(all_embs)
        
        # 计算指标
        metrics_umap = compute_clustering_metrics(embeddings_dict, embedding_2d, space='umap')
        
        # 绘制散点图
        for modality in modalities:
            if modality not in embeddings_dict:
                continue
            mask = np.array(all_labels) == modality
            ax.scatter(
                embedding_2d[mask, 0],
                embedding_2d[mask, 1],
                c=[color_map[modality]],
                label=f'{modality}',
                alpha=0.7,
                s=40,
                edgecolors='white',
                linewidth=0.5
            )
        
        # 标题
        ax.set_title(
            f'{model_name}\n'
            f'Silhouette: {metrics_umap["silhouette_score"]:.3f} | '
            f'Davies-Bouldin: {metrics_umap["davies_bouldin_index"]:.3f} | '
            f'Sep. Ratio: {metrics_umap["separation_ratio"]:.2f}',
            fontsize=16, fontweight='bold', pad=15
        )
        
        ax.set_xlabel('UMAP Dimension 1', fontsize=14)
        ax.set_ylabel('UMAP Dimension 2', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 收集坐标范围
        all_xlims.append(ax.get_xlim())
        all_ylims.append(ax.get_ylim())
        
        # 在每个子图显示图例
        ax.legend(loc='best', fontsize=12, framealpha=0.95, edgecolor='gray', fancybox=True)

    # 统一所有子图的坐标范围
    x_min = min(xlim[0] for xlim in all_xlims)
    x_max = max(xlim[1] for xlim in all_xlims)
    y_min = min(ylim[0] for ylim in all_ylims)
    y_max = max(ylim[1] for ylim in all_ylims)
    
    for ax in axes[:n_models]:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='box')

    # 保存图片
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=500, bbox_inches='tight')
    print(f"\n✓ UMAP comparison saved to: {output_path}")
    plt.close()

def compute_clustering_metrics(embeddings_dict: Dict[str, np.ndarray], 
                               embeddings_2d: np.ndarray = None,
                               space: str = 'original') -> Dict[str, float]:
    """
    计算聚类质量指标
    
    Args:
        embeddings_dict: {modality: embeddings} 字典
        embeddings_2d: UMAP降维后的2D embeddings (可选)
        space: 'original' 或 'umap'
        
    Returns:
        包含指标的字典
    """
    # 合并所有embeddings和标签
    all_embs = []
    all_labels = []
    
    for modality, embs in embeddings_dict.items():
        all_embs.append(embs)
        all_labels.extend([modality] * len(embs))
    
    if embeddings_2d is not None and space == 'umap':
        all_embs = embeddings_2d  # 使用UMAP降维结果
    else:
        all_embs = np.vstack(all_embs)  # 使用原始高维embedding
    
    # 将标签转换为数值
    unique_labels = sorted(set(all_labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    numeric_labels = np.array([label_to_idx[label] for label in all_labels])
    
    # 计算Silhouette Score（使用余弦距离）
    metric = 'euclidean' if space == 'umap' else 'cosine'
    silhouette = silhouette_score(all_embs, numeric_labels, metric=metric)
    
    # Davies-Bouldin Index（只能用欧氏距离，所以UMAP空间更合适）
    davies_bouldin = davies_bouldin_score(all_embs, numeric_labels)
    
    # 额外指标：类内平均距离 vs 类间平均距离
    intra_dist, inter_dist = compute_intra_inter_distance(all_embs, numeric_labels, metric)
    
    return {
        'silhouette_score': silhouette,
        'davies_bouldin_index': davies_bouldin,
        'intra_cluster_dist': intra_dist,
        'inter_cluster_dist': inter_dist,
        'separation_ratio': inter_dist / intra_dist if intra_dist > 0 else 0
    }


def compute_intra_inter_distance(embeddings: np.ndarray, labels: np.ndarray, metric: str = 'cosine'):
    """计算类内和类间平均距离"""
    from sklearn.metrics import pairwise_distances
    
    distances = pairwise_distances(embeddings, metric=metric)
    unique_labels = np.unique(labels)
    
    # 类内距离
    intra_dists = []
    for label in unique_labels:
        mask = labels == label
        cluster_dists = distances[mask][:, mask]
        # 排除对角线（自己到自己的距离）
        n = cluster_dists.shape[0]
        if n > 1:
            intra_dists.append(cluster_dists[np.triu_indices(n, k=1)].mean())
    
    # 类间距离
    inter_dists = []
    for i, label1 in enumerate(unique_labels):
        for label2 in unique_labels[i+1:]:
            mask1 = labels == label1
            mask2 = labels == label2
            inter_dists.append(distances[mask1][:, mask2].mean())
    
    return np.mean(intra_dists), np.mean(inter_dists)

def main(
    modalities: List[str] = None,
    num_samples: int = 100,
    device: str = None,
    output_dir: str = "teacher_stats/results",
    seed: int = 3344
):
    """主函数：提取8个模型的embeddings并绘制UMAP对比图"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    if modalities is None:
        modalities = ['CT', 'MRI', 'US', 'Derm', 'Histo']

    # 定义8个模型的映射和名称
    model_mappings = [
        # (MODALITY_TO_MODEL_0, "BiomedCLIP"),
        # (MODALITY_TO_MODEL_1, "PubMedCLIP"),
        # (MODALITY_TO_MODEL_2, "PMC-CLIP"),
        # (MODALITY_TO_MODEL_3, "BMCA-CLIP"),
        # (MODALITY_TO_MODEL_4, "MMKD"),
        (MODALITY_TO_MODEL_5, "UniMed-B"),
        (MODALITY_TO_MODEL_6, "UniMed-L"),
        (MODALITY_TO_MODEL_7, "Med-RADIO(Ours)"),
    ]

    print("\n" + "="*70)
    print("Multi-Model Embedding Visualization - 3 Models Comparison")
    print("="*70)
    print(f"Modalities: {modalities}")
    print(f"Samples per modality: {num_samples}")
    print(f"Random seed: {seed}")
    print(f"Device: {device}")
    print("="*70)

    # 提取所有模型的embeddings
    all_embeddings = {}
    model_names = []
    
    for idx, (mapping, name) in enumerate(model_mappings):
        print(f"\n{'='*70}")
        print(f"Step {idx+1}/3: Extracting embeddings for {name}")
        print(f"{'='*70}")
        
        embeddings = extract_all_embeddings(
            modalities, num_samples, device, 
            model_mapping=mapping, seed=seed
        )
        all_embeddings[f"model_{idx}"] = embeddings
        model_names.append(name)

    # 绘制UMAP对比图
    print(f"\n{'='*70}")
    print(f"Step 4: Plotting UMAP comparison (1x3 layout)")
    print(f"{'='*70}")
    output_path = Path(output_dir) / "umap_3models_comparison.png"
    plot_umap_multi_comparison(all_embeddings, model_names, str(output_path))

    # 打印统计信息
    print(f"\n{'='*70}")
    print("Summary - Original Space Metrics (Cosine Distance)")
    print(f"{'='*70}")
    
    for idx, (model_id, embeddings_dict) in enumerate(all_embeddings.items()):
        metrics = compute_clustering_metrics(embeddings_dict, space='original')
        print(f"\n{model_names[idx]}:")
        print(f"  Silhouette: {metrics['silhouette_score']:.4f} | "
              f"DB: {metrics['davies_bouldin_index']:.4f} | "
              f"Sep.Ratio: {metrics['separation_ratio']:.2f}")
    
    print(f"\n✓ 3-model visualization completed!")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    """
    python teacher_stats/visualize_embeddings.py

    # 自定义模态和样本数
    python teacher_stats/visualize_embeddings.py \
        --modalities CT MRI US \
        --num_samples 1000 \
        --device cuda \
        --output_dir teacher_stats/results
    """
    import argparse

    parser = argparse.ArgumentParser(description="Compare teacher model embeddings with UMAP")
    parser.add_argument(
        '--modalities',
        nargs='+',
        default=None,
        choices=['CT', 'MRI', 'US', 'Derm', 'Histo'],
        help='Modalities to analyze (default: all 5)'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of samples per modality (default: 1000)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=3344,
        help='Random seed for reproducibility (default: 3344)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (default: auto)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='teacher_stats/results',
        help='Output directory (default: teacher_stats/results)'
    )

    args = parser.parse_args()

    # 执行可视化
    main(
        modalities=args.modalities,
        num_samples=args.num_samples,
        device=args.device,
        output_dir=args.output_dir,
        seed=args.seed  # 添加seed参数
    )