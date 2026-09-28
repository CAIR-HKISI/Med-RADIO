# prepare_new_datasets.py
import os
import pandas as pd
import glob
import numpy as np

# ================= 全局配置 =================
OUTPUT_DIR = "/path/to/OOD_datasets/processed_csvs"
IMG_EXTS = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
RANDOM_STATE = 42

# 🔹 数据集配置 (root 必须指向图片树的根目录)
DATASET_META = {
    "BUSBRA": {
        "root": "/path/to/OOD_datasets/BUSBRA/BUSBRA/Images",  # ✅ root 指向含 bus_*.jpg 的目录
        "processor": "cv5_csv",
        "metadata_csv": "/path/to/OOD_datasets/BUSBRA/BUSBRA/5-fold-cv.csv",
        "fold_index": 1,
        "args": {"label_map": {"malignant": 0, "benign": 1}},
        "splits": (1124, 382, 369)
    },
    "CovidCXR4": {
        "root": "/path/to/OOD_datasets/COVIDxCXR-4",
        "processor": "txt_splits",
        "args": {"label_map": {"positive": 1, "negative": 0, "covid-19": 1, "nofinding": 0}},
        "splits": (0, 0, 0)
    },
    "BACH": {
        "root": "/path/to/OOD_datasets/BACH",  # ✅ root 指向 BACH 根目录
        "subdir": "ICIAR2018_BACH_Challenge/Photos",  # 图片实际在此子目录
        "processor": "metadata_csv",
        "metadata_csv": "/path/to/OOD_datasets/BACH/ICIAR2018_BACH_Challenge/Photos/microscopy_ground_truth.csv",
        "has_header": False, "img_idx": 0, "label_idx": 1,
        "args": {"label_map": {"benign": 0, "insitu": 1, "invasive": 2, "normal": 3}},
        "splits": (200, 100, 100)
    },
    "HAM10000": {
        "root": "/path/to/OOD_datasets/HAM10000",
        "processor": "ham10000",
        "metadata_csv": "/path/to/OOD_datasets/HAM10000/HAM10000_metadata.csv",
        "img_col": "image_id", "label_col": "dx",
        "img_subdirs": ["ham10000_images_part_1", "HAM10000_images_part_1", 
                        "ham10000_images_part_2", "HAM10000_images_part_2"],
        "args": {"label_map": {"akiec":0,"bcc":1,"bkl":2,"df":3,"mel":4,"nv":5,"vasc":6}},
        "splits": (6007, 2008, 2000)
    },
    "BrainTumorCT": {
        "root": "/path/to/OOD_datasets/Brain_Tumor_CT_MRI/Dataset/Brain Tumor CT scan Images",
        "processor": "label_folders",
        "args": {"label_map": {"healthy": 0, "tumor": 1}},
        "splits": (2770, 923, 925)
    },
    "BrainTumorMRI": {
        "root": "/path/to/OOD_datasets/Brain_Tumor_CT_MRI/Dataset/Brain Tumor MRI images",
        "processor": "label_folders",
        "args": {"label_map": {"healthy": 0, "tumor": 1}},
        "splits": (3000, 1000, 1000)
    }
}

# ================= 1. 共享工具函数 =================
def _stratified_split_pure(df, n_train, n_val, n_test, random_state=RANDOM_STATE):
    """纯 Pandas 分层划分（修复除零风险）"""
    if len(df) == 0:
        empty = pd.DataFrame(columns=["image", "label"])
        return empty, empty, empty
    
    np.random.seed(random_state)
    tr, vl, te = [], [], []
    
    for lbl in df['label'].unique():
        idx = df[df['label']==lbl].index.tolist()
        np.random.shuffle(idx)
        n = len(idx)
        n_t = min(n_train * n // len(df), n) if n_train > 0 and len(df) > 0 else 0
        rem = n - n_t
        denom = len(df) - n_train if len(df) > n_train else 1
        n_v = min(n_val * rem // denom, rem) if n_val > 0 and rem > 0 else 0
        n_e = rem - n_v  # ✅ 剩余全部归 test，确保不丢样本
        
        tr.extend(idx[:n_t])
        vl.extend(idx[n_t:n_t+n_v])
        te.extend(idx[n_t+n_v:])
        
    def _prep(sub):
        return sub[["image","label"]].copy() if len(sub)>0 else pd.DataFrame(columns=["image","label"])
    return _prep(df.loc[tr]), _prep(df.loc[vl]), _prep(df.loc[te])

def _save_csvs_unified(df_train, df_val, df_test, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for suffix, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        fp = os.path.join(out_dir, f"{name}_{suffix}.csv")
        out_df = pd.DataFrame(columns=["image","label"]) if (df is None or len(df)==0) else df[["image","label"]].copy()
        out_df.to_csv(fp, index=False, header=True, encoding="utf-8-sig")
        print(f"  ✓ {name}_{suffix}.csv ({len(out_df)} 条)")
    print(f"📁 已保存至: {out_dir}\n")

# ================= 2. 数据集专属处理器 =================
def process_cv5_csv(name, cfg):
    """🔹 修复版：扫描实际文件补全后缀 + 基于 kFold 划分"""
    df_meta = pd.read_csv(cfg["metadata_csv"])
    lbl_map = cfg["args"]["label_map"]
    fold_idx = cfg.get("fold_index", 1)
    root = cfg["root"]  # ✅ 获取图片根目录

    # 🔑 核心修复：扫描 root 下所有图片，建立 basename→相对路径(含后缀) 映射
    stem_to_path = {}
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
        for img_p in glob.glob(os.path.join(root, f"*{ext}"), recursive=False):
            stem = os.path.splitext(os.path.basename(img_p))[0].lower()
            # 存相对于 root 的路径（此处即文件名本身）
            stem_to_path[stem] = os.path.basename(img_p)
    
    print(f"  🔍 {name}: 扫描到 {len(stem_to_path)} 张图片。示例: {list(stem_to_path.items())[:3]}")

    # 清洗元数据
    df_meta["image_raw"] = df_meta["ID"].astype(str).str.strip()
    df_meta["label_str"] = df_meta["Pathology"].astype(str).str.strip().str.lower()
    df_meta["label"] = df_meta["label_str"].map(lbl_map)
    df_meta = df_meta.dropna(subset=["label", "image_raw"]).astype({"label": int})

    # 🔑 用映射补全后缀
    def resolve_filename(raw_id):
        stem = os.path.splitext(raw_id)[0].lower()
        return stem_to_path.get(stem)
    
    df_meta["image"] = df_meta["image_raw"].apply(resolve_filename)
    
    matched = df_meta["image"].notna().sum()
    print(f"  📊 {name}: 元数据 {len(df_meta)} 条 | ✅ 成功关联 {matched} 条 | ❌ 未匹配 {len(df_meta)-matched} 条")
    
    if matched == 0:
        print(f"  💡 匹配失败！请确认 {root} 下是否存在与 ID 对应的图片文件。")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = df_meta[["image", "label"]].dropna()

    # 基于 kFold 划分 val
    if "kFold" in df_meta.columns:
        kfold_vals = pd.to_numeric(df_meta["kFold"], errors='coerce').round()
        is_val = kfold_vals == fold_idx
    else:
        val_col = f"valid_{fold_idx}"
        is_val = pd.to_numeric(df_meta[val_col], errors='coerce').fillna(0).round() == 0

    df_val = df_meta[is_val][["image", "label"]].reset_index(drop=True)
    df_rest = df_meta[~is_val][["image", "label"]].reset_index(drop=True)

    n_train, _, n_test = cfg.get("splits", (0, 0, 0))
    print(f"  📊 {name} Fold {fold_idx}: val={len(df_val)} 条, 剩余待分={len(df_rest)} 条")
    
    df_train, _, df_test = _stratified_split_pure(df_rest, n_train, 0, n_test)
    return df_train, df_val, df_test

def process_txt_splits(name, cfg):
    """🔹 处理 CovidCXR4 train/val/test.txt，输出相对于 root 的路径"""
    root = cfg["root"]
    lbl_map = cfg["args"]["label_map"]
    data = {"train": [], "val": [], "test": []}
    
    for split in ["train", "val", "test"]:
        fp = os.path.join(root, f"{split}.txt")
        if not os.path.exists(fp): continue
        with open(fp, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3: continue
                fname = parts[1]
                lbl_str = parts[2].lower()
                lbl_int = lbl_map.get(lbl_str)
                if lbl_int is not None:
                    # ✅ 输出相对于 root 的路径: train/xxx.png
                    data[split].append({"image": f"{split}/{fname}", "label": lbl_int})
                    
    return (pd.DataFrame(data["train"]) if data["train"] else pd.DataFrame(columns=["image","label"]),
            pd.DataFrame(data["val"]) if data["val"] else pd.DataFrame(columns=["image","label"]),
            pd.DataFrame(data["test"]) if data["test"] else pd.DataFrame(columns=["image","label"]))

def process_metadata_csv(name, cfg):
    """🔹 通用元数据处理器：递归搜索图片，输出相对于 root 的路径"""
    csv_path = cfg["metadata_csv"]
    root = cfg["root"]
    if not os.path.exists(csv_path): raise FileNotFoundError(csv_path)
    
    has_hdr = cfg.get("has_header", True)
    df = pd.read_csv(csv_path, header=None if not has_hdr else 0)
    df.columns = df.columns.astype(str).str.strip()
    
    if not has_hdr:
        img_s = df.iloc[:, cfg.get("img_idx",0)].astype(str).str.strip()
        lbl_s = df.iloc[:, cfg.get("label_idx",1)].astype(str).str.strip()
    else:
        img_c = cfg.get("img_col", "image_id")
        lbl_c = cfg.get("label_col", "dx")
        img_s = df[img_c].astype(str).str.strip() if img_c in df.columns else df.iloc[:,0].astype(str).str.strip()
        lbl_s = df[lbl_c].astype(str).str.strip() if lbl_c in df.columns else df.iloc[:,1].astype(str).str.strip()
        
    meta = pd.DataFrame({"image_raw": img_s, "label_str": lbl_s})
    meta["label"] = meta["label_str"].str.lower().map(cfg["args"]["label_map"])
    meta = meta.dropna(subset=["label"])

    # 🔑 核心：递归扫描搜索基目录，建立 文件名(无后缀) -> 相对于 root 的路径 映射
    search_bases = [root]
    if cfg.get("subdir"): 
        search_bases.append(os.path.join(root, cfg["subdir"]))
    
    stem_to_relpath = {}
    for base in search_bases:
        if not os.path.isdir(base): continue
        for ext in ['.jpg','.jpeg','.png','.tif','.tiff','.bmp']:
            for img_p in glob.glob(os.path.join(base, "**", f"*{ext}"), recursive=True):
                stem = os.path.splitext(os.path.basename(img_p))[0].lower()
                if stem not in stem_to_relpath:  # 首次匹配优先
                    stem_to_relpath[stem] = os.path.relpath(img_p, root)
    
    print(f"  🔍 建立 {len(stem_to_relpath)} 个路径映射。示例: {list(stem_to_relpath.items())[:3]}")
    
    def resolve_path(fname):
        stem = os.path.splitext(os.path.basename(fname))[0].lower()
        return stem_to_relpath.get(stem)
    
    meta["image"] = meta["image_raw"].apply(resolve_path)
    matched = meta["image"].notna().sum()
    print(f"  📊 元数据 {len(meta)} 条 | ✅ 成功关联 {matched} 条 | ❌ 未匹配 {len(meta)-matched} 条")
    
    if matched == 0:
        print("  💡 匹配失败！请检查 root/subdir 配置与实际文件结构是否一致。")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    meta = meta.dropna(subset=["image"]).astype({"label": int})[["image", "label"]]
    n_t, n_v, n_e = cfg.get("splits", (0,0,0))
    return _stratified_split_pure(meta, n_t, n_v, n_e)

def process_label_folders(name, cfg):
    """🔹 按类别文件夹扫描，输出相对于 root 的路径"""
    root = cfg["root"]  # ✅ root 已指向包含 Healthy/Tumor 的目录
    lbl_map = cfg["args"]["label_map"]
    recs = []
    
    for lbl_s, lbl_i in lbl_map.items():
        for folder in os.listdir(root):
            if folder.lower() == lbl_s.lower():
                folder_path = os.path.join(root, folder)
                for ext in IMG_EXTS:
                    for img in glob.glob(os.path.join(folder_path, ext)):
                        # ✅ 直接输出相对于 root 的路径: Healthy/file.jpg
                        recs.append({"image": f"{folder}/{os.path.basename(img)}", "label": lbl_i})
                break
                
    df = pd.DataFrame(recs) if recs else pd.DataFrame(columns=["image","label"])
    n_t, n_v, n_e = cfg.get("splits", (0,0,0))
    return _stratified_split_pure(df, n_t, n_v, n_e)

def process_manual_filename(name, cfg):
    """🔹 从文件名解析标签，输出相对于 root 的路径"""
    root = cfg["root"]
    base = os.path.join(root, cfg["subdir"]) if cfg.get("subdir") else root
    search = os.path.join(base, cfg.get("imgdir","images")) if os.path.exists(os.path.join(base, cfg.get("imgdir","images"))) else base
    
    imgs = []
    for ext in IMG_EXTS: imgs.extend(glob.glob(os.path.join(search, ext), recursive=True))
    if not imgs: return None, None, None
    
    lbl_map = cfg["args"]["label_map"]
    recs = []
    for img in imgs:
        fn = os.path.basename(img)
        lbl_s = fn.split('_')[0].split('.')[0].lower()
        if lbl_s not in lbl_map:
            parent = os.path.basename(os.path.dirname(img)).lower()
            if parent in lbl_map: lbl_s = parent
        lbl_i = lbl_map.get(lbl_s)
        if lbl_i is None: continue
        # ✅ 输出相对于 root 的路径
        recs.append({"image": os.path.relpath(img, root), "label": lbl_i})
        
    df = pd.DataFrame(recs) if recs else pd.DataFrame(columns=["image","label"])
    n_t, n_v, n_e = cfg.get("splits", (0,0,0))
    return _stratified_split_pure(df, n_t, n_v, n_e)

def process_ham10000(name, cfg):
    """🔹 专用：HAM10000 多目录图片 + 元数据映射，输出相对于 root 的路径"""
    csv_path = cfg["metadata_csv"]
    root = cfg["root"]
    label_map = cfg["args"]["label_map"]
    img_subdirs = cfg.get("img_subdirs", [
        "ham10000_images_part_1", "HAM10000_images_part_1",
        "ham10000_images_part_2", "HAM10000_images_part_2"
    ])

    # 1. 扫描子目录，建立 小写文件名(无后缀) -> 相对于 root 的路径 映射
    fname_to_relpath = {}
    for subdir in img_subdirs:
        dir_path = os.path.join(root, subdir)
        if not os.path.isdir(dir_path): continue
        for item in os.listdir(dir_path):
            if item.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                base = os.path.splitext(item)[0]
                fname_to_relpath[base.lower()] = f"{subdir}/{item}"  # ✅ 相对于 root

    if not fname_to_relpath:
        print(f"  ❌ {name} 未在子目录找到图片，跳过。")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    print(f"  🔍 共扫描到 {len(fname_to_relpath)} 张图片。示例: {list(fname_to_relpath.items())[0]}")

    # 2. 读取元数据并匹配
    df_meta = pd.read_csv(csv_path)
    img_col = cfg.get("img_col", "image_id")
    label_col = cfg.get("label_col", "dx")
    
    df = df_meta[[img_col, label_col]].copy()
    df.columns = ["image_id", "label_str"]
    df["id_clean"] = df["image_id"].astype(str).str.strip()

    def resolve_path(raw_id):
        c = raw_id.lower().strip()
        if c in fname_to_relpath: return fname_to_relpath[c]
        c_no_ext = os.path.splitext(c)[0]
        return fname_to_relpath.get(c_no_ext)

    df["image"] = df["id_clean"].apply(resolve_path)
    matched = df["image"].notna().sum()
    print(f"  📊 元数据 {len(df)} 条 | ✅ 成功关联 {matched} 条 | ❌ 未匹配 {len(df)-matched} 条")
    
    if matched == 0:
        print("  💡 匹配失败！请检查 metadata_csv 的 image_id 与实际文件名是否一致。")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df["label"] = df["label_str"].astype(str).str.lower().map(label_map)
    df_final = df.dropna(subset=["image", "label"]).astype({"label": int})[["image", "label"]]

    n_train, n_val, n_test = cfg.get("splits", (0, 0, 0))
    return _stratified_split_pure(df_final, n_train, n_val, n_test)

# ================= 3. 调度与执行 =================
PROCESSOR_REGISTRY = {
    "metadata_csv": process_metadata_csv,
    "cv5_csv": process_cv5_csv,
    "txt_splits": process_txt_splits,
    "label_folders": process_label_folders,
    "manual": process_manual_filename,
    "ham10000": process_ham10000
}

def generate_csv_for_dataset(name, cfg, out_dir=OUTPUT_DIR):
    proc = cfg.get("processor", "manual")
    handler = PROCESSOR_REGISTRY.get(proc)
    if not handler: raise ValueError(f"未知处理器: {proc}")
        
    print(f"\n🔄 处理 {name} [{proc}]...")
    tr, vl, te = handler(name, cfg)
    if tr is None or (len(tr)==0 and len(vl)==0 and len(te)==0):
        print(f"⚠️ {name} 无有效数据，跳过。\n"); return
    _save_csvs_unified(tr, vl, te, name, out_dir)

if __name__ == "__main__":
    targets = ["BUSBRA", "CovidCXR4", "BACH", "HAM10000", "BrainTumorCT", "BrainTumorMRI"]
    print(f"🎯 输出目录: {OUTPUT_DIR}\n")
    for n in targets:
        if n in DATASET_META: generate_csv_for_dataset(n, DATASET_META[n])
        else: print(f"⚠️ {n} 未配置，跳过。")
    print("✅ 全部完成！")