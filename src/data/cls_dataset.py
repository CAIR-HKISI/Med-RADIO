"""Classification dataset loader for linear probing / fine-tuning."""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.cls_dataset_config import CLS_ROOT, DATASET_META


class DS_dataset(Dataset):
    def __init__(self, root_dir, dataset_config, split="train", transform=None, sample_ratio=1.0):
        self.transform = transform
        self.dataset_root = dataset_config.get("root", root_dir)
        self.subdir = dataset_config.get("subdir", "")

        csv_dir = dataset_config.get("csv_dir", os.path.join(self.dataset_root, self.subdir))
        csv_path = os.path.join(csv_dir, dataset_config[f"csv_{split}"])
        self.data = pd.read_csv(csv_path)

        if split == "train" and sample_ratio < 1.0:
            self.data_sampled = (
                self.data.groupby("label", group_keys=False)
                .apply(lambda x: x.sample(frac=sample_ratio, random_state=42))
                .reset_index(drop=True)
            )
        else:
            self.data_sampled = self.data

        print(f"[{split}] n={len(self.data_sampled)} csv={csv_path}")
        print(self.data_sampled["label"].value_counts().sort_index())

        self.image_dir = (
            os.path.join(self.dataset_root, self.subdir) if self.subdir else self.dataset_root
        )
        self.image_paths = self.data_sampled["image"]
        self.labels = self.data_sampled["label"]

    def __len__(self):
        return len(self.data_sampled)

    def __getitem__(self, idx):
        img_ref = str(self.image_paths[idx]).strip()

        for base in (self.image_dir, self.dataset_root):
            p = os.path.join(base, img_ref)
            if os.path.exists(p):
                return self._load_image(p, idx)

        if img_ref.startswith("images/"):
            clean_ref = img_ref[7:]
            for base in (self.image_dir, self.dataset_root):
                p = os.path.join(base, clean_ref)
                if os.path.exists(p):
                    return self._load_image(p, idx)

        stem = os.path.splitext(img_ref)[0]
        for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
            for base in (self.image_dir, self.dataset_root):
                p = os.path.join(base, stem + ext)
                if os.path.exists(p):
                    return self._load_image(p, idx)

        raise FileNotFoundError(
            f"Image not found: '{img_ref}' "
            f"(tried under {self.image_dir} and {self.dataset_root})"
        )

    def _load_image(self, path, idx):
        image = Image.open(path).convert("RGB")
        label = int(self.labels[idx])
        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloader(
    config,
    split="train",
    transform=None,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    sample_ratio=1.0,
    drop=False,
):
    base_root = config.get("root", CLS_ROOT)
    dataset = DS_dataset(base_root, config, split, transform, sample_ratio)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if split == "train" else False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=2,
        persistent_workers=num_workers > 0,
        drop_last=drop,
    )


if __name__ == "__main__":
    TEST_TRANSFORM = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    for ds_name, cfg in DATASET_META.items():
        print(f"\n=== {ds_name} ===")
        for split in ("train", "val", "test"):
            if f"csv_{split}" not in cfg:
                continue
            ds = DS_dataset(CLS_ROOT, cfg, split=split, transform=TEST_TRANSFORM)
            img, label = ds[0]
            print(f"  {split}: n={len(ds)} shape={tuple(img.shape)} label={label}")
