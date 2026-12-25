"""
Dataset module for Image-Based Screening Extension.
Downloads, extracts, parses, and loads the mini-MIAS mammography dataset (322 images).
Labels: Normal (0), Benign (1), Malignant (2).
Provides PyTorch Dataset and DataLoaders with stratified train/val/test splits.
"""

import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data_mias"
TAR_PATH = DATA_DIR / "all-mias.tar.gz"
IMAGES_DIR = DATA_DIR / "images"

FIGSHARE_URL = "https://ndownloader.figshare.com/files/10832783"

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
CLASS_TO_IDX = {"Normal": 0, "Benign": 1, "Malignant": 2}


def download_and_extract_mias(force: bool = False) -> Path:
    """
    Downloads all-mias.tar.gz from verified academic Figshare mirror and extracts PGM images.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    info_path = DATA_DIR / "Info.txt"
    if not force and info_path.exists() and len(list(IMAGES_DIR.glob("*.pgm"))) >= 322:
        return DATA_DIR

    if not TAR_PATH.exists() or force:
        print(f"Downloading mini-MIAS dataset (106 MB) from {FIGSHARE_URL}...")
        req = urllib.request.Request(
            FIGSHARE_URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, timeout=120) as response, open(TAR_PATH, "wb") as out_file:
            # Stream download with progress
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            block_size = 1024 * 1024  # 1 MB
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                out_file.write(buffer)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    if downloaded % (10 * block_size) < block_size:
                        print(f" -> Downloaded {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({percent:.1f}%)")
        print("Download complete.")

    print("Extracting all-mias.tar.gz...")
    with tarfile.open(TAR_PATH, "r:gz") as tar:
        for member in tar.getmembers():
            name = os.path.basename(member.name)
            if not name:
                continue
            if name.lower().endswith(".pgm"):
                # Extract image to images/ directory
                member.name = name
                tar.extract(member, path=IMAGES_DIR)
            elif "info" in name.lower() or "readme" in name.lower():
                member.name = "Info.txt"
                tar.extract(member, path=DATA_DIR)
    print(f"Extracted {len(list(IMAGES_DIR.glob('*.pgm')))} PGM mammograms.")
    return DATA_DIR


def parse_mias_metadata(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Parses Info.txt from mini-MIAS dataset into structured DataFrame.
    Maps:
      NORM -> Normal (0)
      B    -> Benign (1)
      M    -> Malignant (2)
    Resolves multi-abnormality records to the highest severity (Malignant > Benign > Normal).
    """
    dir_path = data_dir or DATA_DIR
    info_file = dir_path / "Info.txt"

    if not info_file.exists():
        download_and_extract_mias()

    records: Dict[str, Dict[str, Any]] = {}
    with open(info_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue

            ref_num = parts[0].strip()
            if not ref_num.startswith("mdb"):
                continue

            tissue_type = parts[1].strip() if len(parts) > 1 else "Unknown"
            abnormality = parts[2].strip() if len(parts) > 2 else "NORM"
            severity = parts[3].strip() if len(parts) > 3 else "N"

            # Determine class label
            if abnormality == "NORM" or severity in ("N", ""):
                label_str = "Normal"
                label_idx = 0
            elif severity == "B":
                label_str = "Benign"
                label_idx = 1
            elif severity == "M":
                label_str = "Malignant"
                label_idx = 2
            else:
                label_str = "Normal"
                label_idx = 0

            # If image has multiple lines, keep highest severity
            if ref_num in records:
                existing_label_idx = records[ref_num]["label_idx"]
                if label_idx > existing_label_idx:
                    records[ref_num]["label_str"] = label_str
                    records[ref_num]["label_idx"] = label_idx
                    records[ref_num]["abnormality"] = abnormality
            else:
                img_path = IMAGES_DIR / f"{ref_num}.pgm"
                records[ref_num] = {
                    "ref_num": ref_num,
                    "tissue_type": tissue_type,
                    "abnormality": abnormality,
                    "severity": severity,
                    "label_str": label_str,
                    "label_idx": label_idx,
                    "image_path": str(img_path),
                    "exists": img_path.exists(),
                }

    df = pd.DataFrame(list(records.values()))
    # Filter to only existing images
    df = df[df["exists"]].reset_index(drop=True)
    return df


class MammogramDataset(Dataset):
    """
    PyTorch Dataset for mammogram image classification.
    Opens PGM grayscale image, applies preprocessing and augmentation,
    and returns 3-channel tensor of size (3, 224, 224) and target class integer.
    """
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        target = int(row["label_idx"])
        ref_num = str(row["ref_num"])

        try:
            # Mini-MIAS images are 1024x1024 grayscale PGM files
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback black image if corrupted
            img = Image.new("RGB", (224, 224), color=0)

        if self.transform:
            img_tensor = self.transform(img)
        else:
            default_tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            img_tensor = default_tf(img)

        return img_tensor, target, ref_num


def get_mias_dataloaders(
    batch_size: int = 16,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame, np.ndarray]:
    """
    Splits mini-MIAS dataset with class stratification:
      Train: 70%, Validation: 15%, Test: 15%.
    Computes class weights to handle natural class imbalance.
    Returns (train_loader, val_loader, test_loader, full_df, class_weights).
    """
    df = parse_mias_metadata()

    # Stratified split using scikit-learn
    from sklearn.model_selection import train_test_split

    train_val_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label_idx"]
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df, test_size=relative_val_size, random_state=random_state, stratify=train_val_df["label_idx"]
    )

    # Compute balanced class weights for loss function
    class_counts = train_df["label_idx"].value_counts().sort_index().values
    total_samples = len(train_df)
    n_classes = len(class_counts)
    class_weights = total_samples / (n_classes * class_counts.astype(np.float32))

    # Standard clinical image augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = MammogramDataset(train_df, transform=train_transform)
    val_ds = MammogramDataset(val_df, transform=eval_transform)
    test_ds = MammogramDataset(test_df, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, df, class_weights


if __name__ == "__main__":
    download_and_extract_mias()
    meta = parse_mias_metadata()
    print("Class breakdown:\n", meta["label_str"].value_counts())
