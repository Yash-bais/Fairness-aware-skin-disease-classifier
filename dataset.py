"""
dataset.py — Phase 1: Data Engineering
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

Confirmed environment (Google Colab + Kaggle download):
    Images  : /content/data/images/{md5hash}.jpg
    CSV     : /content/data/fitzpatrick17k.csv

Confirmed CSV columns:
    md5hash | fitzpatrick_scale | fitzpatrick_centaur | label |
    nine_partition_label | three_partition_label | qc | url | url_alphanum

Key design decisions:
    - fitzpatrick_scale 1–6 mapped to class indices 0–5.
      Rows with -1 (unlabelled, 565 rows) are DROPPED — no fairness signal.
    - WeightedRandomSampler weights are computed per SKIN TYPE (not disease),
      so every training batch sees Fitzpatrick Types I–VI equally.
      Disease imbalance is handled separately by Focal Loss in train.py.
    - No patient metadata exists in this dataset. The metadata tensor is a
      single zero-vector placeholder; the Cross-Attention layer ignores it
      via its residual connection until real features are engineered.
    - small_test_mode=True caps the dataset at 100 samples — safe for
      local CPU / 16 GB RAM prototyping before moving to Colab.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold

# ─────────────────────────────────────────────────────────────────────────────
#  Logging & device
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Compute device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
#  Project-wide constants
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE          = 224
COLAB_CSV         = "/content/data/fitzpatrick17k.csv"
COLAB_IMG_DIR     = "/content/data/images"

MINORITY_TYPES    = {5, 6}   # heavy augmentation targets

# fitzpatrick_scale 1–6  →  class index 0–5
FITZ_TO_IDX       = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
NUM_SKIN_TYPES    = 6


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — AUGMENTATION PIPELINES
# ═════════════════════════════════════════════════════════════════════════════

def _norm() -> A.Normalize:
    return A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def get_train_transforms(img_size: int = IMG_SIZE) -> A.Compose:
    """Standard augmentation — applied to ALL training samples."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.05, p=0.4),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.2),
        _norm(),
        ToTensorV2(),
    ])


def get_minority_transforms(img_size: int = IMG_SIZE) -> A.Compose:
    """
    Heavy augmentation — applied only to Fitzpatrick Types V & VI.

    CLAHE       : recovers subtle texture detail on darker skin that global
                  normalisation tends to flatten.
    CoarseDropout: forces whole-lesion learning rather than single-patch
                  memorisation — critical for under-represented types.
    ElasticTransform: simulates clinical photo variation; adds geometric
                  diversity the minority types lack from fewer samples.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=80, sigma=10, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
            A.OpticalDistortion(distort_limit=0.3, p=1.0),
        ], p=0.5),
        A.CoarseDropout(
            max_holes=8, max_height=img_size // 8, max_width=img_size // 8,
            min_holes=2, fill_value=0, p=0.4,
        ),
        A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.12, p=0.7),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        _norm(),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = IMG_SIZE) -> A.Compose:
    """Validation / test — deterministic, no augmentation."""
    return A.Compose([
        A.Resize(img_size, img_size),
        _norm(),
        ToTensorV2(),
    ])


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — DATASET CLASS
# ═════════════════════════════════════════════════════════════════════════════

class Fitzpatrick17kDataset(Dataset):
    """
    PyTorch Dataset for the Fitzpatrick 17k skin disease benchmark.

    __getitem__ returns:
    ┌──────────────────────┬──────────────────────────────────────────────────┐
    │ 'image'              │ FloatTensor [3, 224, 224] — normalised image      │
    │ 'disease_label'      │ int ∈ [0, 113]  — encoded disease class           │
    │ 'skin_type_label'    │ int ∈ [0,   5]  — Fitzpatrick I–VI → index 0–5   │
    │ 'metadata'           │ FloatTensor [1] — zero placeholder                │
    └──────────────────────┴──────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        csv_path:           str                    = COLAB_CSV,
        img_dir:            str                    = COLAB_IMG_DIR,
        split:              str                    = "train",
        transform:          Optional[A.Compose]    = None,
        minority_transform: Optional[A.Compose]    = None,
        apply_minority_aug: bool                   = True,
        disease_encoder:    Optional[LabelEncoder] = None,
        small_test_mode:    bool                   = False,
    ):
        self.img_dir            = Path(img_dir)
        self.split              = split
        self.apply_minority_aug = apply_minority_aug and (split == "train")
        self.small_test_mode    = small_test_mode

        self.transform          = transform or (
            get_train_transforms() if split == "train" else get_val_transforms()
        )
        self.minority_transform = minority_transform or get_minority_transforms()

        # ── Load & clean ──────────────────────────────────────────────────
        self.df = self._load_and_clean(csv_path)

        # ── small_test_mode cap ───────────────────────────────────────────
        if self.small_test_mode:
            self.df = (
                self.df.groupby("label", group_keys=False)
                .apply(lambda g: g.head(1))
                .head(100)
                .reset_index(drop=True)
            )
            log.warning(
                f"[small_test_mode] Capped at {len(self.df)} samples — "
                f"safe for local CPU / 16 GB RAM."
            )

        # ── Skin-type label: fixed mapping, no encoder needed ─────────────
        # fitzpatrick_scale 1–6  →  skin_type_label 0–5
        self.df["skin_type_label"] = self.df["fitzpatrick_scale"].map(FITZ_TO_IDX)

        # ── Disease label: LabelEncoder (shared across splits) ────────────
        if disease_encoder is None:
            self.disease_encoder = LabelEncoder()
            self.df["disease_label"] = self.disease_encoder.fit_transform(
                self.df["label"]
            )
        else:
            self.disease_encoder = disease_encoder
            self.df["disease_label"] = self.disease_encoder.transform(
                self.df["label"]
            )

        self.num_disease_classes = len(self.disease_encoder.classes_)

        log.info(
            f"[Fitzpatrick17kDataset | {split}] "
            f"n={len(self.df)} | diseases={self.num_disease_classes}"
        )
        log.info("Skin-type distribution:\n" + self.skin_type_distribution().to_string())

    # ─────────────────────────────────────────────────────────────────────

    def _load_and_clean(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        log.info(f"CSV loaded: {csv_path} [{len(df)} rows]")

        # Validate columns
        for col in ("md5hash", "label", "fitzpatrick_scale"):
            if col not in df.columns:
                raise ValueError(
                    f"Missing column '{col}'. Found: {list(df.columns)}"
                )

        # Drop unlabelled skin-type rows
        before = len(df)
        df = df[df["fitzpatrick_scale"].isin([1, 2, 3, 4, 5, 6])].copy()
        log.info(f"Dropped {before - len(df)} rows where fitzpatrick_scale == -1")

        # Clean disease labels
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df = df[df["label"].notna() & (df["label"] != "nan")].copy()

        # Resolve image paths
        df["img_path"] = df["md5hash"].apply(
            lambda h: str(self.img_dir / f"{h}.jpg")
        )

        # Drop missing files
        before = len(df)
        df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)
        missing = before - len(df)
        if missing:
            log.warning(
                f"Dropped {missing} rows — image file not found on disk. "
                f"Verify your Kaggle download completed fully."
            )

        return df

    # ─────────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]

        # Load image
        try:
            image = np.array(Image.open(row["img_path"]).convert("RGB"))
        except Exception as e:
            log.error(f"Cannot open {row['img_path']}: {e}. Using black fallback.")
            image = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        # Choose pipeline
        fitz_raw   = int(row["fitzpatrick_scale"])
        is_minority = fitz_raw in MINORITY_TYPES
        pipeline   = (
            self.minority_transform
            if (self.apply_minority_aug and is_minority)
            else self.transform
        )
        image_tensor: torch.Tensor = pipeline(image=image)["image"]   # [3, 224, 224]

        return {
            "image"           : image_tensor,
            "disease_label"   : int(row["disease_label"]),      # 0–113
            "skin_type_label" : int(row["skin_type_label"]),    # 0–5
            "metadata"        : torch.zeros(1, dtype=torch.float32),
        }

    # ─────────────────────────────────────────────────────────────────────
    #  Fairness sampler weights
    # ─────────────────────────────────────────────────────────────────────

    def get_skin_type_weights(self) -> torch.Tensor:
        """
        Per-sample inverse-frequency weights based on Fitzpatrick type.

        w_i = 1 / count(skin_type of sample i)

        Example from this dataset:
            Type II  (4808 samples) → weight ≈ 0.000208
            Type VI  ( 635 samples) → weight ≈ 0.001575  (7.5× higher)

        The WeightedRandomSampler uses these to draw Type VI samples
        7.5× more often, producing demographically balanced batches.
        """
        labels  = self.df["skin_type_label"].values
        unique, counts = np.unique(labels, return_counts=True)
        counts  = np.where(counts == 0, 1, counts)   # guard against empty class
        per_class_weight  = 1.0 / counts             # [NUM_SKIN_TYPES]
        sample_weights    = per_class_weight[labels]  # [N]
        return torch.from_numpy(sample_weights.astype(np.float32))

    def skin_type_distribution(self) -> pd.Series:
        return (
            self.df["fitzpatrick_scale"]
            .map({1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"})
            .value_counts()
            .sort_index()
            .rename("count")
        )


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — STRATIFIED K-FOLD
# ═════════════════════════════════════════════════════════════════════════════

def get_kfold_indices(
    df:           pd.DataFrame,
    n_splits:     int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Stratified k-fold on disease label.
    Ensures all 114 disease classes appear in every fold's train and val sets.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(df, df["disease_label"]))


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — DATALOADER FACTORY
# ═════════════════════════════════════════════════════════════════════════════

def build_dataloaders(
    csv_path:              str  = COLAB_CSV,
    img_dir:               str  = COLAB_IMG_DIR,
    fold:                  int  = 0,
    n_splits:              int  = 5,
    batch_size:            int  = 32,
    num_workers:           int  = 4,
    img_size:              int  = IMG_SIZE,
    use_skin_type_sampler: bool = True,
    small_test_mode:       bool = False,
) -> Tuple[DataLoader, DataLoader, Fitzpatrick17kDataset, Fitzpatrick17kDataset]:
    """
    Build train and validation DataLoaders for one k-fold split.

    Local CPU (16 GB RAM):
        build_dataloaders(batch_size=4, num_workers=0, small_test_mode=True)

    Colab T4 GPU (full training):
        build_dataloaders(batch_size=32, num_workers=4)
    """
    on_gpu     = DEVICE.type == "cuda"
    pin_memory = on_gpu
    workers    = num_workers if on_gpu else 0

    log.info(
        f"Building DataLoaders | device={DEVICE} | fold={fold}/{n_splits} | "
        f"batch={batch_size} | small_test_mode={small_test_mode}"
    )

    # Train dataset — fits the LabelEncoder
    train_ds = Fitzpatrick17kDataset(
        csv_path=csv_path, img_dir=img_dir, split="train",
        transform=get_train_transforms(img_size),
        minority_transform=get_minority_transforms(img_size),
        apply_minority_aug=True,
        small_test_mode=small_test_mode,
    )

    # Val dataset — reuses train's encoder so class indices match
    val_ds = Fitzpatrick17kDataset(
        csv_path=csv_path, img_dir=img_dir, split="val",
        transform=get_val_transforms(img_size),
        apply_minority_aug=False,
        disease_encoder=train_ds.disease_encoder,
        small_test_mode=small_test_mode,
    )

    # k-fold split
    splits              = get_kfold_indices(train_ds.df, n_splits=n_splits)
    train_idx, val_idx  = splits[fold % len(splits)]
    train_subset        = Subset(train_ds, train_idx)
    val_subset          = Subset(val_ds,   val_idx)

    # Skin-type balanced sampler
    sampler = None
    if use_skin_type_sampler:
        fold_weights = train_ds.get_skin_type_weights()[train_idx]
        sampler = WeightedRandomSampler(
            weights=fold_weights,
            num_samples=len(fold_weights),
            replacement=True,
        )
        log.info("WeightedRandomSampler (skin-type balanced) active.")

    train_loader = DataLoader(
        train_subset, batch_size=batch_size,
        sampler=sampler, shuffle=(sampler is None),
        num_workers=workers, pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size,
        shuffle=False, num_workers=workers,
        pin_memory=pin_memory, drop_last=False,
    )

    log.info(f"Train batches={len(train_loader)} | Val batches={len(val_loader)}")
    return train_loader, val_loader, train_ds, val_ds


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — SMOKE TEST
#  Local:  python dataset.py --small_test --batch_size 4
#  Colab:  python dataset.py
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",         default=COLAB_CSV)
    parser.add_argument("--img_dir",     default=COLAB_IMG_DIR)
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--small_test",  action="store_true")
    args = parser.parse_args()

    train_dl, val_dl, train_ds, val_ds = build_dataloaders(
        csv_path=args.csv,
        img_dir=args.img_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        small_test_mode=args.small_test,
    )

    batch = next(iter(train_dl))

    print("\n" + "─" * 55)
    print("  BATCH INSPECTION")
    print("─" * 55)
    print(f"  image           : {tuple(batch['image'].shape)}  dtype={batch['image'].dtype}")
    print(f"  disease_label   : {batch['disease_label'].tolist()}")
    print(f"  skin_type_label : {batch['skin_type_label'].tolist()}  (0=I … 5=VI)")
    print(f"  metadata        : {tuple(batch['metadata'].shape)}")
    print()
    print("  Skin-type distribution in train set:")
    for ftype, cnt in train_ds.skin_type_distribution().items():
        bar = "█" * (cnt // 100)
        print(f"    Type {ftype:>3}  {cnt:>5}  {bar}")
    print()
    print(f"  num_disease_classes : {train_ds.num_disease_classes}")
    print(f"  Train batches       : {len(train_dl)}")
    print(f"  Val   batches       : {len(val_dl)}")
    print("─" * 55)
    print("  ✅  Smoke test passed\n")
