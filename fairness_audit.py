"""
fairness_audit.py — Phase 4: Fairness Audit
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

What this file does
────────────────────────────────────────────────────────────────────
Loads best_model.pt and runs a complete fairness audit across all
6 Fitzpatrick skin types, producing:

  1. Per-skin-type metrics
       accuracy, macro-F1, precision, recall, per-category F1

  2. Equalized Odds analysis
       max_F1 − min_F1 gap across skin types (per category)
       flags: ⚠  gap > 0.15  (significant disparity)
               🚨  gap > 0.30  (severe disparity)

  3. Output files
       fairness_report.json        — machine-readable audit trail
       per_type_bars.png           — accuracy + F1 bars per skin type
       equalized_odds_heatmap.png  — gap heatmap (9 categories × 6 types)
       confusion_per_type/         — one confusion matrix per skin type
       fairness_report.html        — self-contained shareable audit report

Usage (Colab)
──────────────
    !python fairness_audit.py \\
        --checkpoint /content/drive/MyDrive/skin_project/checkpoints/best_model.pt \\
        --csv        "/content/data/New folder/fitzpatrick17k.csv" \\
        --img_dir    "/content/data/New folder/background removed" \\
        --output_dir /content/drive/MyDrive/skin_project/fairness_audit \\
        --batch_size 32

Usage (local CPU)
──────────────────
    python fairness_audit.py --checkpoint best_model.pt --batch_size 4
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

# ── Ensure project directory is on sys.path ────────────────────────────────────
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model import build_model, SkinDiseaseClassifier, BACKBONE_DIM_TO_NAME

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Compute device: {DEVICE}")


# ─────────────────────────────────────────────────────────────────────────────
#  Inline constants (no dependency on category_mapping.py)
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_NAMES: Dict[int, str] = {
    0: "Malignant",
    1: "Inflammatory",
    2: "Viral / Parasitic",
    3: "Fungal / Infective",
    4: "Pigmentary",
    5: "Benign",
    6: "Acneiform",
    7: "Autoimmune",
    8: "Other",
}
NUM_CATEGORIES: int = len(CATEGORY_NAMES)

LABEL_TO_CATEGORY: Dict[str, int] = {
    "actinic keratosis": 0, "basal cell carcinoma": 0,
    "basal cell carcinoma morpheiform": 0, "solid cystic basal cell carcinoma": 0,
    "squamous cell carcinoma": 0, "lentigo maligna": 0,
    "malignant melanoma": 0, "melanoma": 0,
    "superficial spreading melanoma ssm": 0, "mycosis fungoides": 0,
    "kaposi sarcoma": 0, "langerhans cell histiocytosis": 0,
    "xeroderma pigmentosum": 0,
    "allergic contact dermatitis": 1, "dyshidrotic eczema": 1, "eczema": 1,
    "erythema annulare centrifigum": 1, "erythema elevatum diutinum": 1,
    "erythema multiforme": 1, "erythema nodosum": 1, "fixed eruptions": 1,
    "granuloma annulare": 1, "lichen amyloidosis": 1, "lichen planus": 1,
    "lichen simplex": 1, "livedo reticularis": 1, "neurodermatitis": 1,
    "neurotic excoriations": 1, "neutrophilic dermatoses": 1,
    "photodermatoses": 1, "pityriasis lichenoides chronica": 1,
    "pityriasis rosea": 1, "pityriasis rubra pilaris": 1,
    "porokeratosis actinic": 1, "porokeratosis of mibelli": 1,
    "prurigo nodularis": 1, "psoriasis": 1, "pustular psoriasis": 1,
    "seborrheic dermatitis": 1, "stasis edema": 1,
    "stevens johnson syndrome": 1, "sun damaged skin": 1,
    "urticaria": 1, "drug eruption": 1, "factitial dermatitis": 1,
    "perioral dermatitis": 1,
    "lyme disease": 2, "tick bite": 2, "myiasis": 2,
    "nematode infection": 2, "pediculosis lids": 2, "tungiasis": 2,
    "scabies": 3, "folliculitis": 3, "paronychia": 3,
    "granuloma pyogenic": 3, "pyogenic granuloma": 3, "behcets disease": 3,
    "acanthosis nigricans": 4, "drug induced pigmentary changes": 4,
    "incontinentia pigmenti": 4, "port wine stain": 4,
    "urticaria pigmentosa": 4, "vitiligo": 4, "porphyria": 4, "telangiectases": 4,
    "becker nevus": 5, "calcinosis cutis": 5, "congenital nevus": 5,
    "dermatofibroma": 5, "disseminated actinic porokeratosis": 5,
    "epidermal nevus": 5, "epidermolysis bullosa": 5, "fordyce spots": 5,
    "halo nevus": 5, "juvenile xanthogranuloma": 5, "keloid": 5,
    "keratosis pilaris": 5, "lymphangioma": 5, "milia": 5, "mucous cyst": 5,
    "naevus comedonicus": 5, "neurofibromatosis": 5, "nevocytic nevus": 5,
    "nevus sebaceous of jadassohn": 5, "papilomatosis confluentes and reticulate": 5,
    "pilar cyst": 5, "pilomatricoma": 5, "seborrheic keratosis": 5,
    "striae": 5, "syringoma": 5, "tuberous sclerosis": 5,
    "xanthomas": 5, "aplasia cutis": 5, "cheilitis": 5,
    "acne": 6, "acne vulgaris": 6, "hidradenitis": 6, "rhinophyma": 6, "rosacea": 6,
    "acquired autoimmune bullous diseaseherpes gestationis": 7,
    "dariers disease": 7, "dermatomyositis": 7, "ehlers danlos syndrome": 7,
    "hailey hailey disease": 7, "ichthyosis vulgaris": 7,
    "lupus erythematosus": 7, "lupus subacute": 7,
    "scleroderma": 7, "scleromyxedema": 7,
    "acrodermatitis enteropathica": 8, "mucinosis": 8,
    "necrobiosis lipoidica": 8, "sarcoidosis": 8,
}

FITZPATRICK_NAMES = {1: "Type I", 2: "Type II", 3: "Type III",
                     4: "Type IV", 5: "Type V",  6: "Type VI"}

# Thresholds for flagging disparities
WARN_GAP  = 0.15   # ⚠  yellow flag
ALERT_GAP = 0.30   # 🚨 red flag

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — CHECKPOINT LOADER (same auto-detect as xai.py)
# ═════════════════════════════════════════════════════════════════════════════

def load_best_model(checkpoint_path: str, num_disease_classes: int = 9) -> SkinDiseaseClassifier:
    """Auto-detects backbone variant and num_disease_classes from checkpoint."""
    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt       = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["model_state_dict"]

    epoch  = ckpt.get("epoch", "?")
    val_f1 = ckpt.get("val_f1", "N/A")
    log.info(f"  ↳ epoch={epoch}  val_f1={val_f1}")

    # Detect backbone
    proj_w = state_dict.get("image_proj.0.weight")
    if proj_w is not None:
        backbone_dim  = proj_w.shape[1]
        backbone_name = BACKBONE_DIM_TO_NAME.get(backbone_dim, "efficientnet_b0")
        log.info(f"  ↳ backbone_dim={backbone_dim} → {backbone_name}")
    else:
        backbone_name = "efficientnet_b0"

    # Detect num classes
    head_w = state_dict.get("disease_head.head.1.weight")
    if head_w is not None:
        num_disease_classes = head_w.shape[0]
        log.info(f"  ↳ disease classes={num_disease_classes}")

    model = build_model(
        num_disease_classes=num_disease_classes,
        num_skin_type_classes=6,
        backbone_name=backbone_name,
    )
    model.load_state_dict(state_dict)
    model.eval()
    log.info("✅ Model loaded.")
    return model


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — DATASET
# ═════════════════════════════════════════════════════════════════════════════

class FitzpatrickAuditDataset(Dataset):
    """
    Lightweight inference-only dataset.
    Returns image tensors + labels — no augmentation, no sampling tricks.
    Uses {md5hash}.jpg as the image filename (primary) with URL-basename fallback.
    """

    def __init__(
        self,
        csv_path: str,
        img_dir:  str,
        image_size: int = 224,
    ):
        self.img_dir = img_dir
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        df = pd.read_csv(csv_path)
        df["label_norm"] = df["label"].str.strip().str.lower()
        df["category"]   = df["label_norm"].map(lambda x: LABEL_TO_CATEGORY.get(x, 8))

        fitz_col = "fitzpatrick_scale" if "fitzpatrick_scale" in df.columns else "fitzpatrick"
        df["fitz"] = pd.to_numeric(df[fitz_col], errors="coerce")

        df["img_path"] = df.apply(self._resolve, axis=1)
        df = df[df["img_path"].notna() & df["fitz"].notna()].copy()
        df["fitz"] = df["fitz"].astype(int)

        self.df = df.reset_index(drop=True)
        log.info(
            f"Audit dataset: {len(self.df)} images found "
            f"({df['fitz'].value_counts().to_dict()})"
        )

    def _resolve(self, row) -> Optional[str]:
        # Primary: md5hash.jpg
        if "md5hash" in row.index and pd.notna(row["md5hash"]):
            p = os.path.join(self.img_dir, f"{row['md5hash']}.jpg")
            if os.path.isfile(p):
                return p
        # Fallback: URL basename
        for col in ["url", "image_path", "filename"]:
            if col in row.index and pd.notna(row[col]):
                fname = os.path.basename(str(row[col])).split("?")[0]
                p = os.path.join(self.img_dir, fname)
                if os.path.isfile(p):
                    return p
        return None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        try:
            img = Image.open(row["img_path"]).convert("RGB")
            tensor = self.transform(img)
        except Exception:
            tensor = torch.zeros(3, 224, 224)

        return {
            "image":    tensor,
            "metadata": torch.zeros(1, dtype=torch.float32),
            "category": int(row["category"]),
            "fitz":     int(row["fitz"]),
            "label":    str(row["label"]),
        }


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — INFERENCE
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(
    model:      SkinDiseaseClassifier,
    dataloader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs full inference on the dataset.

    Returns:
        all_preds     [N]  predicted category
        all_labels    [N]  true category
        all_fitz      [N]  Fitzpatrick type (1–6)
        all_confs     [N]  softmax confidence of predicted class
    """
    all_preds, all_labels, all_fitz, all_confs = [], [], [], []
    n_batches = len(dataloader)

    model.eval()
    for i, batch in enumerate(dataloader):
        images   = batch["image"].to(DEVICE)
        metadata = batch["metadata"].to(DEVICE)
        labels   = batch["category"].numpy()
        fitz     = batch["fitz"].numpy()

        logits = model(images, metadata)["disease_logits"]
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = probs.argmax(axis=1)
        confs  = probs.max(axis=1)

        all_preds.append(preds)
        all_labels.append(labels)
        all_fitz.append(fitz)
        all_confs.append(confs)

        if (i + 1) % 20 == 0 or (i + 1) == n_batches:
            log.info(f"  Inference: {i+1}/{n_batches} batches")

    return (
        np.concatenate(all_preds),
        np.concatenate(all_labels),
        np.concatenate(all_fitz),
        np.concatenate(all_confs),
    )


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — METRICS ENGINE
# ═════════════════════════════════════════════════════════════════════════════

def compute_metrics(
    preds:  np.ndarray,
    labels: np.ndarray,
    fitz:   np.ndarray,
) -> Dict:
    """
    Computes the full fairness metrics suite.

    Returns a nested dict:
        {
          "global": { accuracy, f1_macro, precision_macro, recall_macro,
                      per_category_f1 },
          "per_skin_type": {
              "Type I":  { n, accuracy, f1_macro, ... },
              ...
          },
          "equalized_odds": {
              category_name: { gap, min_type, max_type, min_f1, max_f1, flag }
          },
          "overall_gap": float   (max equalized-odds gap across all categories),
        }
    """
    results = {"per_skin_type": {}, "equalized_odds": {}}

    label_names = [CATEGORY_NAMES[i] for i in range(NUM_CATEGORIES)]

    # ── Global metrics ───────────────────────────────────────────────────────
    results["global"] = {
        "n":               int(len(preds)),
        "accuracy":        float(accuracy_score(labels, preds)),
        "f1_macro":        float(f1_score(labels, preds, average="macro",     zero_division=0)),
        "precision_macro": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(labels, preds, average="macro",    zero_division=0)),
        "per_category_f1": {
            CATEGORY_NAMES[i]: float(v)
            for i, v in enumerate(f1_score(labels, preds, average=None,
                                           labels=list(range(NUM_CATEGORIES)),
                                           zero_division=0))
        },
    }

    # ── Per-skin-type metrics ─────────────────────────────────────────────────
    type_f1_per_cat: Dict[int, List[float]] = {c: [] for c in range(NUM_CATEGORIES)}

    for fitz_val in range(1, 7):
        mask = fitz == fitz_val
        n    = int(mask.sum())
        if n == 0:
            results["per_skin_type"][FITZPATRICK_NAMES[fitz_val]] = {"n": 0}
            for c in range(NUM_CATEGORIES):
                type_f1_per_cat[c].append(float("nan"))
            continue

        p_sub = preds[mask]
        l_sub = labels[mask]

        per_cat_f1 = f1_score(
            l_sub, p_sub, average=None,
            labels=list(range(NUM_CATEGORIES)),
            zero_division=0,
        )
        for c in range(NUM_CATEGORIES):
            type_f1_per_cat[c].append(float(per_cat_f1[c]))

        results["per_skin_type"][FITZPATRICK_NAMES[fitz_val]] = {
            "n":               n,
            "accuracy":        float(accuracy_score(l_sub, p_sub)),
            "f1_macro":        float(f1_score(l_sub, p_sub, average="macro",     zero_division=0)),
            "precision_macro": float(precision_score(l_sub, p_sub, average="macro", zero_division=0)),
            "recall_macro":    float(recall_score(l_sub, p_sub, average="macro",    zero_division=0)),
            "per_category_f1": {
                CATEGORY_NAMES[c]: float(per_cat_f1[c])
                for c in range(NUM_CATEGORIES)
            },
        }

    # ── Equalized Odds ────────────────────────────────────────────────────────
    # For each disease category, compute the MAX − MIN F1 gap across skin types.
    max_gap = 0.0
    for c in range(NUM_CATEGORIES):
        vals          = [v for v in type_f1_per_cat[c] if not np.isnan(v)]
        fitz_names    = [FITZPATRICK_NAMES[f+1] for f, v in enumerate(type_f1_per_cat[c])
                         if not np.isnan(v)]
        if len(vals) < 2:
            gap, flag = 0.0, "insufficient_data"
            min_idx = max_idx = 0
        else:
            min_idx = int(np.argmin(vals))
            max_idx = int(np.argmax(vals))
            gap     = vals[max_idx] - vals[min_idx]
            flag    = ("🚨 SEVERE" if gap >= ALERT_GAP
                       else "⚠ WARN"  if gap >= WARN_GAP
                       else "✅ OK")
        max_gap = max(max_gap, gap)

        results["equalized_odds"][CATEGORY_NAMES[c]] = {
            "gap":      round(gap, 4),
            "min_f1":   round(vals[min_idx], 4) if vals else None,
            "max_f1":   round(vals[max_idx], 4) if vals else None,
            "min_type": fitz_names[min_idx] if vals else None,
            "max_type": fitz_names[max_idx] if vals else None,
            "flag":     flag,
            "per_type_f1": {
                FITZPATRICK_NAMES[f+1]: round(v, 4)
                for f, v in enumerate(type_f1_per_cat[c])
            },
        }

    results["overall_gap"]            = round(max_gap, 4)
    results["overall_flag"]           = (
        "🚨 SEVERE" if max_gap >= ALERT_GAP
        else "⚠ WARN" if max_gap >= WARN_GAP
        else "✅ OK"
    )
    results["timestamp"]              = datetime.utcnow().isoformat() + "Z"
    results["warn_threshold"]         = WARN_GAP
    results["alert_threshold"]        = ALERT_GAP

    return results


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — VISUALISATIONS
# ═════════════════════════════════════════════════════════════════════════════

DARK_BG    = "#0d0d1a"
DARK_PANEL = "#1a1a2e"
ACCENT     = "#7ec8e3"
GOLD       = "#f0c040"
RED_ALERT  = "#e74c3c"
GREEN_OK   = "#2ecc71"
ORANGE_WRN = "#e67e22"

FITZ_COLOURS = [
    "#fde8d8",   # Type I  — very light
    "#f5c5a3",   # Type II
    "#e8a07e",   # Type III
    "#c8784a",   # Type IV
    "#9c5a2a",   # Type V
    "#5c3010",   # Type VI — very dark
]


def plot_per_type_bars(metrics: Dict, output_dir: Path) -> None:
    """Bar chart: accuracy + F1 per Fitzpatrick type, with global reference line."""
    types    = [FITZPATRICK_NAMES[f] for f in range(1, 7)]
    acc_vals = [metrics["per_skin_type"].get(t, {}).get("accuracy", None) for t in types]
    f1_vals  = [metrics["per_skin_type"].get(t, {}).get("f1_macro",   None) for t in types]

    x     = np.arange(len(types))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK_BG)
    fig.suptitle(
        "Fairness Audit — Per Fitzpatrick Skin Type Performance",
        fontsize=14, fontweight="bold", color="white", y=1.02,
    )

    for ax, vals, title, ref_key in zip(
        axes,
        [acc_vals, f1_vals],
        ["Accuracy per Skin Type", "Macro-F1 per Skin Type"],
        ["accuracy", "f1_macro"],
    ):
        ax.set_facecolor(DARK_PANEL)
        bars = ax.bar(
            x, [v if v is not None else 0 for v in vals],
            width=width * 2,
            color=FITZ_COLOURS,
            edgecolor="#333355",
            linewidth=0.8,
            zorder=3,
        )
        global_val = metrics["global"][ref_key]
        ax.axhline(global_val, color=GOLD, lw=1.5, ls="--", zorder=4,
                   label=f"Global {ref_key}={global_val:.3f}")
        ax.axhline(global_val - WARN_GAP, color=ORANGE_WRN, lw=1, ls=":", zorder=4,
                   label=f"Warn threshold  (−{WARN_GAP})")
        ax.axhline(global_val - ALERT_GAP, color=RED_ALERT, lw=1, ls=":", zorder=4,
                   label=f"Alert threshold (−{ALERT_GAP})")

        # Value labels
        for bar, v in zip(bars, vals):
            if v is not None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=8, color="white", fontweight="bold",
                )

        n_vals = [metrics["per_skin_type"].get(t, {}).get("n", 0) for t in types]
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{t}\n(n={n})" for t, n in zip(types, n_vals)],
            color="white", fontsize=8,
        )
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(title.split()[0], color=ACCENT)
        ax.set_title(title, color=ACCENT, fontsize=10, fontweight="bold")
        ax.tick_params(colors="white", length=0)
        for sp in ax.spines.values():
            sp.set_color("#333355")
        ax.legend(fontsize=7, facecolor=DARK_PANEL, labelcolor="white",
                  edgecolor="none", loc="lower right")
        ax.yaxis.label.set_color("white")
        ax.grid(axis="y", color="#333355", lw=0.5, zorder=0)

    fname = output_dir / "per_type_bars.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    log.info(f"  Saved → {fname}")


def plot_equalized_odds_heatmap(metrics: Dict, output_dir: Path) -> None:
    """
    Heatmap of per-category × per-skin-type F1 scores.
    Colour: green (high F1) → red (low F1).
    A perfectly fair model has uniform rows (no column variation).
    """
    cats  = [CATEGORY_NAMES[c] for c in range(NUM_CATEGORIES)]
    types = [FITZPATRICK_NAMES[f] for f in range(1, 7)]

    # Build matrix [9 × 6]
    matrix = np.full((NUM_CATEGORIES, 6), np.nan)
    gap_vec = np.zeros(NUM_CATEGORIES)
    for ci, cat in enumerate(cats):
        eq = metrics["equalized_odds"].get(cat, {})
        gap_vec[ci] = eq.get("gap", 0.0)
        per = eq.get("per_type_f1", {})
        for fi, ftype in enumerate(types):
            v = per.get(ftype, None)
            if v is not None:
                matrix[ci, fi] = v

    # Custom diverging colormap: red → yellow → green
    cmap = LinearSegmentedColormap.from_list(
        "fairness",
        ["#c0392b", "#e67e22", "#f0c040", "#27ae60"],
        N=256,
    )

    fig = plt.figure(figsize=(12, 7), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[8, 1, 1],
        left=0.18, right=0.97,
        wspace=0.05,
    )

    ax_heat = fig.add_subplot(gs[0])
    ax_gap  = fig.add_subplot(gs[1])
    ax_cb   = fig.add_subplot(gs[2])

    ax_heat.set_facecolor(DARK_PANEL)

    im = ax_heat.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Annotate cells
    for ci in range(NUM_CATEGORIES):
        for fi in range(6):
            v = matrix[ci, fi]
            if not np.isnan(v):
                txt_col = "black" if 0.3 < v < 0.75 else "white"
                ax_heat.text(fi, ci, f"{v:.2f}", ha="center", va="center",
                             fontsize=7.5, color=txt_col, fontweight="bold")
            else:
                ax_heat.text(fi, ci, "N/A", ha="center", va="center",
                             fontsize=7, color="#555577")

    ax_heat.set_xticks(range(6))
    ax_heat.set_xticklabels(types, color="white", fontsize=9, fontweight="bold")
    ax_heat.xaxis.set_ticks_position("top")
    ax_heat.xaxis.set_label_position("top")
    ax_heat.set_yticks(range(NUM_CATEGORIES))
    ax_heat.set_yticklabels(cats, color="white", fontsize=9)
    ax_heat.tick_params(length=0)
    for sp in ax_heat.spines.values():
        sp.set_color("#333355")

    ax_heat.set_title(
        "Equalized Odds Heatmap — F1 per (Disease Category × Fitzpatrick Type)",
        color="white", fontsize=11, fontweight="bold", pad=14,
    )

    # Gap bar chart (right panel)
    ax_gap.set_facecolor(DARK_PANEL)
    gap_colours = [
        RED_ALERT  if g >= ALERT_GAP
        else ORANGE_WRN if g >= WARN_GAP
        else GREEN_OK
        for g in gap_vec
    ]
    ax_gap.barh(range(NUM_CATEGORIES), gap_vec, color=gap_colours,
                edgecolor="#333355", linewidth=0.5)
    ax_gap.set_yticks([])
    ax_gap.set_xticks([0, 0.15, 0.30])
    ax_gap.set_xticklabels(["0", ".15", ".30"], color="white", fontsize=7)
    ax_gap.set_xlim(0, max(gap_vec.max() + 0.05, 0.35))
    ax_gap.set_title("Gap\n(max−min)", color=ACCENT, fontsize=8, fontweight="bold")
    ax_gap.axvline(WARN_GAP,  color=ORANGE_WRN, lw=1, ls="--")
    ax_gap.axvline(ALERT_GAP, color=RED_ALERT,  lw=1, ls="--")
    ax_gap.tick_params(colors="white", length=0)
    for sp in ax_gap.spines.values():
        sp.set_color("#333355")
    ax_gap.invert_yaxis()

    # Colorbar
    plt.colorbar(im, cax=ax_cb)
    ax_cb.yaxis.set_tick_params(colors="white", labelsize=7)
    ax_cb.set_title("F1", color="white", fontsize=8)
    for sp in ax_cb.spines.values():
        sp.set_color("#333355")

    fig.text(
        0.5, -0.01,
        "🚨 Red gap bar ≥ 0.30  |  ⚠ Orange gap bar ≥ 0.15  |  ✅ Green gap bar < 0.15",
        ha="center", color="#aaaaaa", fontsize=8,
    )

    fname = output_dir / "equalized_odds_heatmap.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    log.info(f"  Saved → {fname}")


def plot_confusion_matrices(
    preds:  np.ndarray,
    labels: np.ndarray,
    fitz:   np.ndarray,
    output_dir: Path,
) -> None:
    """Saves one normalised confusion matrix per Fitzpatrick type."""
    cm_dir = output_dir / "confusion_per_type"
    cm_dir.mkdir(parents=True, exist_ok=True)

    short_names = ["Mal", "Infl", "Viral", "Fung",
                   "Pigm", "Ben", "Acne", "Auto", "Other"]

    for fitz_val in range(1, 7):
        mask = fitz == fitz_val
        if mask.sum() < 5:
            continue

        cm = confusion_matrix(labels[mask], preds[mask],
                              labels=list(range(NUM_CATEGORIES)))
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm  = np.where(row_sums > 0, cm_norm / row_sums, 0.0)

        fig, ax = plt.subplots(figsize=(7, 6), facecolor=DARK_BG)
        ax.set_facecolor(DARK_PANEL)

        sns.heatmap(
            cm_norm,
            ax=ax,
            annot=True, fmt=".2f",
            cmap="Blues",
            vmin=0, vmax=1,
            xticklabels=short_names,
            yticklabels=short_names,
            linewidths=0.3,
            linecolor="#333355",
            cbar_kws={"shrink": 0.8},
        )
        ax.set_xlabel("Predicted", color=ACCENT, fontsize=9)
        ax.set_ylabel("True",      color=ACCENT, fontsize=9)
        ax.set_title(
            f"Confusion Matrix — Fitzpatrick {FITZPATRICK_NAMES[fitz_val]}  "
            f"(n={int(mask.sum())})",
            color="white", fontsize=10, fontweight="bold",
        )
        ax.tick_params(colors="white", length=0)
        for sp in ax.spines.values():
            sp.set_color("#333355")

        fname = cm_dir / f"cm_type_{fitz_val}.png"
        fig.savefig(fname, dpi=130, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        log.info(f"  Saved → {fname}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — HTML REPORT GENERATOR
# ═════════════════════════════════════════════════════════════════════════════

def _colour_for_gap(gap: float) -> str:
    if gap >= ALERT_GAP:
        return "#e74c3c"
    if gap >= WARN_GAP:
        return "#e67e22"
    return "#2ecc71"


def _colour_for_val(val: float) -> str:
    if val >= 0.7:
        return "#2ecc71"
    if val >= 0.5:
        return "#f0c040"
    if val >= 0.3:
        return "#e67e22"
    return "#e74c3c"


def generate_html_report(
    metrics:    Dict,
    output_dir: Path,
    checkpoint_path: str,
) -> None:
    """Generates a self-contained, dark-themed HTML fairness audit report."""

    types    = [FITZPATRICK_NAMES[f] for f in range(1, 7)]
    g        = metrics["global"]
    pst      = metrics["per_skin_type"]
    eq       = metrics["equalized_odds"]
    ts       = metrics.get("timestamp", "unknown")
    ov_gap   = metrics["overall_gap"]
    ov_flag  = metrics["overall_flag"]

    # ── Per-type summary table ────────────────────────────────────────────────
    type_rows = ""
    for t in types:
        d = pst.get(t, {})
        n = d.get("n", 0)
        if n == 0:
            type_rows += f"<tr><td>{t}</td><td>0</td><td colspan='4'>No data</td></tr>"
            continue
        acc = d.get("accuracy", 0)
        f1  = d.get("f1_macro", 0)
        pr  = d.get("precision_macro", 0)
        rc  = d.get("recall_macro", 0)
        type_rows += (
            f"<tr>"
            f"<td>{t}</td><td>{n}</td>"
            f"<td style='color:{_colour_for_val(acc)}'>{acc:.3f}</td>"
            f"<td style='color:{_colour_for_val(f1)}'>{f1:.3f}</td>"
            f"<td style='color:{_colour_for_val(pr)}'>{pr:.3f}</td>"
            f"<td style='color:{_colour_for_val(rc)}'>{rc:.3f}</td>"
            f"</tr>"
        )

    # ── Equalized odds table ──────────────────────────────────────────────────
    eq_rows = ""
    for cat in [CATEGORY_NAMES[c] for c in range(NUM_CATEGORIES)]:
        d   = eq.get(cat, {})
        gap = d.get("gap", 0.0)
        eq_rows += (
            f"<tr>"
            f"<td>{cat}</td>"
            f"<td style='color:{_colour_for_gap(gap)};font-weight:bold'>{gap:.3f}</td>"
            f"<td>{d.get('min_type','—')} ({d.get('min_f1','—')})</td>"
            f"<td>{d.get('max_type','—')} ({d.get('max_f1','—')})</td>"
            f"<td>{d.get('flag','—')}</td>"
            f"</tr>"
        )

    # ── Per-category F1 global table ──────────────────────────────────────────
    cat_rows = ""
    for cat, f1v in g.get("per_category_f1", {}).items():
        cat_rows += (
            f"<tr><td>{cat}</td>"
            f"<td style='color:{_colour_for_val(f1v)}'>{f1v:.3f}</td></tr>"
        )

    overall_colour = _colour_for_gap(ov_gap)
    verdict = (
        "⚠ FAIRNESS CONCERN DETECTED" if ov_gap >= WARN_GAP
        else "✅ FAIRNESS WITHIN THRESHOLD"
    )
    verdict_col = RED_ALERT if ov_gap >= WARN_GAP else GREEN_OK

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fairness Audit Report — Skin Disease Classifier</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
  :root {{
    --bg:       #0d0d1a;
    --panel:    #1a1a2e;
    --border:   #333355;
    --accent:   #7ec8e3;
    --gold:     #f0c040;
    --text:     #e0e0f0;
    --muted:    #888899;
    --green:    #2ecc71;
    --orange:   #e67e22;
    --red:      #e74c3c;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg); color: var(--text);
    font-family: 'Inter', sans-serif; font-size: 14px;
    padding: 32px; max-width: 1100px; margin: 0 auto;
  }}
  h1 {{ font-size: 2em; color: var(--accent); margin-bottom: 4px; }}
  h2 {{ font-size: 1.2em; color: var(--gold); margin: 28px 0 12px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 1em; color: var(--accent); margin: 16px 0 8px; }}
  .meta {{ color: var(--muted); font-size: 0.85em; margin-bottom: 24px; }}
  .verdict {{
    display: inline-block; font-size: 1.3em; font-weight: 700;
    padding: 10px 24px; border-radius: 8px;
    background: var(--panel); border: 2px solid {verdict_col};
    color: {verdict_col}; margin: 12px 0;
  }}
  .kpi-row {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
    margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; text-align: center;
  }}
  .kpi .val {{ font-size: 1.85em; font-weight: 700; color: var(--accent); }}
  .kpi .lbl {{ font-size: 0.8em; color: var(--muted); margin-top: 4px; }}
  table {{
    width: 100%; border-collapse: collapse; margin-bottom: 16px;
    background: var(--panel); border-radius: 8px; overflow: hidden;
    font-size: 0.88em;
  }}
  th {{
    background: #252545; color: var(--accent); padding: 10px 14px;
    text-align: left; font-weight: 600; border-bottom: 1px solid var(--border);
  }}
  td {{
    padding: 9px 14px; border-bottom: 1px solid var(--border); color: var(--text);
  }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover {{ background: #1e1e38; }}
  img {{ max-width: 100%; border-radius: 10px; border: 1px solid var(--border); margin: 8px 0; }}
  .legend {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 8px 0; font-size: 0.82em; color: var(--muted); }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 5px; }}
  footer {{ color: var(--muted); font-size: 0.78em; margin-top: 40px; border-top: 1px solid var(--border); padding-top: 12px; }}
</style>
</head>
<body>

<h1>🧬 Fairness Audit Report</h1>
<p class="meta">
  Model checkpoint: <code>{checkpoint_path}</code> &nbsp;|&nbsp;
  Generated: {ts} &nbsp;|&nbsp;
  Total samples: {g['n']:,}
</p>

<div class="verdict">{verdict}</div>
<p style="color:var(--muted); margin-top:8px; font-size:0.85em;">
  Overall equalized-odds gap: <strong style="color:{overall_colour}">{ov_gap:.3f}</strong>
  &nbsp;|&nbsp; Warn ≥ {WARN_GAP} &nbsp;|&nbsp; Alert ≥ {ALERT_GAP}
</p>

<h2>Global Performance</h2>
<div class="kpi-row">
  <div class="kpi"><div class="val">{g['accuracy']:.1%}</div><div class="lbl">Accuracy</div></div>
  <div class="kpi"><div class="val">{g['f1_macro']:.3f}</div><div class="lbl">Macro F1</div></div>
  <div class="kpi"><div class="val">{g['precision_macro']:.3f}</div><div class="lbl">Macro Precision</div></div>
  <div class="kpi"><div class="val">{g['recall_macro']:.3f}</div><div class="lbl">Macro Recall</div></div>
</div>

<h2>Per Fitzpatrick Skin Type</h2>
<table>
  <thead><tr>
    <th>Skin Type</th><th>N (samples)</th>
    <th>Accuracy</th><th>Macro F1</th>
    <th>Macro Precision</th><th>Macro Recall</th>
  </tr></thead>
  <tbody>{type_rows}</tbody>
</table>

<h2>Equalized Odds Analysis</h2>
<div class="legend">
  <span><span class="dot" style="background:#2ecc71"></span>OK (gap &lt; {WARN_GAP})</span>
  <span><span class="dot" style="background:#e67e22"></span>Warn (gap ≥ {WARN_GAP})</span>
  <span><span class="dot" style="background:#e74c3c"></span>Severe (gap ≥ {ALERT_GAP})</span>
</div>
<table>
  <thead><tr>
    <th>Disease Category</th><th>F1 Gap (max−min)</th>
    <th>Worst Type (F1)</th><th>Best Type (F1)</th><th>Status</th>
  </tr></thead>
  <tbody>{eq_rows}</tbody>
</table>

<h2>Per-Category Global F1</h2>
<table style="max-width:420px">
  <thead><tr><th>Category</th><th>F1</th></tr></thead>
  <tbody>{cat_rows}</tbody>
</table>

<h2>Visualisations</h2>
<h3>Performance Bars</h3>
<img src="per_type_bars.png" alt="Per-type accuracy and F1 bars">

<h3>Equalized Odds Heatmap</h3>
<img src="equalized_odds_heatmap.png" alt="Equalized odds heatmap">

<h3>Confusion Matrices</h3>
{''.join(f'<img src="confusion_per_type/cm_type_{f}.png" alt="Confusion matrix Fitzpatrick Type {f}">' for f in range(1, 7))}

<footer>
  Multi-Ethnic Skin Disease Classifier — Fairness-Aware Medical AI &nbsp;|&nbsp;
  Author: Yash Bais &nbsp;|&nbsp;
  Thresholds: warn={WARN_GAP}, alert={ALERT_GAP}
</footer>
</body>
</html>"""

    fname = output_dir / "fairness_report.html"
    fname.write_text(html, encoding="utf-8")
    log.info(f"  Saved → {fname}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — PRINT SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

def print_summary(metrics: Dict) -> None:
    """Prints a clean terminal summary of the fairness audit."""
    g  = metrics["global"]
    eq = metrics["equalized_odds"]

    print("\n" + "═" * 65)
    print("  FAIRNESS AUDIT SUMMARY")
    print("═" * 65)
    print(f"  Global accuracy  : {g['accuracy']:.4f}")
    print(f"  Global macro-F1  : {g['f1_macro']:.4f}")
    print(f"  Global precision : {g['precision_macro']:.4f}")
    print(f"  Global recall    : {g['recall_macro']:.4f}")
    print(f"  Overall EO gap   : {metrics['overall_gap']:.4f}  {metrics['overall_flag']}")
    print()
    print("  Per Fitzpatrick Type:")
    print(f"  {'Type':<10} {'N':>6} {'Acc':>8} {'F1':>8}")
    print(f"  {'─'*36}")
    for f in range(1, 7):
        t = FITZPATRICK_NAMES[f]
        d = metrics["per_skin_type"].get(t, {})
        n = d.get("n", 0)
        if n == 0:
            print(f"  {t:<10} {'0':>6}   — no data —")
            continue
        print(f"  {t:<10} {n:>6} {d['accuracy']:>8.4f} {d['f1_macro']:>8.4f}")
    print()
    print("  Equalized Odds gaps:")
    for cat in [CATEGORY_NAMES[c] for c in range(NUM_CATEGORIES)]:
        d = eq.get(cat, {})
        print(f"  {cat:<25}: gap={d.get('gap',0):.3f}  {d.get('flag','')}")
    print("═" * 65 + "\n")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 4 — Fairness Audit for SkinDiseaseClassifier"
    )
    p.add_argument("--checkpoint", default="best_model.pt")
    p.add_argument("--csv",        default="/content/data/New folder/fitzpatrick17k.csv")
    p.add_argument("--img_dir",    default="/content/data/New folder/background removed")
    p.add_argument("--output_dir", default="fairness_audit_outputs")
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--num_workers",type=int,   default=4)
    p.add_argument("--image_size", type=int,   default=224)
    p.add_argument("--num_disease_classes", type=int, default=9)
    return p.parse_args()


def main():
    args       = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 65)
    log.info("  PHASE 4 — FAIRNESS AUDIT")
    log.info("=" * 65)
    log.info(f"  checkpoint : {args.checkpoint}")
    log.info(f"  output_dir : {output_dir}")
    log.info(f"  batch_size : {args.batch_size}")

    # 1. Load model
    model = load_best_model(args.checkpoint, args.num_disease_classes)

    # 2. Build dataset + loader
    dataset = FitzpatrickAuditDataset(
        csv_path   = args.csv,
        img_dir    = args.img_dir,
        image_size = args.image_size,
    )
    if len(dataset) == 0:
        log.error(
            "No images found! Check --img_dir and that images are named {md5hash}.jpg"
        )
        return

    loader = DataLoader(
        dataset,
        batch_size  = args.batch_size,
        shuffle     = False,
        num_workers = args.num_workers,
        pin_memory  = (DEVICE.type == "cuda"),
    )

    # 3. Inference
    log.info("\nRunning inference …")
    preds, labels, fitz, confs = run_inference(model, loader)
    log.info(f"  {len(preds)} samples inferred")

    # 4. Metrics
    log.info("Computing fairness metrics …")
    metrics = compute_metrics(preds, labels, fitz)

    # 5. Save JSON
    json_path = output_dir / "fairness_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    log.info(f"  JSON saved → {json_path}")

    # 6. Plots
    log.info("Generating visualisations …")
    plot_per_type_bars(metrics, output_dir)
    plot_equalized_odds_heatmap(metrics, output_dir)
    plot_confusion_matrices(preds, labels, fitz, output_dir)

    # 7. HTML report
    log.info("Generating HTML report …")
    generate_html_report(metrics, output_dir, args.checkpoint)

    # 8. Print terminal summary
    print_summary(metrics)

    log.info("=" * 65)
    log.info("  ✅  Fairness audit complete.")
    log.info(f"  Outputs saved to: {output_dir.resolve()}")
    log.info(f"  Open:  {output_dir / 'fairness_report.html'}")
    log.info("=" * 65)
    log.info("\nNext step → Phase 5: deployment (FastAPI + Streamlit)")


if __name__ == "__main__":
    main()
