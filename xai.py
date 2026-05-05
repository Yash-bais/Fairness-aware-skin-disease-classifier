"""
xai.py — Phase 3: Explainability (XAI)
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

What this file does
────────────────────────────────────────────────────────────────────
Grad-CAM (Gradient-weighted Class Activation Mapping) on the best
trained checkpoint.  For each of the 9 disease categories AND for
representative samples across all 6 Fitzpatrick skin types we:

  1. Hook the last EfficientNet-B0 convolutional block to capture
     the feature-map activations and their gradients w.r.t. the
     predicted class score.

  2. Compute the Grad-CAM heatmap:
       α_k  = GlobalAvgPool(∂y_c / ∂A^k)     ← importance weights
       L^c  = ReLU( Σ_k  α_k · A^k )         ← class-discriminative map

  3. Upsample the heatmap to 224×224 and overlay it on the original
     image using a jet colormap (blue→green→red = low→high activation).

  4. Save grids of heatmaps to:
       xai_outputs/per_category/   — one grid per disease category
       xai_outputs/per_skin_type/  — one grid per Fitzpatrick type
       xai_outputs/summary_grid.png — full 9×6 summary

This gives you the VISUAL EVIDENCE for the Phase 4 fairness audit:
  • Does the model focus on the lesion across skin types?
  • Does it shift attention to background on darker skin?

Usage (Colab)
──────────────
    !python xai.py \\
        --checkpoint /content/drive/MyDrive/skin_project/checkpoints/best_model.pt \\
        --csv        /content/data/New\\ folder/fitzpatrick17k.csv \\
        --img_dir    /content/data/New\\ folder/background\\ removed \\
        --output_dir /content/drive/MyDrive/skin_project/xai_outputs \\
        --samples_per_class 6

Usage (local, CPU)
───────────────────
    python xai.py --checkpoint best_model.pt --samples_per_class 2
"""

import os
import sys
import logging
import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — works in Colab and on servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# ── Ensure project directory is on sys.path ────────────────────────────────────
# When running in Colab with !python xai.py, the CWD is /content/ but the
# project files (model.py) live next to xai.py.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── Local imports (model only — category constants are inlined below) ──────────
from model import build_model, SkinDiseaseClassifier, BACKBONE_DIM_TO_NAME

# ── Inline category constants — no dependency on category_mapping.py ───────────
# Mirrors category_mapping.py exactly so xai.py is fully self-contained in Colab.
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
NUM_CATEGORIES: int = len(CATEGORY_NAMES)   # 9

LABEL_TO_CATEGORY: Dict[str, int] = {
    # 0: MALIGNANT
    "actinic keratosis": 0, "basal cell carcinoma": 0,
    "basal cell carcinoma morpheiform": 0, "solid cystic basal cell carcinoma": 0,
    "squamous cell carcinoma": 0, "lentigo maligna": 0,
    "malignant melanoma": 0, "melanoma": 0,
    "superficial spreading melanoma ssm": 0, "mycosis fungoides": 0,
    "kaposi sarcoma": 0, "langerhans cell histiocytosis": 0,
    "xeroderma pigmentosum": 0,
    # 1: INFLAMMATORY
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
    # 2: VIRAL / PARASITIC
    "lyme disease": 2, "tick bite": 2, "myiasis": 2,
    "nematode infection": 2, "pediculosis lids": 2, "tungiasis": 2,
    # 3: FUNGAL / INFECTIVE
    "scabies": 3, "folliculitis": 3, "paronychia": 3,
    "granuloma pyogenic": 3, "pyogenic granuloma": 3, "behcets disease": 3,
    # 4: PIGMENTARY
    "acanthosis nigricans": 4, "drug induced pigmentary changes": 4,
    "incontinentia pigmenti": 4, "port wine stain": 4,
    "urticaria pigmentosa": 4, "vitiligo": 4, "porphyria": 4, "telangiectases": 4,
    # 5: BENIGN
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
    # 6: ACNEIFORM
    "acne": 6, "acne vulgaris": 6, "hidradenitis": 6, "rhinophyma": 6, "rosacea": 6,
    # 7: AUTOIMMUNE
    "acquired autoimmune bullous diseaseherpes gestationis": 7,
    "dariers disease": 7, "dermatomyositis": 7, "ehlers danlos syndrome": 7,
    "hailey hailey disease": 7, "ichthyosis vulgaris": 7,
    "lupus erythematosus": 7, "lupus subacute": 7,
    "scleroderma": 7, "scleromyxedema": 7,
    # 8: OTHER
    "acrodermatitis enteropathica": 8, "mucinosis": 8,
    "necrobiosis lipoidica": 8, "sarcoidosis": 8,
}

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Compute device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

FITZPATRICK_NAMES = {
    1: "Type I",
    2: "Type II",
    3: "Type III",
    4: "Type IV",
    5: "Type V",
    6: "Type VI",
}

# ImageNet normalisation used during training
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Colour palette for each category (for plot titles)
CATEGORY_COLOURS = {
    0: "#e74c3c",   # Malignant      — red
    1: "#e67e22",   # Inflammatory   — orange
    2: "#2ecc71",   # Viral/Parasitic — green
    3: "#1abc9c",   # Fungal/Infective — teal
    4: "#9b59b6",   # Pigmentary     — purple
    5: "#3498db",   # Benign         — blue
    6: "#f39c12",   # Acneiform      — amber
    7: "#c0392b",   # Autoimmune     — dark red
    8: "#7f8c8d",   # Other          — grey
}

# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — IMAGE PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def get_transform(image_size: int = 224) -> transforms.Compose:
    """Returns the same validation transform used during training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverses ImageNet normalisation → returns uint8 HWC numpy array.
    Used to overlay heatmaps on the original (denormalised) image.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD ).view(3, 1, 1)
    img  = (tensor.cpu().clone() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — CHECKPOINT LOADER
# ═════════════════════════════════════════════════════════════════════════════

def load_best_model(checkpoint_path: str, num_disease_classes: int = 9) -> SkinDiseaseClassifier:
    """
    Loads the best_model.pt checkpoint produced by train.py.

    Auto-detects the backbone variant (B0/B3/B4…) by reading
    `image_proj.0.weight` shape from the state dict before building the model.
    This prevents size-mismatch errors when the checkpoint was trained with a
    different EfficientNet variant than the B0 default.
    """
    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    epoch  = ckpt.get("epoch", "unknown")
    val_f1 = ckpt.get("val_f1", "N/A")
    log.info(f"  ↳ epoch={epoch}  val_f1={val_f1}")

    # ── Auto-detect backbone from checkpoint state dict ───────────────────────
    # image_proj.0.weight shape: [256, backbone_dim]
    # backbone_dim tells us exactly which EfficientNet variant was used.
    state_dict = ckpt["model_state_dict"]
    proj_weight = state_dict.get("image_proj.0.weight")
    if proj_weight is not None:
        backbone_dim = proj_weight.shape[1]   # e.g. 1536 for B3
        backbone_name = BACKBONE_DIM_TO_NAME.get(backbone_dim, "efficientnet_b0")
        log.info(f"  ↳ detected backbone_dim={backbone_dim} → {backbone_name}")
    else:
        backbone_name = "efficientnet_b0"
        log.warning("  ⚠ could not detect backbone from checkpoint; defaulting to efficientnet_b0")

    # ── Also detect num_disease_classes from the disease head ────────────────
    # disease_head.head.1.weight shape: [num_classes, 256]
    head_weight = state_dict.get("disease_head.head.1.weight")
    if head_weight is not None:
        detected_classes = head_weight.shape[0]
        if detected_classes != num_disease_classes:
            log.warning(
                f"  ⚠ checkpoint has {detected_classes} disease classes, "
                f"but --num_disease_classes={num_disease_classes}. "
                f"Using checkpoint value ({detected_classes})."
            )
            num_disease_classes = detected_classes

    model = build_model(
        num_disease_classes=num_disease_classes,
        num_skin_type_classes=6,
        backbone_name=backbone_name,
    )
    model.load_state_dict(state_dict)
    model.eval()
    log.info("\u2705 Model loaded and set to eval mode.")
    return model


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — GRAD-CAM ENGINE
# ═════════════════════════════════════════════════════════════════════════════

class GradCAM:
    """
    Grad-CAM for EfficientNet-B0 inside SkinDiseaseClassifier.

    Target layer: the last block of the EfficientNet backbone.
    EfficientNet-B0 in timm uses `model.backbone.blocks[-1]` as the deepest
    feature extractor before the global pooling head.

    How it works
    ─────────────
    1. Register a forward hook to capture feature map activations A^k  [C×H×W]
    2. Register a backward hook to capture gradients ∂y_c/∂A^k          [C×H×W]
    3. Weight each channel by its global average gradient:
           α_k = (1/HW) Σ_{i,j} (∂y_c/∂A^k_{ij})
    4. Weighted sum + ReLU:
           L^c = ReLU( Σ_k α_k · A^k )
    5. Normalise and upsample to input resolution (224×224).
    """

    def __init__(self, model: SkinDiseaseClassifier):
        self.model = model

        # Target: last conv block of EfficientNet-B0
        # timm efficientnet_b0 exposes .backbone.blocks[-1]
        self.target_layer = model.backbone.blocks[-1]

        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        # Register hooks
        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        # output shape: [B, C, H, W]
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        # grad_output[0] shape: [B, C, H, W]
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Call this when done to avoid memory leaks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate(
        self,
        image_tensor: torch.Tensor,   # [1, 3, H, W]
        metadata:     torch.Tensor,   # [1, 1]
        class_idx:    Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generates a Grad-CAM heatmap for `class_idx` (default: predicted class).

        Returns:
            heatmap   : float32 np.ndarray [H, W]  values in [0, 1]
            pred_class: predicted class index
            confidence: softmax probability of predicted class
        """
        self.model.eval()
        image_tensor = image_tensor.to(DEVICE).requires_grad_(False)
        metadata     = metadata.to(DEVICE)

        # ── Forward pass ──────────────────────────────────────────────────────
        self.model.zero_grad()
        outputs = self.model(image_tensor, metadata)
        logits  = outputs["disease_logits"]   # [1, 9]

        probs      = F.softmax(logits, dim=1)
        pred_class = int(logits.argmax(dim=1).item())
        confidence = float(probs[0, pred_class].item())

        if class_idx is None:
            class_idx = pred_class

        # ── Backward pass for target class ────────────────────────────────────
        score = logits[0, class_idx]
        score.backward()

        # ── Compute Grad-CAM ──────────────────────────────────────────────────
        # activations : [1, C, H, W]
        # gradients   : [1, C, H, W]
        A = self._activations[0]             # [C, H, W]
        G = self._gradients[0]               # [C, H, W]

        # Global-average-pool the gradients → importance weights α_k
        alpha = G.mean(dim=(1, 2))           # [C]

        # Weighted sum of feature maps
        cam = torch.einsum("c,chw->hw", alpha, A)   # [H, W]
        cam = F.relu(cam)                            # ReLU

        # Normalise to [0, 1]
        cam_min = cam.min()
        cam_max = cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy(), pred_class, confidence


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — HEATMAP OVERLAY UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def overlay_heatmap(
    original_img: np.ndarray,       # uint8 HWC RGB
    heatmap:      np.ndarray,       # float32 HW in [0, 1]
    alpha:        float = 0.45,
) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap on the original image.

    Steps:
      1. Resize heatmap to match image size.
      2. Apply jet colormap (blue=low, red=high attention).
      3. Alpha-blend with original image.

    Returns uint8 HWC RGB numpy array.
    """
    H, W = original_img.shape[:2]

    # Resize heatmap
    heatmap_resized = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_LINEAR)

    # Apply jet colormap
    heatmap_uint8  = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color  = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    heatmap_rgb    = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)       # → RGB

    # Blend
    overlay = (
        (1 - alpha) * original_img.astype(np.float32) +
        alpha       * heatmap_rgb.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return overlay


def make_heatmap_strip(
    image: np.ndarray,      # uint8 HWC
    heatmap: np.ndarray,    # float32 HW
) -> np.ndarray:
    """Creates a 1×3 strip: [original | heatmap | overlay] side-by-side."""
    H, W = image.shape[:2]

    # Pure heatmap (jet coloured)
    h_uint8 = (cv2.resize(heatmap, (W, H)) * 255).astype(np.uint8)
    h_color = cv2.cvtColor(
        cv2.applyColorMap(h_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
    )

    overlay = overlay_heatmap(image, heatmap)

    # Stack side-by-side with thin white separator
    sep = np.ones((H, 4, 3), dtype=np.uint8) * 255
    strip = np.concatenate([image, sep, h_color, sep, overlay], axis=1)
    return strip


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — DATASET SAMPLER
# ═════════════════════════════════════════════════════════════════════════════

def load_csv_and_sample(
    csv_path:           str,
    img_dir:            str,
    samples_per_class:  int = 4,
    seed:               int = 42,
) -> Dict:
    """
    Loads fitzpatrick17k.csv, maps labels → category indices, and
    stratifies samples for XAI.

    Returns a nested dict:
        samples[category_idx][fitzpatrick_type] = [ path, ... ]

    Only includes paths that actually exist in img_dir.
    """
    log.info(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # Normalise label
    df["label_norm"] = df["label"].str.strip().str.lower()

    # Map to 9 categories
    df["category"] = df["label_norm"].map(
        lambda x: LABEL_TO_CATEGORY.get(x, 8)
    )

    # Fitzpatrick type — use fitzpatrick_scale column
    fitz_col = "fitzpatrick_scale" if "fitzpatrick_scale" in df.columns else "fitzpatrick"
    df["fitz"] = pd.to_numeric(df[fitz_col], errors="coerce")

    # Build candidate file paths
    # Images are stored as {md5hash}.jpg in img_dir (primary method)
    # Falls back to URL basename for older dataset versions
    def resolve_path(row) -> Optional[str]:
        # Primary: md5hash-based filename (how download_images.py saves them)
        if "md5hash" in row.index and pd.notna(row["md5hash"]):
            candidate = os.path.join(img_dir, f"{row['md5hash']}.jpg")
            if os.path.isfile(candidate):
                return candidate

        # Fallback: URL basename
        for col in ["url", "image_path", "filename"]:
            if col in row.index and pd.notna(row[col]):
                fname = os.path.basename(str(row[col])).split("?")[0]
                candidate = os.path.join(img_dir, fname)
                if os.path.isfile(candidate):
                    return candidate
        return None

    df["img_path"] = df.apply(resolve_path, axis=1)
    df = df[df["img_path"].notna()].copy()
    log.info(f"  ↳ {len(df)} rows with resolvable image paths")

    # Sample
    rng = random.Random(seed)
    samples: Dict[int, Dict[int, List[str]]] = {c: {} for c in range(NUM_CATEGORIES)}

    for cat in range(NUM_CATEGORIES):
        cat_df = df[df["category"] == cat]
        for fitz in range(1, 7):
            sub = cat_df[cat_df["fitz"] == fitz]["img_path"].tolist()
            if sub:
                chosen = rng.sample(sub, min(samples_per_class, len(sub)))
                samples[cat][fitz] = chosen
            else:
                samples[cat][fitz] = []

        filled = sum(1 for v in samples[cat].values() if v)
        log.info(
            f"  Cat {cat} ({CATEGORY_NAMES[cat]:20s}): "
            f"{filled}/6 skin types with images"
        )

    return samples


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — CORE XAI LOOP
# ═════════════════════════════════════════════════════════════════════════════

def run_xai_for_image(
    grad_cam:     GradCAM,
    img_path:     str,
    transform:    transforms.Compose,
    class_idx:    Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, float]]:
    """
    Loads an image, runs the forward+backward pass, and returns:
        original_rgb  : uint8 HWC
        heatmap       : float32 HW
        pred_class    : int
        confidence    : float

    Returns None on load failure.
    """
    try:
        pil_img = Image.open(img_path).convert("RGB")
    except Exception as exc:
        log.warning(f"Could not load {img_path}: {exc}")
        return None

    tensor   = transform(pil_img).unsqueeze(0)               # [1, 3, 224, 224]
    metadata = torch.zeros(1, 1, dtype=torch.float32)        # placeholder

    try:
        heatmap, pred_class, confidence = grad_cam.generate(
            tensor, metadata, class_idx=class_idx
        )
    except Exception as exc:
        log.warning(f"Grad-CAM failed for {img_path}: {exc}")
        return None

    original_rgb = denormalize(tensor.squeeze(0))
    return original_rgb, heatmap, pred_class, confidence


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — GRID BUILDERS
# ═════════════════════════════════════════════════════════════════════════════

def _annotate_axes(ax, title: str, subtitle: str = "", title_color: str = "white"):
    """Helper: set axis title and turn off ticks."""
    ax.set_title(title, fontsize=7, color=title_color,
                 fontweight="bold", pad=2)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=6, color="#aaaaaa", labelpad=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_per_category_grids(
    grad_cam:         GradCAM,
    samples:          Dict,
    transform:        transforms.Compose,
    output_dir:       Path,
    samples_per_type: int = 4,
) -> None:
    """
    For each disease category, saves a grid:
        rows = Fitzpatrick types (up to 6)
        cols = sample images (original | heatmap | overlay)

    Output: output_dir/per_category/cat_{N}_{name}.png
    """
    out_dir = output_dir / "per_category"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cat_idx in range(NUM_CATEGORIES):
        cat_name   = CATEGORY_NAMES[cat_idx]
        cat_colour = CATEGORY_COLOURS[cat_idx]
        cat_samples = samples[cat_idx]   # {fitz: [paths]}

        # Collect rows: one row per fitz type that has images
        rows = []
        row_labels = []
        for fitz in range(1, 7):
            paths = cat_samples.get(fitz, [])
            if not paths:
                continue
            for p in paths[:samples_per_type]:
                result = run_xai_for_image(grad_cam, p, transform, class_idx=cat_idx)
                if result is None:
                    continue
                orig, heatmap, pred, conf = result
                strip = make_heatmap_strip(orig, heatmap)
                rows.append((strip, pred, conf))
                row_labels.append(FITZPATRICK_NAMES[fitz])

        if not rows:
            log.warning(f"Category {cat_idx} ({cat_name}): no images found, skipping.")
            continue

        # Build figure
        n_rows  = len(rows)
        fig_w   = 10
        fig_h   = n_rows * 1.8 + 1.0
        fig     = plt.figure(figsize=(fig_w, fig_h), facecolor="#1a1a2e")

        # Title banner
        fig.suptitle(
            f"Grad-CAM — Category {cat_idx}: {cat_name}",
            fontsize=13, fontweight="bold",
            color=cat_colour, y=0.98,
        )

        gs = gridspec.GridSpec(
            n_rows, 1,
            figure=fig,
            top=0.94, bottom=0.04,
            left=0.02, right=0.98,
            hspace=0.08,
        )

        for row_i, ((strip, pred, conf), label) in enumerate(zip(rows, row_labels)):
            ax = fig.add_subplot(gs[row_i, 0])
            ax.imshow(strip)
            subtitle = (
                f"Fitzpatrick {label}  |  "
                f"pred={CATEGORY_NAMES.get(pred, pred)}  |  "
                f"conf={conf:.2%}"
            )
            _annotate_axes(ax, subtitle, title_color="#dddddd")

        legend_elements = [
            Patch(facecolor="#0000ff", label="Low attention"),
            Patch(facecolor="#00ff00", label="Medium"),
            Patch(facecolor="#ff0000", label="High attention"),
        ]
        fig.legend(
            handles=legend_elements,
            loc="lower right", ncol=3,
            fontsize=7,
            facecolor="#2a2a4e", edgecolor="none",
            labelcolor="white",
        )

        fname = out_dir / f"cat_{cat_idx:02d}_{cat_name.replace('/', '_').replace(' ', '_')}.png"
        fig.savefig(fname, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
        plt.close(fig)
        log.info(f"  Saved → {fname}")


def save_per_skin_type_grids(
    grad_cam:         GradCAM,
    samples:          Dict,
    transform:        transforms.Compose,
    output_dir:       Path,
    images_per_cat:   int = 2,
) -> None:
    """
    For each Fitzpatrick skin type, saves a grid:
        rows = disease categories (up to 9)
        cols = [original | heatmap | overlay] per sample

    Output: output_dir/per_skin_type/fitz_type_{N}.png
    """
    out_dir = output_dir / "per_skin_type"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fitz in range(1, 7):
        fitz_name = FITZPATRICK_NAMES[fitz]
        rows      = []
        row_labels = []

        for cat_idx in range(NUM_CATEGORIES):
            paths = samples[cat_idx].get(fitz, [])
            if not paths:
                continue
            for p in paths[:images_per_cat]:
                result = run_xai_for_image(grad_cam, p, transform, class_idx=cat_idx)
                if result is None:
                    continue
                orig, heatmap, pred, conf = result
                strip = make_heatmap_strip(orig, heatmap)
                rows.append((strip, pred, conf))
                row_labels.append(CATEGORY_NAMES[cat_idx])

        if not rows:
            log.warning(f"Fitzpatrick {fitz_name}: no images found, skipping.")
            continue

        n_rows  = len(rows)
        fig_h   = n_rows * 1.8 + 1.0
        fig     = plt.figure(figsize=(10, fig_h), facecolor="#1a1a2e")

        fig.suptitle(
            f"Grad-CAM — Fitzpatrick {fitz_name}  (fairness audit)",
            fontsize=13, fontweight="bold",
            color="#7ec8e3", y=0.98,
        )

        gs = gridspec.GridSpec(
            n_rows, 1,
            figure=fig,
            top=0.94, bottom=0.04,
            left=0.02, right=0.98,
            hspace=0.08,
        )

        for row_i, ((strip, pred, conf), label) in enumerate(zip(rows, row_labels)):
            ax = fig.add_subplot(gs[row_i, 0])
            ax.imshow(strip)
            subtitle = (
                f"{label}  |  "
                f"pred={CATEGORY_NAMES.get(pred, pred)}  |  "
                f"conf={conf:.2%}"
            )
            _annotate_axes(ax, subtitle, title_color="#dddddd")

        fname = out_dir / f"fitz_type_{fitz}.png"
        fig.savefig(fname, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
        plt.close(fig)
        log.info(f"  Saved → {fname}")


def save_summary_grid(
    grad_cam:  GradCAM,
    samples:   Dict,
    transform: transforms.Compose,
    output_dir: Path,
) -> None:
    """
    Saves a 9×6 thumbnail summary grid:
        rows    = 9 disease categories
        columns = 6 Fitzpatrick skin types
        each cell = heatmap overlay thumbnail (224×224)

    This is the key visual for the fairness audit report.

    Patterns to look for:
      • Uniform heatmap focus across all 6 skin types → good fairness
      • Heatmap drifting to background in Type V/VI   → bias signal
      • Empty cells                                   → training data gap
    """
    log.info("Generating 9×6 summary grid …")
    n_cats  = NUM_CATEGORIES
    n_fitz  = 6
    cell_sz = 112    # pixels per cell in the final grid

    # Create canvas [n_cats × n_fitz]
    canvas_h = n_cats * cell_sz
    canvas_w = n_fitz * cell_sz
    canvas   = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 30  # dark bg

    conf_matrix = np.full((n_cats, n_fitz), np.nan)

    for cat_idx in range(n_cats):
        for fitz in range(1, 7):
            fitz_i = fitz - 1
            paths  = samples[cat_idx].get(fitz, [])
            if not paths:
                # Draw "no data" placeholder
                y0 = cat_idx * cell_sz
                x0 = fitz_i  * cell_sz
                cv2.rectangle(
                    canvas,
                    (x0 + 2, y0 + 2),
                    (x0 + cell_sz - 3, y0 + cell_sz - 3),
                    (50, 50, 50), -1,
                )
                cv2.putText(
                    canvas, "N/A",
                    (x0 + cell_sz // 2 - 12, y0 + cell_sz // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1,
                )
                continue

            result = run_xai_for_image(
                grad_cam, paths[0], transform, class_idx=cat_idx
            )
            if result is None:
                continue

            orig, heatmap, pred, conf = result
            conf_matrix[cat_idx, fitz_i] = conf

            overlay = overlay_heatmap(orig, heatmap, alpha=0.5)
            thumb   = cv2.resize(overlay, (cell_sz, cell_sz))

            # Border colour: green if correct pred, orange otherwise
            border_col = (0, 220, 80) if pred == cat_idx else (255, 165, 0)
            cv2.rectangle(thumb, (0, 0), (cell_sz - 1, cell_sz - 1), border_col, 2)

            # Confidence text
            cv2.putText(
                thumb, f"{conf:.0%}",
                (4, cell_sz - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA,
            )

            y0 = cat_idx * cell_sz
            x0 = fitz_i  * cell_sz
            canvas[y0:y0 + cell_sz, x0:x0 + cell_sz] = thumb

    # ── Matplotlib figure with row/col labels ────────────────────────────────
    label_pad_y   = 0.9   # inches for row labels
    label_pad_x   = 0.05  # fractional
    fig_w_in  = n_fitz  * cell_sz / 96 + label_pad_y
    fig_h_in  = n_cats  * cell_sz / 96 + 0.8

    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), facecolor="#0d0d1a")
    ax.set_facecolor("#0d0d1a")

    ax.imshow(canvas)
    ax.set_xticks(np.arange(n_fitz) * cell_sz + cell_sz // 2)
    ax.set_xticklabels(
        [FITZPATRICK_NAMES[f] for f in range(1, 7)],
        fontsize=8, color="#aaddff", fontweight="bold",
    )
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    ax.set_yticks(np.arange(n_cats) * cell_sz + cell_sz // 2)
    ax.set_yticklabels(
        [CATEGORY_NAMES[c] for c in range(n_cats)],
        fontsize=7.5, color="#ffddaa",
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Grid lines between cells
    for i in range(1, n_fitz):
        ax.axvline(x=i * cell_sz - 0.5, color="#1a1a2e", lw=1)
    for i in range(1, n_cats):
        ax.axhline(y=i * cell_sz - 0.5, color="#1a1a2e", lw=1)

    fig.suptitle(
        "Grad-CAM Summary Grid — 9 Disease Categories × 6 Fitzpatrick Skin Types",
        fontsize=11, fontweight="bold",
        color="#ffffff", y=0.97,
    )
    fig.text(
        0.5, 0.004,
        "Green border = correct prediction   |   Orange border = misprediction   "
        "|   % = model confidence",
        ha="center", fontsize=7, color="#888888",
    )

    legend_elements = [
        Patch(facecolor="#0000aa80", label="Low attention (blue)"),
        Patch(facecolor="#00aa0080", label="Medium (green)"),
        Patch(facecolor="#aa000080", label="High attention (red)"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper right", bbox_to_anchor=(1.0, -0.01),
        ncol=3, fontsize=6.5,
        facecolor="#1a1a2e", edgecolor="none",
        labelcolor="white",
    )

    fname = output_dir / "summary_grid.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
    plt.close(fig)
    log.info(f"✅ Summary grid saved → {fname}")

    # Also log the confidence matrix
    log.info("\n── Confidence matrix (mean confidence per cell) ──")
    header = "         " + "  ".join(f"{FITZPATRICK_NAMES[f]:>7}" for f in range(1, 7))
    log.info(header)
    for cat_idx in range(n_cats):
        row_vals = "  ".join(
            f"{conf_matrix[cat_idx, f]:>7.1%}" if not np.isnan(conf_matrix[cat_idx, f])
            else "     N/A"
            for f in range(n_fitz)
        )
        log.info(f"  {CATEGORY_NAMES[cat_idx]:20s}: {row_vals}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — ATTENTION WEIGHT LOGGER
# ═════════════════════════════════════════════════════════════════════════════

def log_attention_weights(
    model:     SkinDiseaseClassifier,
    samples:   Dict,
    transform: transforms.Compose,
    output_dir: Path,
) -> None:
    """
    Logs and plots the cross-attention weight from CrossAttentionFusion
    for each (category × skin type) cell.

    The weight β ∈ (0, 1) measures how much the model relies on metadata
    vs. image features. With placeholder-zero metadata, β ≈ 0.5 (neutral).
    When you add real metadata, interesting patterns will emerge here.
    """
    results = {}   # (cat, fitz) → β

    for cat_idx in range(NUM_CATEGORIES):
        for fitz in range(1, 7):
            paths = samples[cat_idx].get(fitz, [])
            if not paths:
                continue

            try:
                pil = Image.open(paths[0]).convert("RGB")
            except Exception:
                continue

            tensor   = transform(pil).unsqueeze(0).to(DEVICE)
            metadata = torch.zeros(1, 1, dtype=torch.float32).to(DEVICE)

            model.eval()
            with torch.no_grad():
                bb    = model.backbone(tensor)
                im    = model.image_proj(bb)
                meta  = model.metadata_encoder(metadata)
                beta  = model.cross_attention.get_attention_weight(im, meta)
                beta_val = float(beta.squeeze().item())

            results[(cat_idx, fitz)] = beta_val

    if not results:
        log.warning("No attention weights collected.")
        return

    # ── Heatmap figure ────────────────────────────────────────────────────────
    matrix = np.full((NUM_CATEGORIES, 6), np.nan)
    for (cat, fitz), val in results.items():
        matrix[cat, fitz - 1] = val

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    im_obj = ax.imshow(matrix, cmap="magma", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im_obj, ax=ax, label="Attention weight β", fraction=0.03)

    ax.set_xticks(range(6))
    ax.set_xticklabels([FITZPATRICK_NAMES[f] for f in range(1, 7)],
                       color="white", fontsize=9)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    ax.set_yticks(range(NUM_CATEGORIES))
    ax.set_yticklabels([CATEGORY_NAMES[c] for c in range(NUM_CATEGORIES)],
                       color="white", fontsize=8)

    ax.set_title(
        "Cross-Attention Weight β per (Disease Category × Skin Type)\n"
        "β → 1: high metadata influence  |  β → 0: low metadata influence",
        color="white", fontsize=9, pad=10,
    )

    for (cat, fitz), val in results.items():
        ax.text(
            fitz - 1, cat, f"{val:.2f}",
            ha="center", va="center",
            fontsize=7, color="white" if val < 0.7 else "black",
        )

    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    fname = output_dir / "attention_weights.png"
    fig.savefig(fname, dpi=130, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    log.info(f"✅ Attention weight map saved → {fname}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 3 XAI — Grad-CAM heatmaps for skin disease classifier"
    )
    p.add_argument(
        "--checkpoint",
        default="best_model.pt",
        help="Path to best_model.pt checkpoint (default: ./best_model.pt)",
    )
    p.add_argument(
        "--csv",
        default="/content/data/New folder/fitzpatrick17k.csv",
        help="Path to fitzpatrick17k.csv",
    )
    p.add_argument(
        "--img_dir",
        default="/content/data/New folder/background removed",
        help="Directory containing skin disease images",
    )
    p.add_argument(
        "--output_dir",
        default="xai_outputs",
        help="Where to save heatmap outputs",
    )
    p.add_argument(
        "--samples_per_class",
        type=int,
        default=4,
        help="Max image samples per (category × skin_type) cell",
    )
    p.add_argument(
        "--num_disease_classes",
        type=int,
        default=9,
        help="Number of disease output classes (9 after category patch)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling",
    )
    p.add_argument(
        "--skip_per_category",
        action="store_true",
        help="Skip per-category detailed grids (saves time)",
    )
    p.add_argument(
        "--skip_per_skin_type",
        action="store_true",
        help="Skip per-skin-type detailed grids (saves time)",
    )
    p.add_argument(
        "--skip_attention",
        action="store_true",
        help="Skip cross-attention weight plot",
    )
    return p.parse_args()


def main():
    args = parse_args()

    log.info("=" * 60)
    log.info("  PHASE 3 — XAI (Grad-CAM)")
    log.info("=" * 60)
    log.info(f"  checkpoint   : {args.checkpoint}")
    log.info(f"  csv          : {args.csv}")
    log.info(f"  img_dir      : {args.img_dir}")
    log.info(f"  output_dir   : {args.output_dir}")
    log.info(f"  samples/class: {args.samples_per_class}")
    log.info("=" * 60)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load model ─────────────────────────────────────────────────────────
    model = load_best_model(
        args.checkpoint,
        num_disease_classes=args.num_disease_classes,
    )

    # ── 2. Load and sample dataset ────────────────────────────────────────────
    transform = get_transform(image_size=224)

    samples = load_csv_and_sample(
        csv_path=args.csv,
        img_dir=args.img_dir,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    # ── 3. Initialise Grad-CAM hook ───────────────────────────────────────────
    grad_cam = GradCAM(model)

    try:
        # ── 4. Per-category grids ─────────────────────────────────────────────
        if not args.skip_per_category:
            log.info("\n── Generating per-category Grad-CAM grids ──")
            save_per_category_grids(
                grad_cam, samples, transform, output_dir,
                samples_per_type=args.samples_per_class,
            )

        # ── 5. Per-skin-type grids ────────────────────────────────────────────
        if not args.skip_per_skin_type:
            log.info("\n── Generating per-skin-type Grad-CAM grids ──")
            save_per_skin_type_grids(
                grad_cam, samples, transform, output_dir,
                images_per_cat=min(2, args.samples_per_class),
            )

        # ── 6. Summary 9×6 grid ───────────────────────────────────────────────
        log.info("\n── Generating 9×6 summary grid ──")
        save_summary_grid(grad_cam, samples, transform, output_dir)

    finally:
        # Always remove hooks even if an exception occurs
        grad_cam.remove_hooks()

    # ── 7. Cross-attention weight heatmap ─────────────────────────────────────
    if not args.skip_attention:
        log.info("\n── Generating cross-attention weight map ──")
        log_attention_weights(model, samples, transform, output_dir)

    log.info("\n" + "=" * 60)
    log.info("  ✅  XAI complete.")
    log.info(f"  Outputs saved to: {output_dir.resolve()}")
    log.info(f"  Files generated:")
    for f in sorted(output_dir.rglob("*.png")):
        log.info(f"    {f.relative_to(output_dir)}")
    log.info("=" * 60)
    log.info("\nNext step → Phase 4: fairness_audit.py")
    log.info("  Use the per_skin_type/ grids as visual evidence.")
    log.info("  Use the summary_grid.png in the audit report.")


if __name__ == "__main__":
    main()
