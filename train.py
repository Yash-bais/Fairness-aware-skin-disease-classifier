"""
train.py — Phase 2: Training Loop
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

What this file does
────────────────────────────────────────────────────────────────────
1. Focal Loss — replaces standard CrossEntropy.
   Penalises confident correct predictions less, forcing the model to
   focus on hard / rare samples (minority skin types + rare diseases).

2. Multi-Task Loss — combines two objectives:
       L_total = L_disease + λ * L_skin_type
   The skin-type auxiliary task forces the model to explicitly learn
   skin-tone representations, which improves fairness generalisation.

3. Per-Fitzpatrick-Type Validation Metrics — beyond global accuracy,
   we compute F1 per skin type at every epoch so we can detect if the
   model is learning well on Type VI but degrading on Type I (or vice
   versa). This is the core fairness audit loop.

4. Checkpointing — saves best model by validation F1 (macro), not
   accuracy, because accuracy is misleading on imbalanced datasets.

5. Warm-up + Cosine LR schedule — backbone is frozen for the first
   WARMUP_EPOCHS so only the fusion + heads learn initially. Then the
   backbone unfreezes for full fine-tuning with cosine decay.

Usage
──────
Colab:    !python train.py
Local:    python train.py --epochs 2 --batch_size 4 --small_test
"""

import os
import logging
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score, classification_report

from dataset import build_dataloaders, NUM_SKIN_TYPES
from model import build_model, SkinDiseaseClassifier

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Compute device: {DEVICE}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — FOCAL LOSS
# ═════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss — Lin et al., 2017 (RetinaNet).

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    Why Focal Loss instead of CrossEntropy?
    ────────────────────────────────────────
    Standard CrossEntropy treats every sample equally. In Fitzpatrick 17k:
      • Type II has 4808 samples, Type VI has 635 — 7.5× imbalance.
      • Some diseases appear <10 times; others appear 600+ times.
    CrossEntropy lets the model coast on easy majority-class samples and
    accumulate high loss on hard minority samples — which it then ignores
    because the gradient signal is overwhelmed by the easy cases.

    Focal Loss DOWN-WEIGHTS easy, well-classified examples via the
    (1-p_t)^γ modulating factor:
      • γ=0  →  standard CrossEntropy (no focusing)
      • γ=2  →  standard default; easy examples (p_t=0.9) get weight 0.01
      • γ=5  →  extreme focus; only near-impossible examples drive learning

    α is a per-class weighting factor (optional). We let the
    WeightedRandomSampler handle demographic balance and use α=1 here.

    Args:
        gamma     : focusing parameter (2.0 is standard)
        alpha     : scalar weighting (1.0 = no weighting)
        reduction : 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma:     float = 2.0,
        alpha:     float = 1.0,
        reduction: str   = "mean",
    ):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : [B, C]  raw (un-softmaxed) class scores
        targets : [B]     integer class labels
        """
        # Standard CE loss per sample
        ce_loss = nn.functional.cross_entropy(logits, targets, reduction="none")  # [B]

        # p_t: probability assigned to the correct class
        p_t = torch.exp(-ce_loss)  # [B]

        # Focal modulation
        focal_loss = self.alpha * (1.0 - p_t) ** self.gamma * ce_loss  # [B]

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss  # "none"


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — METRIC UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

FITZ_IDX_TO_NAME = {0: "Type I", 1: "Type II", 2: "Type III",
                    3: "Type IV", 4: "Type V",  5: "Type VI"}


def compute_per_skin_type_f1(
    all_disease_preds:  np.ndarray,   # [N] predicted disease class
    all_disease_labels: np.ndarray,   # [N] true disease class
    all_skin_labels:    np.ndarray,   # [N] true skin type index 0–5
) -> Dict[str, float]:
    """
    Computes macro F1 for disease classification broken down by Fitzpatrick type.

    This is the fairness audit metric — if Type VI F1 is dramatically lower
    than Type I F1, the model is failing on dark skin despite high global accuracy.

    Returns dict: {"Type I": f1, "Type II": f1, ..., "Type VI": f1, "global": f1}
    """
    results = {}
    for idx in range(NUM_SKIN_TYPES):
        mask = all_skin_labels == idx
        if mask.sum() == 0:
            results[FITZ_IDX_TO_NAME[idx]] = float("nan")
            continue
        f1 = f1_score(
            all_disease_labels[mask],
            all_disease_preds[mask],
            average="macro",
            zero_division=0,
        )
        results[FITZ_IDX_TO_NAME[idx]] = round(f1, 4)

    results["global"] = round(
        f1_score(all_disease_labels, all_disease_preds,
                 average="macro", zero_division=0), 4
    )
    return results


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — ONE EPOCH: TRAIN
# ═════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model:            SkinDiseaseClassifier,
    loader:           torch.utils.data.DataLoader,
    disease_criterion: FocalLoss,
    skin_criterion:    FocalLoss,
    optimizer:         torch.optim.Optimizer,
    aux_lambda:        float = 0.3,
) -> Dict[str, float]:
    """
    Single training epoch.

    Combined loss:
        L_total = L_disease  +  aux_lambda * L_skin_type

    aux_lambda = 0.3 means the skin-type auxiliary task contributes 30%
    of the gradient signal. This is enough to force the backbone to learn
    skin-tone representations without overpowering the primary disease task.

    Returns dict of training metrics for this epoch.
    """
    model.train()

    total_loss         = 0.0
    total_disease_loss = 0.0
    total_skin_loss    = 0.0
    total_acc          = 0.0
    n_batches          = 0

    for batch in loader:
        images      = batch["image"].to(DEVICE)            # [B, 3, 224, 224]
        metadata    = batch["metadata"].to(DEVICE)         # [B, 1]
        disease_lbl = batch["disease_label"].to(DEVICE)    # [B]
        skin_lbl    = batch["skin_type_label"].to(DEVICE)  # [B]

        optimizer.zero_grad()

        outputs = model(images, metadata)

        # Primary task loss — disease classification
        l_disease = disease_criterion(outputs["disease_logits"], disease_lbl)

        # Auxiliary task loss — skin type prediction
        l_skin = skin_criterion(outputs["skin_type_logits"], skin_lbl)

        # Combined multi-task loss
        loss = l_disease + aux_lambda * l_skin
        loss.backward()

        # Gradient clipping — prevents exploding gradients on rare classes
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss         += loss.item()
        total_disease_loss += l_disease.item()
        total_skin_loss    += l_skin.item()
        total_acc          += accuracy(outputs["disease_logits"], disease_lbl)
        n_batches          += 1

    return {
        "loss"        : total_loss         / n_batches,
        "disease_loss": total_disease_loss / n_batches,
        "skin_loss"   : total_skin_loss    / n_batches,
        "accuracy"    : total_acc          / n_batches,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — ONE EPOCH: VALIDATE
# ═════════════════════════════════════════════════════════════════════════════

def validate(
    model:             SkinDiseaseClassifier,
    loader:            torch.utils.data.DataLoader,
    disease_criterion: FocalLoss,
    skin_criterion:    FocalLoss,
    aux_lambda:        float = 0.3,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Full validation pass.

    Returns:
        scalar_metrics  : loss, accuracy, global F1
        per_type_f1     : per-Fitzpatrick-type macro F1 — the fairness audit
    """
    model.eval()

    total_loss  = 0.0
    total_acc   = 0.0
    n_batches   = 0

    all_disease_preds  = []
    all_disease_labels = []
    all_skin_labels    = []

    with torch.no_grad():
        for batch in loader:
            images      = batch["image"].to(DEVICE)
            metadata    = batch["metadata"].to(DEVICE)
            disease_lbl = batch["disease_label"].to(DEVICE)
            skin_lbl    = batch["skin_type_label"].to(DEVICE)

            outputs = model(images, metadata)

            l_disease = disease_criterion(outputs["disease_logits"], disease_lbl)
            l_skin    = skin_criterion(outputs["skin_type_logits"],  skin_lbl)
            loss      = l_disease + aux_lambda * l_skin

            total_loss += loss.item()
            total_acc  += accuracy(outputs["disease_logits"], disease_lbl)
            n_batches  += 1

            preds = outputs["disease_logits"].argmax(dim=1).cpu().numpy()
            all_disease_preds.append(preds)
            all_disease_labels.append(disease_lbl.cpu().numpy())
            all_skin_labels.append(skin_lbl.cpu().numpy())

    all_disease_preds  = np.concatenate(all_disease_preds)
    all_disease_labels = np.concatenate(all_disease_labels)
    all_skin_labels    = np.concatenate(all_skin_labels)

    per_type_f1 = compute_per_skin_type_f1(
        all_disease_preds, all_disease_labels, all_skin_labels
    )

    scalar_metrics = {
        "loss"    : total_loss / n_batches,
        "accuracy": total_acc  / n_batches,
        "f1_macro": per_type_f1["global"],
    }
    return scalar_metrics, per_type_f1


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — MAIN TRAINING LOOP
# ═════════════════════════════════════════════════════════════════════════════

def train(
    # ── Paths ────────────────────────────────────────────────────────────────
    csv_path:       str   = "/content/data/New folder/fitzpatrick17k.csv",
    img_dir:        str   = "/content/data/New folder/background removed",
    checkpoint_dir: str   = "/content/drive/MyDrive/skin_project/checkpoints",
    # ── Training hyperparameters ─────────────────────────────────────────────
    epochs:         int   = 20,
    batch_size:     int   = 32,
    num_workers:    int   = 4,
    lr:             float = 3e-4,
    weight_decay:   float = 1e-4,
    aux_lambda:     float = 0.3,      # skin-type loss weight
    focal_gamma:    float = 2.0,      # focal loss focusing parameter
    warmup_epochs:  int   = 3,        # epochs with backbone frozen
    # ── Fold ─────────────────────────────────────────────────────────────────
    fold:           int   = 0,
    n_splits:       int   = 5,
    # ── Misc ─────────────────────────────────────────────────────────────────
    small_test_mode: bool = False,
):
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("  TRAINING CONFIGURATION")
    log.info("=" * 60)
    log.info(f"  device         : {DEVICE}")
    log.info(f"  epochs         : {epochs}  (warm-up: {warmup_epochs})")
    log.info(f"  batch_size     : {batch_size}")
    log.info(f"  lr             : {lr}")
    log.info(f"  aux_lambda     : {aux_lambda}  (skin-type loss weight)")
    log.info(f"  focal_gamma    : {focal_gamma}")
    log.info(f"  fold           : {fold}/{n_splits}")
    log.info(f"  small_test_mode: {small_test_mode}")
    log.info("=" * 60)

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader, val_loader, train_ds, _ = build_dataloaders(
        csv_path=csv_path,
        img_dir=img_dir,
        fold=fold,
        n_splits=n_splits,
        batch_size=batch_size,
        num_workers=num_workers,
        small_test_mode=small_test_mode,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(
        num_disease_classes=train_ds.num_disease_classes,
        num_skin_type_classes=NUM_SKIN_TYPES,
        freeze_backbone=True,   # start frozen; unfreeze after warm-up
    )

    # ── Loss functions ────────────────────────────────────────────────────────
    disease_criterion = FocalLoss(gamma=focal_gamma)
    skin_criterion    = FocalLoss(gamma=focal_gamma)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    # Only optimise trainable params (backbone frozen during warm-up)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    # ── LR scheduler — cosine decay over all epochs after warm-up ─────────────
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=1e-6,
    )

    # ── Training state ────────────────────────────────────────────────────────
    best_f1           = 0.0
    best_epoch        = 0
    history           = defaultdict(list)

    log.info(f"\nStarting training — {len(train_loader)} train batches, "
             f"{len(val_loader)} val batches per epoch\n")

    for epoch in range(1, epochs + 1):

        # ── Warm-up phase: unfreeze backbone after warmup_epochs ─────────────
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            # Re-create optimiser so backbone params are included
            optimizer = optim.AdamW(
                model.parameters(), lr=lr / 10,   # lower LR for backbone
                weight_decay=weight_decay,
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=epochs - warmup_epochs,
                eta_min=1e-6,
            )
            log.info(f"Epoch {epoch}: Backbone UNFROZEN — full fine-tuning begins.")

        # ── Train ─────────────────────────────────────────────────────────────
        train_metrics = train_one_epoch(
            model, train_loader, disease_criterion,
            skin_criterion, optimizer, aux_lambda,
        )

        # ── Validate ──────────────────────────────────────────────────────────
        val_metrics, per_type_f1 = validate(
            model, val_loader, disease_criterion,
            skin_criterion, aux_lambda,
        )

        if epoch > warmup_epochs:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        # ── Log epoch summary ─────────────────────────────────────────────────
        log.info(
            f"Epoch {epoch:>3}/{epochs} | "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1_macro']:.4f}"
        )

        # ── Fairness audit — per skin type F1 ────────────────────────────────
        log.info("  Fairness breakdown (macro F1 per skin type):")
        for ftype, f1 in per_type_f1.items():
            if ftype == "global":
                continue
            flag = "  ⚠️ " if isinstance(f1, float) and f1 < 0.3 else "     "
            log.info(f"    {flag}{ftype}: {f1:.4f}")

        # ── History ──────────────────────────────────────────────────────────
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_macro"])
        for ftype, f1 in per_type_f1.items():
            history[f"f1_{ftype}"].append(f1)

        # ── Checkpoint: save best model by val F1 (not accuracy) ─────────────
        if val_metrics["f1_macro"] > best_f1:
            best_f1    = val_metrics["f1_macro"]
            best_epoch = epoch
            ckpt_path  = Path(checkpoint_dir) / "best_model.pt"
            torch.save({
                "epoch"              : epoch,
                "model_state_dict"   : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1"             : best_f1,
                "val_acc"            : val_metrics["accuracy"],
                "per_type_f1"        : per_type_f1,
                "disease_classes"    : list(train_ds.disease_encoder.classes_),
            }, ckpt_path)
            log.info(f"  ✅ New best model saved → {ckpt_path}  (f1={best_f1:.4f})")

        # ── Always save latest checkpoint (for resume) ────────────────────────
        torch.save({
            "epoch"              : epoch,
            "model_state_dict"   : model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history"            : dict(history),
        }, Path(checkpoint_dir) / "latest_checkpoint.pt")

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  TRAINING COMPLETE")
    log.info("=" * 60)
    log.info(f"  Best val F1 (macro) : {best_f1:.4f}  @ epoch {best_epoch}")
    log.info(f"  Checkpoint saved to : {checkpoint_dir}/best_model.pt")
    log.info("=" * 60)

    return model, dict(history)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — CHECKPOINT LOADER (for inference / resuming)
# ═════════════════════════════════════════════════════════════════════════════

def load_checkpoint(
    checkpoint_path: str,
    num_disease_classes: int = 114,
) -> SkinDiseaseClassifier:
    """
    Load a saved model checkpoint for inference or continued training.

    Usage:
        model = load_checkpoint("/content/drive/MyDrive/skin_project/checkpoints/best_model.pt")
        model.eval()
    """
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model = build_model(num_disease_classes=num_disease_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    log.info(
        f"Loaded checkpoint from epoch {ckpt['epoch']} | "
        f"val_f1={ckpt.get('val_f1', 'N/A')}"
    )
    return model


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SkinDiseaseClassifier")

    # Paths
    parser.add_argument("--csv",      default="/content/data/New folder/fitzpatrick17k.csv")
    parser.add_argument("--img_dir",  default="/content/data/New folder/background removed")
    parser.add_argument("--ckpt_dir", default="/content/drive/MyDrive/skin_project/checkpoints")

    # Hyperparameters
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch_size",   type=int,   default=32)
    parser.add_argument("--num_workers",  type=int,   default=4)
    parser.add_argument("--lr",           type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--aux_lambda",   type=float, default=0.3)
    parser.add_argument("--focal_gamma",  type=float, default=2.0)
    parser.add_argument("--warmup_epochs",type=int,   default=3)

    # Fold
    parser.add_argument("--fold",     type=int, default=0)
    parser.add_argument("--n_splits", type=int, default=5)

    # Local testing
    parser.add_argument("--small_test", action="store_true",
                        help="100 samples, batch=4, 2 epochs — safe for local CPU")
    args = parser.parse_args()

    # Override for local safety
    if args.small_test:
        args.epochs     = 2
        args.batch_size = 4
        args.num_workers = 0
        log.warning("small_test mode: epochs=2, batch=4, num_workers=0")

    train(
        csv_path=args.csv,
        img_dir=args.img_dir,
        checkpoint_dir=args.ckpt_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        aux_lambda=args.aux_lambda,
        focal_gamma=args.focal_gamma,
        warmup_epochs=args.warmup_epochs,
        fold=args.fold,
        n_splits=args.n_splits,
        small_test_mode=args.small_test,
    )
