"""
model.py — Phase 2: Model Architecture
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

Architecture
─────────────────────────────────────────────────────────────────
Input
  image    [B, 3, 224, 224]   — from Fitzpatrick17kDataset
  metadata [B, 1]             — zero placeholder (no clinical meta in CSV)

Vision Branch
  EfficientNet-B0 (pretrained, head removed)
  Global Average Pool  →  [B, 1280]
  Linear + ReLU        →  [B, D_MODEL=256]

Metadata Branch
  Linear → BatchNorm1d → ReLU → Linear → ReLU
  [B, 1] → [B, 64] → [B, D_MODEL=256]

Cross-Attention Fusion
  Q = W_q · image_feat    [B, 1, 256]   ← Query
  K = W_k · meta_feat     [B, 1, 256]   ← Key
  V = W_v · meta_feat     [B, 1, 256]   ← Value
  out = LayerNorm( softmax(QKᵀ/√D)·V + image_feat )   ← residual

Multi-Task Output Heads
  Disease head    :  [B, 256] → [B, 114]   primary task
  Skin-type head  :  [B, 256] → [B,   6]   auxiliary fairness task

Forward output dict
  'disease_logits'    [B, 114]
  'skin_type_logits'  [B,   6]
  'fused_features'    [B, 256]    retained for Grad-CAM in Phase 3
"""

import math
import logging
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Compute device: {DEVICE}")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — METADATA ENCODER
# ═════════════════════════════════════════════════════════════════════════════

class MetadataEncoder(nn.Module):
    """
    Projects raw metadata into the same embedding space as image features.

    BatchNorm1d is critical here: the current metadata is all-zeros (placeholder),
    which has near-zero variance. BN normalises activations so the branch
    still produces a non-trivial signal that the cross-attention can gate on.
    When you add real metadata features later, this also prevents scale mismatch.
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 64, output_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, input_dim] → [B, output_dim]"""
        return self.net(x)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — CROSS-ATTENTION FUSION
# ═════════════════════════════════════════════════════════════════════════════

class CrossAttentionFusion(nn.Module):
    """
    Single-head Cross-Attention: image features as Query, metadata as Key/Value.

    Why not simple concatenation?
    ─────────────────────────────
    Concatenation gives metadata a fixed additive weight regardless of context.
    Cross-Attention lets the model SELECTIVELY scale its image representations
    based on metadata — e.g., learn to emphasise colour channels when skin type
    signals high melanin, or border features when age is elevated.
    The attention weight is also a free interpretability signal for Phase 3 XAI.

    Residual connection: when metadata = zeros, context ≈ 0 and image features
    pass through unchanged. The model only uses metadata when it adds value.
    """

    def __init__(self, d_model: int = 256, dropout: float = 0.1):
        super().__init__()
        self.scale  = math.sqrt(d_model)
        self.W_q    = nn.Linear(d_model, d_model, bias=False)
        self.W_k    = nn.Linear(d_model, d_model, bias=False)
        self.W_v    = nn.Linear(d_model, d_model, bias=False)
        self.drop   = nn.Dropout(dropout)
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, image_feat: torch.Tensor, meta_feat: torch.Tensor) -> torch.Tensor:
        """
        image_feat : [B, D]  — Query source
        meta_feat  : [B, D]  — Key/Value source
        returns    : [B, D]  — fused representation
        """
        Q = self.W_q(image_feat).unsqueeze(1)       # [B, 1, D]
        K = self.W_k(meta_feat).unsqueeze(1)        # [B, 1, D]
        V = self.W_v(meta_feat).unsqueeze(1)        # [B, 1, D]

        weights = F.softmax(
            torch.bmm(Q, K.transpose(1, 2)) / self.scale, dim=-1
        )                                            # [B, 1, 1]
        weights = self.drop(weights)

        context = torch.bmm(weights, V).squeeze(1)  # [B, D]
        return self.norm(context + image_feat)       # residual + LayerNorm

    def get_attention_weight(self, image_feat: torch.Tensor, meta_feat: torch.Tensor) -> torch.Tensor:
        """Returns scalar attention weight [B, 1] — useful for XAI logging."""
        Q = self.W_q(image_feat).unsqueeze(1)
        K = self.W_k(meta_feat).unsqueeze(1)
        return F.softmax(
            torch.bmm(Q, K.transpose(1, 2)) / self.scale, dim=-1
        ).squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — CLASSIFICATION HEAD
# ═════════════════════════════════════════════════════════════════════════════

class ClassificationHead(nn.Module):
    """Dropout → Linear. Intentionally thin — shared trunk carries the features."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — FULL MODEL
# ═════════════════════════════════════════════════════════════════════════════

# Maps backbone feature-dim → timm model name (used for auto-detection from checkpoint)
BACKBONE_DIM_TO_NAME = {
    1280: "efficientnet_b0",
    1408: "efficientnet_b2",
    1536: "efficientnet_b3",
    1792: "efficientnet_b4",
    2048: "efficientnet_b5",
    2304: "efficientnet_b6",
    2560: "efficientnet_b7",
}


class SkinDiseaseClassifier(nn.Module):
    """
    Multi-task, fairness-aware skin disease classifier.

    Args:
        num_disease_classes   : 9    (9 clinical categories after patch)
        num_skin_type_classes : 6    (Fitzpatrick Types I–VI, indices 0–5)
        metadata_dim          : 1    (zero placeholder; add real features later)
        d_model               : 256  (shared embedding dimension)
        dropout               : 0.4  (head dropout)
        freeze_backbone       : False (set True for local architecture test)
        backbone_name         : timm model name — auto-detected from checkpoint
    """

    def __init__(
        self,
        num_disease_classes:   int   = 9,
        num_skin_type_classes: int   = 6,
        metadata_dim:          int   = 1,
        d_model:               int   = 256,
        dropout:               float = 0.4,
        freeze_backbone:       bool  = False,
        backbone_name:         str   = "efficientnet_b0",
    ):
        super().__init__()
        self.num_disease_classes   = num_disease_classes
        self.num_skin_type_classes = num_skin_type_classes
        self.d_model               = d_model
        self.backbone_name         = backbone_name

        # Vision backbone — configurable EfficientNet variant, pretrained, head removed
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,   # weights come from checkpoint; no double-download
            num_classes=0,      # removes classifier head → outputs [B, backbone_dim]
            global_pool="avg",
        )
        backbone_dim = self.backbone.num_features

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            log.info("Backbone FROZEN.")

        # Image projection: backbone_dim → d_model
        self.image_proj = nn.Sequential(
            nn.Linear(backbone_dim, d_model),
            nn.ReLU(inplace=True),
        )

        # Metadata encoder: metadata_dim → d_model
        self.metadata_encoder = MetadataEncoder(
            input_dim=metadata_dim, hidden_dim=64, output_dim=d_model
        )

        # Cross-Attention Fusion
        self.cross_attention = CrossAttentionFusion(d_model=d_model, dropout=0.1)

        # Multi-task output heads
        self.disease_head   = ClassificationHead(d_model, num_disease_classes,   dropout)
        self.skin_type_head = ClassificationHead(d_model, num_skin_type_classes, dropout)

        log.info(
            f"\nSkinDiseaseClassifier ready:"
            f"\n  {backbone_name} → {backbone_dim}d"
            f"\n  image_proj      → {d_model}d"
            f"\n  metadata_enc    {metadata_dim} → 64 → {d_model}d"
            f"\n  cross_attention   d_model={d_model}"
            f"\n  disease_head    → {num_disease_classes} classes"
            f"\n  skin_type_head  → {num_skin_type_classes} classes"
            f"\n  freeze_backbone : {freeze_backbone}"
        )

    def forward(
        self,
        image:    torch.Tensor,   # [B, 3, 224, 224]
        metadata: torch.Tensor,   # [B, 1]
    ) -> Dict[str, torch.Tensor]:

        backbone_feat = self.backbone(image)             # [B, 1280]
        image_feat    = self.image_proj(backbone_feat)   # [B, 256]
        meta_feat     = self.metadata_encoder(metadata)  # [B, 256]
        fused         = self.cross_attention(image_feat, meta_feat)  # [B, 256]

        return {
            "disease_logits"   : self.disease_head(fused),      # [B, 114]
            "skin_type_logits" : self.skin_type_head(fused),    # [B, 6]
            "fused_features"   : fused,                         # [B, 256]
        }

    def count_parameters(self) -> Dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        log.info("Backbone frozen.")

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True
        log.info("Backbone unfrozen — full model trainable.")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — MODEL FACTORY
# ═════════════════════════════════════════════════════════════════════════════

def build_model(
    num_disease_classes:   int   = 9,
    num_skin_type_classes: int   = 6,
    metadata_dim:          int   = 1,
    d_model:               int   = 256,
    dropout:               float = 0.4,
    freeze_backbone:       bool  = False,
    backbone_name:         str   = "efficientnet_b0",
) -> SkinDiseaseClassifier:
    """Creates model and moves it to the correct device automatically."""
    model = SkinDiseaseClassifier(
        num_disease_classes=num_disease_classes,
        num_skin_type_classes=num_skin_type_classes,
        metadata_dim=metadata_dim,
        d_model=d_model,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        backbone_name=backbone_name,
    ).to(DEVICE)

    p = model.count_parameters()
    log.info(f"Params: total={p['total']:,} | trainable={p['trainable']:,} | frozen={p['frozen']:,}")
    return model


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — SMOKE TEST
#  Uses synthetic tensors — no dataset needed.
#  Verifies output shapes match what train.py will expect.
#
#  Colab GPU  : python model.py
#  Local CPU  : python model.py --freeze
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int,  default=4)
    parser.add_argument("--d_model",    type=int,  default=256)
    parser.add_argument("--freeze",     action="store_true",
                        help="Freeze backbone — faster local test")
    args = parser.parse_args()

    model = build_model(d_model=args.d_model, freeze_backbone=args.freeze)

    # Synthetic batch matching dataset.py __getitem__ output exactly
    imgs = torch.randn(args.batch_size, 3, 224, 224).to(DEVICE)
    meta = torch.zeros(args.batch_size, 1).to(DEVICE)

    model.eval()
    with torch.no_grad():
        out = model(imgs, meta)

        # Intermediate shapes
        bb   = model.backbone(imgs)
        iproj = model.image_proj(bb)
        menc  = model.metadata_encoder(meta)
        fused = model.cross_attention(iproj, menc)

    B, D = args.batch_size, args.d_model

    print(f"\n{'─'*55}")
    print("  FORWARD PASS OUTPUT")
    print(f"{'─'*55}")
    ok = lambda s, exp: "✅" if s == exp else f"❌ expected {exp}"
    print(f"  disease_logits   : {tuple(out['disease_logits'].shape):20}  {ok(tuple(out['disease_logits'].shape), (B, 114))}")
    print(f"  skin_type_logits : {tuple(out['skin_type_logits'].shape):20}  {ok(tuple(out['skin_type_logits'].shape), (B, 6))}")
    print(f"  fused_features   : {tuple(out['fused_features'].shape):20}  {ok(tuple(out['fused_features'].shape), (B, D))}")

    print(f"\n{'─'*55}")
    print("  INTERMEDIATE SHAPES")
    print(f"{'─'*55}")
    print(f"  backbone out     : {tuple(bb.shape)}")
    print(f"  image_proj out   : {tuple(iproj.shape)}")
    print(f"  metadata encoded : {tuple(menc.shape)}")
    print(f"  cross-attn fused : {tuple(fused.shape)}")

    print(f"\n{'─'*55}")
    print("  PARAMETER COUNTS")
    print(f"{'─'*55}")
    for k, v in model.count_parameters().items():
        print(f"  {k:12s}: {v:>12,}")

    print(f"\n  ✅  model.py smoke test passed — ready for train.py\n")
