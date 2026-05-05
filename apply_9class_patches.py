"""
apply_9class_patches.py
Run this ONE cell in Colab to patch dataset.py and model.py
for 9-category prediction instead of 114-class prediction.

Usage:
    %run apply_9class_patches.py
"""

# ─────────────────────────────────────────────────────────────────────────────
#  PATCH 1 — dataset.py
#  • Import category_mapping at the top
#  • Replace disease_label encoding (LabelEncoder) with category lookup
#  • __getitem__ returns category_label (0-8) instead of disease_label (0-113)
# ─────────────────────────────────────────────────────────────────────────────

with open("dataset.py", "r") as f:
    ds = f.read()

# 1a. Add import after existing imports
old_import = "from sklearn.model_selection import StratifiedKFold"
new_import  = ("from sklearn.model_selection import StratifiedKFold\n"
               "from category_mapping import LABEL_TO_CATEGORY, NUM_CATEGORIES, CATEGORY_NAMES")
ds = ds.replace(old_import, new_import, 1)

# 1b. Replace the disease LabelEncoder block with category mapping
old_encoder = """        # ── Disease label encoding ────────────────────────────────────────────
        # Val/test MUST reuse the training encoder so class indices match.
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

        self.num_disease_classes = len(self.disease_encoder.classes_)"""

new_encoder = """        # ── Category label: direct lookup from mapping dict ─────────────────
        # Maps each disease string → one of 9 clinical category indices.
        # No LabelEncoder needed — the mapping is deterministic and fixed.
        # Any label not in the dict falls back to category 8 ("Other").
        self.df["category_label"] = self.df["label"].map(
            lambda x: LABEL_TO_CATEGORY.get(x, 8)
        )

        # Keep disease_label available for analysis / debugging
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

        self.num_disease_classes = NUM_CATEGORIES   # 9 categories
        self.num_raw_classes     = len(self.disease_encoder.classes_)  # 114 (for reference)"""

ds = ds.replace(old_encoder, new_encoder, 1)

# 1c. Update __getitem__ to return category_label instead of disease_label
old_return = """        return {
            "image"           : image_tensor,
            "disease_label"   : int(row["disease_label"]),      # 0–113
            "skin_type_label" : int(row["skin_type_label"]),    # 0–5
            "metadata"        : torch.zeros(1, dtype=torch.float32),
        }"""

new_return = """        return {
            "image"           : image_tensor,
            "disease_label"   : int(row["category_label"]),     # 0–8  (9 categories)
            "skin_type_label" : int(row["skin_type_label"]),    # 0–5
            "metadata"        : torch.zeros(1, dtype=torch.float32),
            # "raw_disease_label": int(row["disease_label"]),   # 0–113 (uncomment if needed)
        }"""

ds = ds.replace(old_return, new_return, 1)

# 1d. Update get_disease_weights to use category_label (9 classes)
old_dw = """    def get_disease_weights(self) -> torch.Tensor:
        \"\"\"Inverse-frequency weights per disease class.\"\"\"
        labels = self.df["disease_label"].values
        unique, counts = np.unique(labels, return_counts=True)
        counts = np.where(counts == 0, 1, counts)
        per_class = 1.0 / counts
        return torch.from_numpy(per_class[labels].astype(np.float32))"""

new_dw = """    def get_disease_weights(self) -> torch.Tensor:
        \"\"\"Inverse-frequency weights per CATEGORY (9 classes).\"\"\"
        labels = self.df["category_label"].values
        unique, counts = np.unique(labels, return_counts=True)
        counts = np.where(counts == 0, 1, counts)
        per_class = 1.0 / counts
        return torch.from_numpy(per_class[labels].astype(np.float32))"""

ds = ds.replace(old_dw, new_dw, 1)

# 1e. Update StratifiedKFold to stratify on category_label
ds = ds.replace(
    'skf.split(df, df["disease_label"])',
    'skf.split(df, df["category_label"])',
)

# 1f. Update the log line
ds = ds.replace(
    'f"n={len(self.df)} | diseases={self.num_disease_classes}"',
    'f"n={len(self.df)} | categories={self.num_disease_classes} | raw_diseases={self.num_raw_classes}"',
)

with open("dataset.py", "w") as f:
    f.write(ds)

print("✅ dataset.py patched — __getitem__ now returns category_label (0–8)")


# ─────────────────────────────────────────────────────────────────────────────
#  PATCH 2 — model.py
#  • Change default num_disease_classes from 114 → 9
# ─────────────────────────────────────────────────────────────────────────────

with open("model.py", "r") as f:
    md = f.read()

# Update SkinDiseaseClassifier default
md = md.replace(
    "num_disease_classes:   int   = 114,",
    "num_disease_classes:   int   = 9,    # 9 clinical categories",
)

# Update build_model default
md = md.replace(
    "    num_disease_classes:   int   = 114,",
    "    num_disease_classes:   int   = 9,",
)

# Update smoke test
md = md.replace(
    "model = build_model(d_model=args.d_model, freeze_backbone=args.freeze)",
    "model = build_model(num_disease_classes=9, d_model=args.d_model, freeze_backbone=args.freeze)",
)
md = md.replace(
    "assert out[\"disease_logits\"].shape   == (args.batch_size, 114)",
    "assert out[\"disease_logits\"].shape   == (args.batch_size, 9)",
)
md = md.replace(
    "ok(tuple(out['disease_logits'].shape), (B, 114))",
    "ok(tuple(out['disease_logits'].shape), (B, 9))",
)

with open("model.py", "w") as f:
    f.write(md)

print("✅ model.py patched — disease head now outputs 9 classes")


# ─────────────────────────────────────────────────────────────────────────────
#  PATCH 3 — train.py
#  • Update fairness breakdown to also show per-category accuracy
#  • Update num_disease_classes passed to build_model
# ─────────────────────────────────────────────────────────────────────────────

with open("train.py", "r") as f:
    tr = f.read()

# Update build_model call inside train()
tr = tr.replace(
    """    model = build_model(
        num_disease_classes=train_ds.num_disease_classes,
        num_skin_type_classes=NUM_SKIN_TYPES,
        freeze_backbone=True,   # start frozen; unfreeze after warm-up
    )""",
    """    model = build_model(
        num_disease_classes=9,                 # 9 clinical categories
        num_skin_type_classes=NUM_SKIN_TYPES,
        freeze_backbone=True,
    )""",
)

with open("train.py", "w") as f:
    f.write(tr)

print("✅ train.py patched — model built with 9 output classes")


# ─────────────────────────────────────────────────────────────────────────────
#  VERIFY — quick forward pass with dummy data
# ─────────────────────────────────────────────────────────────────────────────

import torch
from model import build_model

model = build_model(num_disease_classes=9)
imgs  = torch.randn(4, 3, 300, 300).to(next(model.parameters()).device)
meta  = torch.zeros(4, 1).to(next(model.parameters()).device)

model.eval()
with torch.no_grad():
    out = model(imgs, meta)

assert out["disease_logits"].shape == (4, 9),  f"❌ Expected (4,9) got {out['disease_logits'].shape}"
assert out["skin_type_logits"].shape == (4, 6), f"❌ Expected (4,6) got {out['skin_type_logits'].shape}"

print(f"\ndisease_logits   : {tuple(out['disease_logits'].shape)}   ✅  (9 categories)")
print(f"skin_type_logits : {tuple(out['skin_type_logits'].shape)}   ✅  (6 Fitzpatrick types)")
print("\n✅ All patches applied. Ready to retrain.")
print("\nNext: run  !python train.py --small_test  to verify, then  !python train.py --epochs 30 --batch_size 16")
