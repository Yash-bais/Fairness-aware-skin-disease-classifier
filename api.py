"""
api.py — Phase 5: FastAPI Deployment Backend
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

Endpoints
─────────
  GET  /              — health check + model info
  GET  /categories    — list all 9 disease categories
  POST /predict       — image + metadata → prediction + Grad-CAM heatmap (base64)
  GET  /audit/summary — fairness audit summary (from fairness_report.json)

Usage
─────
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Then open: http://localhost:8000/docs  (Swagger UI)
"""

import io
import os
import sys
import json
import base64
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Ensure project root is on sys.path ────────────────────────────────────────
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
#  Constants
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

CATEGORY_DESCRIPTIONS: Dict[int, str] = {
    0: "Cancerous skin conditions including melanoma, BCC, SCC, and related malignancies.",
    1: "Inflammatory conditions: eczema, psoriasis, contact dermatitis, urticaria.",
    2: "Viral or parasitic skin infections: Lyme disease, myiasis, tungiasis.",
    3: "Fungal or bacterial infections: folliculitis, scabies, paronychia.",
    4: "Pigmentation disorders: vitiligo, acanthosis nigricans, port wine stain.",
    5: "Benign growths and nevi: seborrheic keratosis, dermatofibroma, keloid.",
    6: "Acne-related conditions: rosacea, hidradenitis, rhinophyma.",
    7: "Autoimmune skin diseases: lupus, scleroderma, dermatomyositis.",
    8: "Other dermatological conditions: sarcoidosis, mucinosis, necrobiosis lipoidica.",
}

CATEGORY_URGENCY: Dict[int, str] = {
    0: "URGENT — consult dermatologist immediately",
    1: "MODERATE — schedule dermatology appointment",
    2: "MODERATE — medical evaluation recommended",
    3: "MODERATE — medical treatment recommended",
    4: "LOW-MODERATE — dermatology review advised",
    5: "LOW — routine monitoring sufficient",
    6: "LOW-MODERATE — treatment available if symptomatic",
    7: "MODERATE-HIGH — rheumatology or dermatology consult",
    8: "MODERATE — specialist evaluation recommended",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

CHECKPOINT_PATH = _HERE / "best_model.pt"
AUDIT_REPORT    = _HERE / "fairness_audit" / "fairness_report.json"

# ─────────────────────────────────────────────────────────────────────────────
#  Global model state (loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

_model: Optional[SkinDiseaseClassifier] = None
_transform: Optional[transforms.Compose] = None
_model_meta: Dict = {}


def load_model() -> SkinDiseaseClassifier:
    """Loads best_model.pt with auto-detection of backbone and num_classes."""
    global _model_meta

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Please place best_model.pt in the project root."
        )

    log.info(f"Loading checkpoint: {CHECKPOINT_PATH}")
    ckpt       = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["model_state_dict"]

    # Auto-detect backbone
    proj_w = state_dict.get("image_proj.0.weight")
    if proj_w is not None:
        backbone_dim  = proj_w.shape[1]
        backbone_name = BACKBONE_DIM_TO_NAME.get(backbone_dim, "efficientnet_b0")
    else:
        backbone_dim, backbone_name = 1280, "efficientnet_b0"

    # Auto-detect num disease classes
    head_w = state_dict.get("disease_head.head.1.weight")
    num_classes = head_w.shape[0] if head_w is not None else 9

    model = build_model(
        num_disease_classes=num_classes,
        num_skin_type_classes=6,
        backbone_name=backbone_name,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    _model_meta = {
        "backbone":       backbone_name,
        "backbone_dim":   backbone_dim,
        "num_classes":    num_classes,
        "epoch":          ckpt.get("epoch", "unknown"),
        "val_f1":         ckpt.get("val_f1", None),
        "checkpoint":     str(CHECKPOINT_PATH),
        "device":         str(DEVICE),
    }

    log.info(f"✅ Model loaded: {backbone_name}, {num_classes} classes, epoch={_model_meta['epoch']}")
    return model


def get_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ─────────────────────────────────────────────────────────────────────────────
#  Grad-CAM (inline — no dependency on xai.py)
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """Minimal Grad-CAM for EfficientNet backbone inside SkinDiseaseClassifier."""

    def __init__(self, model: SkinDiseaseClassifier):
        self.model       = model
        self.target      = model.backbone.blocks[-1]
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        self._fh = self.target.register_forward_hook(
            lambda m, i, o: setattr(self, "_activations", o.detach())
        )
        self._bh = self.target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "_gradients", go[0].detach())
        )

    def remove(self):
        self._fh.remove()
        self._bh.remove()

    def generate(
        self,
        img_tensor: torch.Tensor,   # [1, 3, H, W]
        metadata:   torch.Tensor,   # [1, 1]
        class_idx:  Optional[int] = None,
    ) -> tuple:
        self.model.eval()
        img_tensor = img_tensor.to(DEVICE)
        metadata   = metadata.to(DEVICE)

        self.model.zero_grad()
        out     = self.model(img_tensor, metadata)
        logits  = out["disease_logits"]               # [1, C]
        probs   = F.softmax(logits, dim=1)
        pred    = int(logits.argmax(1).item())
        conf    = float(probs[0, pred].item())

        target_cls = pred if class_idx is None else class_idx
        logits[0, target_cls].backward()

        A     = self._activations[0]         # [C, H, W]
        G     = self._gradients[0]           # [C, H, W]
        alpha = G.mean(dim=(1, 2))           # [C]
        cam   = F.relu(torch.einsum("c,chw->hw", alpha, A))

        cam_min, cam_max = cam.min(), cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # Per-class probabilities
        all_probs = {CATEGORY_NAMES[i]: float(probs[0, i].item())
                     for i in range(len(CATEGORY_NAMES))}

        return cam.cpu().numpy(), pred, conf, all_probs


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Returns heatmap overlay as uint8 RGB array."""
    H, W = img_rgb.shape[:2]
    cam_resized = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
    h_uint8 = (cam_resized * 255).astype(np.uint8)
    h_color = cv2.cvtColor(cv2.applyColorMap(h_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = ((1 - alpha) * img_rgb.astype(np.float32) + alpha * h_color.astype(np.float32))
    return overlay.clip(0, 255).astype(np.uint8)


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Denormalises an ImageNet-normalised tensor → uint8 HWC RGB."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD ).view(3, 1, 1)
    img  = (tensor.cpu().clone() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def ndarray_to_b64(img: np.ndarray, fmt: str = "PNG") -> str:
    """Converts an HWC uint8 RGB numpy array → base64-encoded image string."""
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
#  FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Skin Disease Classifier API",
    description=(
        "Fairness-Aware Multi-Ethnic Skin Disease Classifier. "
        "9 disease categories · EfficientNet-B3 · Grad-CAM XAI · "
        "Fitzpatrick fairness audited."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    global _model, _transform
    _model     = load_model()
    _transform = get_transform()
    log.info("API ready.")


# ─────────────────────────────────────────────────────────────────────────────
#  Pydantic response models
# ─────────────────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    predicted_class:   int
    predicted_label:   str
    confidence:        float
    urgency:           str
    description:       str
    all_probabilities: Dict[str, float]
    gradcam_overlay:   str   # base64-encoded PNG
    original_image:    str   # base64-encoded PNG
    disclaimer:        str


class CategoryInfo(BaseModel):
    id:          int
    name:        str
    description: str
    urgency:     str


class HealthResponse(BaseModel):
    status:       str
    model:        str
    backbone:     str
    num_classes:  int
    epoch:        str
    val_f1:       Optional[float]
    device:       str


# ─────────────────────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_model=HealthResponse, tags=["System"])
def health():
    """Returns API health status and model information."""
    if _model is None:
        raise HTTPException(503, "Model not loaded yet.")
    return HealthResponse(
        status      = "ok",
        model       = "SkinDiseaseClassifier",
        backbone    = _model_meta.get("backbone", "unknown"),
        num_classes = _model_meta.get("num_classes", 9),
        epoch       = str(_model_meta.get("epoch", "?")),
        val_f1      = _model_meta.get("val_f1"),
        device      = _model_meta.get("device", str(DEVICE)),
    )


@app.get("/categories", response_model=List[CategoryInfo], tags=["Info"])
def get_categories():
    """Lists all 9 disease categories with descriptions and urgency levels."""
    return [
        CategoryInfo(
            id          = i,
            name        = CATEGORY_NAMES[i],
            description = CATEGORY_DESCRIPTIONS[i],
            urgency     = CATEGORY_URGENCY[i],
        )
        for i in range(9)
    ]


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(
    file:     UploadFile = File(..., description="Clinical skin image (JPG/PNG)"),
    age_norm: float      = Form(0.5,  description="Normalised patient age [0-1] (0.5 = unknown)"),
):
    """
    **Predict** the disease category from a skin image.

    - **file**: Upload a JPG or PNG clinical image.
    - **age_norm**: Optional normalised age (0 = youngest, 1 = oldest). Default 0.5.

    Returns the predicted category, confidence, all class probabilities,
    and a Grad-CAM heatmap overlay (base64 PNG).
    """
    if _model is None:
        raise HTTPException(503, "Model not loaded.")

    # ── Load & validate image ─────────────────────────────────────────────────
    try:
        contents = await file.read()
        pil_img  = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, f"Could not read image: {exc}")

    # ── Preprocess ────────────────────────────────────────────────────────────
    img_tensor = _transform(pil_img).unsqueeze(0)      # [1, 3, 224, 224]
    metadata   = torch.tensor([[float(age_norm)]])     # [1, 1]

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    grad_cam = GradCAM(_model)
    try:
        cam, pred_cls, confidence, all_probs = grad_cam.generate(img_tensor, metadata)
    except Exception as exc:
        grad_cam.remove()
        raise HTTPException(500, f"Inference failed: {exc}")
    finally:
        grad_cam.remove()

    # ── Visualisations ────────────────────────────────────────────────────────
    original_rgb = tensor_to_rgb(img_tensor.squeeze(0))   # uint8 HWC
    overlay_rgb  = overlay_heatmap(original_rgb, cam)

    original_b64 = ndarray_to_b64(original_rgb)
    overlay_b64  = ndarray_to_b64(overlay_rgb)

    return PredictionResponse(
        predicted_class   = pred_cls,
        predicted_label   = CATEGORY_NAMES[pred_cls],
        confidence        = round(confidence, 4),
        urgency           = CATEGORY_URGENCY[pred_cls],
        description       = CATEGORY_DESCRIPTIONS[pred_cls],
        all_probabilities = {k: round(v, 4) for k, v in all_probs.items()},
        gradcam_overlay   = overlay_b64,
        original_image    = original_b64,
        disclaimer        = (
            "⚠️ This tool is for research purposes only and must not be used "
            "as a substitute for professional medical diagnosis."
        ),
    )


@app.get("/audit/summary", tags=["Fairness"])
def audit_summary():
    """
    Returns the Phase 4 fairness audit summary.
    Requires fairness_audit/fairness_report.json to exist.
    """
    if not AUDIT_REPORT.exists():
        raise HTTPException(
            404,
            f"Fairness report not found at {AUDIT_REPORT}. "
            "Run fairness_audit.py first."
        )
    with open(AUDIT_REPORT, "r") as f:
        data = json.load(f)

    # Return a clean summary (not the full blob)
    return {
        "global":         data.get("global", {}),
        "overall_gap":    data.get("overall_gap"),
        "overall_flag":   data.get("overall_flag"),
        "per_skin_type":  data.get("per_skin_type", {}),
        "equalized_odds": data.get("equalized_odds", {}),
        "timestamp":      data.get("timestamp"),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Dev entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
