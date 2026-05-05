# 🔬 Fairness-Aware Multi-Ethnic Skin Disease Classifier

**Author:** Yash Bais

> A fairness-aware medical AI system that classifies skin diseases across diverse skin tones, with explainability (Grad-CAM), fairness auditing (equalized odds), and a full deployment stack.

---

## 📌 Project Overview

This project tackles the **"Melanoma Gap"** in dermatological AI — the well-documented phenomenon where medical imaging models trained primarily on lighter skin tones (Fitzpatrick Types I–II) show a significant accuracy drop on darker skin tones (Types IV–VI).

**Solution:** A multimodal, multi-task classifier that explicitly learns skin tone features and is fairness-audited across all 6 Fitzpatrick skin types.

---

## 🏗️ System Architecture

```
Clinical Image [3×224×224]          Patient Metadata [age_norm]
        │                                      │
        ▼                                      ▼
  Vision Branch                        Metadata Branch
  EfficientNet-B3                      1D → 64 → 256d
  1536d → 256d                         BN → ReLU
        │                                      │
        └─────────── Cross-Attention ──────────┘
                      Q=image feat
                      K,V=metadata
                            │
              ┌─────────────┴──────────────┐
              ▼                            ▼
        Disease Head                 Skin Type Head
        9 categories                 6 Fitzpatrick types
```

---

## 📊 Results

| Metric            | Value  |
|-------------------|--------|
| Global Accuracy   | 58.4%  |
| Macro F1          | 59.6%  |
| Macro Precision   | 57.9%  |
| Macro Recall      | 67.9%  |
| Overall EO Gap    | 0.303 🚨 |

### Per Fitzpatrick Skin Type

| Skin Type | N     | Accuracy | Macro F1 |
|-----------|-------|----------|----------|
| Type I    | 2,947 | 53.4%    | 55.1%    |
| Type II   | 4,808 | 52.0%    | 53.4%    |
| Type III  | 3,308 | 63.7%    | 65.4%    |
| Type IV   | 2,781 | 66.5%    | 67.9%    |
| Type V    | 1,533 | 66.2%    | 66.0%    |
| Type VI   |   635 | 69.8%    | 69.1%    |

---

## 🗄️ Dataset

- **Name:** [Fitzpatrick 17k](https://github.com/mattgroh/fitzpatrick17k)
- **Size:** 16,577 clinical images
- **Labels:** 114 skin conditions → collapsed to 9 categories
- **Skin Types:** Fitzpatrick I–VI labeled
- **Source:** Groh et al., 2021

### 9 Disease Categories
`Malignant` · `Inflammatory` · `Viral/Parasitic` · `Fungal/Infective` · `Pigmentary` · `Benign` · `Acneiform` · `Autoimmune` · `Other`

---

## ⚙️ Tech Stack

| Layer         | Technology                        |
|---------------|-----------------------------------|
| ML Framework  | PyTorch, timm (EfficientNet-B3)   |
| Data Pipeline | Pandas, Albumentations            |
| XAI           | Grad-CAM (custom implementation)  |
| Fairness      | Equalized Odds, scikit-learn      |
| Backend API   | FastAPI + Uvicorn                 |
| Frontend      | Streamlit                         |
| Training      | Google Colab (T4 GPU)             |

---

## 🗺️ Project Phases

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | Data Engineering & EDA | ✅ Done |
| Phase 2 | Model Training (Multi-task, Focal Loss) | ✅ Done |
| Phase 3 | XAI — Grad-CAM Heatmaps (9×6 grid) | ✅ Done |
| Phase 4 | Fairness Audit (Equalized Odds Analysis) | ✅ Done |
| Phase 5 | Deployment — FastAPI + Streamlit | ✅ Done |

---

## 🚀 Running Locally

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/skin-disease-classifier.git
cd skin-disease-classifier
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Download the model checkpoint
Download `best_model.pt` from [Google Drive](#) and place it in the project root.

### 3. Start the API backend
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Launch the Streamlit dashboard
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
skin-disease-classifier/
├── model.py              # SkinDiseaseClassifier architecture
├── dataset.py            # FitzpatrickDataset + augmentation
├── train.py              # Multi-task training loop
├── xai.py                # Phase 3: Grad-CAM heatmaps
├── fairness_audit.py     # Phase 4: Equalized odds analysis
├── api.py                # Phase 5: FastAPI backend
├── app.py                # Phase 5: Streamlit dashboard
├── category_mapping.py   # 114 labels → 9 categories
├── requirements.txt
└── README.md
```

---

## 🔥 Key Features

- **Multimodal:** Combines image + patient metadata via cross-attention fusion
- **Multi-task:** Jointly predicts disease category + Fitzpatrick skin type
- **Fairness-aware:** Focal Loss + stratified sampling for minority skin types
- **Explainable:** Grad-CAM heatmaps show what the model looks at per skin type
- **Audited:** Equalized Odds analysis flags per-category bias across skin types
- **Deployed:** REST API + interactive dashboard with real-time Grad-CAM

---

## ⚠️ Disclaimer

This tool is for **research purposes only** and must not be used as a substitute for professional medical diagnosis.

---

## 🚀 Advanced Improvements (Future Work)

1. **Ensemble Architecture** — Combine CNN (local texture) + ViT (global context)
2. **OOD Detection** — Flag low-confidence predictions as "Refer to Specialist"
3. **Federated Learning** — Train across hospitals without sharing raw patient data