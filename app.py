"""
app.py — Phase 5: Streamlit Frontend Dashboard
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

Usage
─────
    # Start the FastAPI backend first:
    uvicorn api:app --host 0.0.0.0 --port 8000

    # Then launch the Streamlit dashboard:
    streamlit run app.py
"""

import io
import base64
import json
from pathlib import Path

import requests
import streamlit as st
from PIL import Image
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title   = "SkinAI — Fairness-Aware Diagnosis",
    page_icon    = "🔬",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

API_URL = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS — dark premium theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Base layout ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1117 50%, #0a0a1a 100%);
    color: #e8e8f0;
}

/* ── Header banner ── */
.header-banner {
    background: linear-gradient(135deg, #1a1a3e 0%, #16213e 40%, #0f3460 100%);
    border: 1px solid rgba(126, 200, 227, 0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}

.header-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7ec8e3, #a78bfa, #7ec8e3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -0.5px;
}

.header-subtitle {
    color: #8899bb;
    font-size: 1.05rem;
    margin-top: 0.4rem;
    font-weight: 400;
}

/* ── Cards ── */
.card {
    background: linear-gradient(135deg, #13131f 0%, #1a1a2e 100%);
    border: 1px solid rgba(126, 200, 227, 0.12);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    transition: border-color 0.3s ease;
}

.card:hover {
    border-color: rgba(126, 200, 227, 0.28);
}

/* ── Prediction result ── */
.prediction-box {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    border: 2px solid #7ec8e3;
    border-radius: 16px;
    padding: 1.8rem;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 0 40px rgba(126, 200, 227, 0.15);
    animation: glow-pulse 3s ease-in-out infinite;
}

@keyframes glow-pulse {
    0%, 100% { box-shadow: 0 0 20px rgba(126, 200, 227, 0.15); }
    50%       { box-shadow: 0 0 40px rgba(126, 200, 227, 0.30); }
}

.prediction-label {
    font-size: 2rem;
    font-weight: 800;
    color: #7ec8e3;
    margin: 0;
}

.confidence-text {
    font-size: 1.3rem;
    color: #a0f0c0;
    font-weight: 600;
    margin-top: 0.3rem;
}

/* ── Urgency badges ── */
.badge-urgent   { background: #e74c3c22; border: 1px solid #e74c3c; color: #e74c3c; }
.badge-moderate { background: #e67e2222; border: 1px solid #e67e22; color: #e67e22; }
.badge-low      { background: #2ecc7122; border: 1px solid #2ecc71; color: #2ecc71; }

.urgency-badge {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.85rem;
    margin-top: 0.8rem;
    letter-spacing: 0.5px;
}

/* ── Fairness meter ── */
.fairness-bar-container {
    background: #1a1a2e;
    border-radius: 8px;
    height: 10px;
    margin: 0.4rem 0;
    overflow: hidden;
}

.fairness-bar {
    height: 100%;
    border-radius: 8px;
    transition: width 0.6s ease;
}

/* ── Prob row ── */
.prob-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 0.35rem 0;
    font-size: 0.88rem;
}

.prob-bar-bg {
    flex: 1;
    background: #1a1a2e;
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, #7ec8e3, #a78bfa);
    transition: width 0.5s ease;
}

.prob-label  { width: 130px; color: #8899bb; }
.prob-value  { width: 45px; text-align: right; color: #e8e8f0; font-weight: 600; }

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #7ec8e3;
    border-bottom: 1px solid rgba(126, 200, 227, 0.2);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(231, 76, 60, 0.08);
    border: 1px solid rgba(231, 76, 60, 0.3);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    font-size: 0.82rem;
    color: #cc9999;
    margin-top: 1rem;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #13131f 100%);
    border-right: 1px solid rgba(126, 200, 227, 0.1);
}

/* ── Metric boxes ── */
.metric-box {
    background: #13131f;
    border: 1px solid rgba(126, 200, 227, 0.15);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}

.metric-value { font-size: 1.6rem; font-weight: 800; color: #7ec8e3; }
.metric-label { font-size: 0.8rem;  color: #667788; margin-top: 0.2rem; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

URGENCY_BADGE_CLASS = {
    "URGENT":        "badge-urgent",
    "MODERATE-HIGH": "badge-urgent",
    "MODERATE":      "badge-moderate",
    "LOW-MODERATE":  "badge-moderate",
    "LOW":           "badge-low",
}

FIT_COLOURS = ["#fde8d8", "#f5c5a3", "#e8a07e", "#c8784a", "#9c5a2a", "#5c3010"]
FIT_NAMES   = ["Type I", "Type II", "Type III", "Type IV", "Type V", "Type VI"]

CATEGORY_EMOJIS = {
    "Malignant": "🔴",
    "Inflammatory": "🟠",
    "Viral / Parasitic": "🟡",
    "Fungal / Infective": "🟢",
    "Pigmentary": "🟣",
    "Benign": "🔵",
    "Acneiform": "🟤",
    "Autoimmune": "⭕",
    "Other": "⚫",
}


def get_urgency_class(urgency_text: str) -> str:
    for key, cls in URGENCY_BADGE_CLASS.items():
        if key in urgency_text.upper():
            return cls
    return "badge-low"


def b64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def gap_colour(gap: float) -> str:
    if gap >= 0.30:
        return "#e74c3c"
    if gap >= 0.15:
        return "#e67e22"
    return "#2ecc71"


def flag_emoji(flag: str) -> str:
    if "SEVERE" in flag:
        return "🚨"
    if "WARN" in flag:
        return "⚠️"
    return "✅"


@st.cache_data(ttl=60)
def fetch_api_health() -> dict:
    try:
        r = requests.get(f"{API_URL}/", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


@st.cache_data(ttl=300)
def fetch_categories() -> list:
    try:
        r = requests.get(f"{API_URL}/categories", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return []


@st.cache_data(ttl=60)
def fetch_audit() -> dict:
    try:
        r = requests.get(f"{API_URL}/audit/summary", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔬 SkinAI")
    st.markdown("---")

    # API status
    health = fetch_api_health()
    if health:
        st.markdown("### ✅ API Connected")
        st.markdown(f"**Backbone:** `{health.get('backbone', '?')}`")
        st.markdown(f"**Classes:** `{health.get('num_classes', '?')}`")
        val_f1 = health.get("val_f1")
        if val_f1:
            st.markdown(f"**Val F1:** `{val_f1:.4f}`")
        st.markdown(f"**Device:** `{health.get('device', '?')}`")
    else:
        st.error("❌ API Offline\n\nStart the backend:\n```\nuvicorn api:app --port 8000\n```")

    st.markdown("---")
    st.markdown("### ⚙️ Settings")

    age_years = st.slider(
        "Patient Age",
        min_value=0, max_value=100, value=35, step=1,
        help="Patient age in years (used for metadata fusion)"
    )
    age_norm = age_years / 100.0

    show_heatmap = st.toggle("Show Grad-CAM Overlay", value=True)
    show_probs   = st.toggle("Show All Probabilities", value=True)

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "Fairness-aware skin disease classifier trained on the "
        "**Fitzpatrick 17k** dataset (16,577 images across 6 skin types)."
    )
    st.markdown("**Phases:** Data → Train → XAI → Audit → Deploy")
    st.markdown("**Author:** Yash Bais")


# ─────────────────────────────────────────────────────────────────────────────
#  Main layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="header-banner">
    <h1 class="header-title">🔬 SkinAI — Fairness-Aware Diagnosis</h1>
    <p class="header-subtitle">
        Multi-ethnic skin disease classifier · EfficientNet-B3 · Grad-CAM XAI ·
        Fitzpatrick fairness audited across 6 skin types
    </p>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_audit, tab_about = st.tabs(["🩺 Diagnose", "📊 Fairness Audit", "ℹ️ About"])


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 1 — DIAGNOSE
# ═════════════════════════════════════════════════════════════════════════════

with tab_predict:
    col_upload, col_result = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.markdown('<div class="section-header">📁 Upload Image</div>', unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Choose a clinical skin image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded:
            pil_preview = Image.open(uploaded)
            st.image(pil_preview, caption="Uploaded image", use_container_width=True)

            st.markdown('<div class="section-header" style="margin-top:1rem;">🔍 Analyse</div>', unsafe_allow_html=True)
            run_btn = st.button("Run Prediction + Grad-CAM", type="primary", use_container_width=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center; padding: 3rem 1rem;">
                <div style="font-size:3rem;">🖼️</div>
                <div style="color:#667788; margin-top:1rem;">
                    Upload a JPG or PNG skin image to get started.
                </div>
            </div>
            """, unsafe_allow_html=True)
            run_btn = False

    with col_result:
        st.markdown('<div class="section-header">🩺 Results</div>', unsafe_allow_html=True)

        if uploaded and run_btn:
            if not health:
                st.error("❌ Cannot run — API is offline. Start the backend first.")
            else:
                with st.spinner("Running inference + Grad-CAM..."):
                    uploaded.seek(0)
                    try:
                        response = requests.post(
                            f"{API_URL}/predict",
                            files={"file": (uploaded.name, uploaded.read(), uploaded.type)},
                            data={"age_norm": age_norm},
                            timeout=60,
                        )
                        response.raise_for_status()
                        result = response.json()
                    except requests.exceptions.ConnectionError:
                        st.error("❌ Cannot connect to API. Make sure the backend is running.")
                        st.stop()
                    except Exception as exc:
                        st.error(f"❌ Error: {exc}")
                        st.stop()

                # ── Prediction box ───────────────────────────────────────────
                label     = result["predicted_label"]
                conf      = result["confidence"]
                urgency   = result["urgency"]
                desc      = result["description"]
                emoji     = CATEGORY_EMOJIS.get(label, "⚫")
                badge_cls = get_urgency_class(urgency)

                st.markdown(f"""
                <div class="prediction-box">
                    <p class="prediction-label">{emoji} {label}</p>
                    <p class="confidence-text">{conf*100:.1f}% confidence</p>
                    <span class="urgency-badge {badge_cls}">{urgency}</span>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="card">
                    <div style="color:#aabbcc; font-size:0.92rem; line-height:1.6;">
                        {desc}
                    </div>
                    <div class="disclaimer">{result["disclaimer"]}</div>
                </div>
                """, unsafe_allow_html=True)

                # ── Grad-CAM images ──────────────────────────────────────────
                if show_heatmap:
                    st.markdown('<div class="section-header">🔥 Grad-CAM Explanation</div>', unsafe_allow_html=True)
                    img_col1, img_col2 = st.columns(2)
                    with img_col1:
                        st.image(
                            b64_to_pil(result["original_image"]),
                            caption="Original (preprocessed)",
                            use_container_width=True,
                        )
                    with img_col2:
                        st.image(
                            b64_to_pil(result["gradcam_overlay"]),
                            caption="Grad-CAM Overlay (red = high attention)",
                            use_container_width=True,
                        )
                    st.caption(
                        "🔴 Red regions = model focused here for diagnosis · "
                        "🔵 Blue = low attention · Ideal: focus on the lesion, not background."
                    )

                # ── All probabilities ────────────────────────────────────────
                if show_probs:
                    st.markdown('<div class="section-header">📊 Class Probabilities</div>', unsafe_allow_html=True)
                    all_probs = result["all_probabilities"]
                    sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

                    for cat_name, prob in sorted_probs:
                        em = CATEGORY_EMOJIS.get(cat_name, "⚫")
                        p_col1, p_col2 = st.columns([3, 1])
                        with p_col1:
                            st.markdown(
                                f"<span style='color:#8899bb; font-size:0.88rem;'>{em} {cat_name}</span>",
                                unsafe_allow_html=True,
                            )
                            st.progress(float(prob))
                        with p_col2:
                            st.markdown(
                                f"<div style='text-align:right; font-weight:700; "
                                f"padding-top:0.4rem;'>{prob*100:.1f}%</div>",
                                unsafe_allow_html=True,
                            )

        elif not uploaded:
            st.markdown("""
            <div class="card" style="text-align:center; padding: 3rem 1rem;">
                <div style="font-size:2.5rem;">🩺</div>
                <div style="color:#667788; margin-top:1rem;">
                    Upload an image and click <b>Run Prediction</b> to see results here.
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 2 — FAIRNESS AUDIT
# ═════════════════════════════════════════════════════════════════════════════

# ── Hardcoded fallback from actual Colab Phase 4 audit run ───────────────────
AUDIT_FALLBACK = {
    "global": {
        "accuracy": 0.5836, "f1_macro": 0.5957,
        "precision_macro": 0.5793, "recall_macro": 0.6789,
    },
    "overall_gap":  0.3027,
    "overall_flag": "🚨 SEVERE",
    "per_skin_type": {
        "Type I":   {"n": 2947, "accuracy": 0.5344, "f1_macro": 0.5510},
        "Type II":  {"n": 4808, "accuracy": 0.5204, "f1_macro": 0.5344},
        "Type III": {"n": 3308, "accuracy": 0.6369, "f1_macro": 0.6536},
        "Type IV":  {"n": 2781, "accuracy": 0.6649, "f1_macro": 0.6789},
        "Type V":   {"n": 1533, "accuracy": 0.6621, "f1_macro": 0.6600},
        "Type VI":  {"n":  635, "accuracy": 0.6976, "f1_macro": 0.6909},
    },
    "equalized_odds": {
        "Malignant":         {"gap": 0.119, "flag": "✅ OK",      "min_type": "Type I",   "max_type": "Type VI",  "min_f1": 0.0,   "max_f1": 0.119},
        "Inflammatory":      {"gap": 0.260, "flag": "⚠ WARN",    "min_type": "Type I",   "max_type": "Type IV",  "min_f1": 0.41,  "max_f1": 0.670},
        "Viral / Parasitic": {"gap": 0.105, "flag": "✅ OK",      "min_type": "Type II",  "max_type": "Type V",   "min_f1": 0.55,  "max_f1": 0.655},
        "Fungal / Infective":{"gap": 0.271, "flag": "⚠ WARN",    "min_type": "Type I",   "max_type": "Type V",   "min_f1": 0.30,  "max_f1": 0.571},
        "Pigmentary":        {"gap": 0.291, "flag": "⚠ WARN",    "min_type": "Type II",  "max_type": "Type III", "min_f1": 0.28,  "max_f1": 0.571},
        "Benign":            {"gap": 0.165, "flag": "⚠ WARN",    "min_type": "Type I",   "max_type": "Type IV",  "min_f1": 0.53,  "max_f1": 0.695},
        "Acneiform":         {"gap": 0.176, "flag": "⚠ WARN",    "min_type": "Type I",   "max_type": "Type III", "min_f1": 0.52,  "max_f1": 0.696},
        "Autoimmune":        {"gap": 0.303, "flag": "🚨 SEVERE",  "min_type": "Type I",   "max_type": "Type III", "min_f1": 0.52,  "max_f1": 0.823},
        "Other":             {"gap": 0.206, "flag": "⚠ WARN",    "min_type": "Type VI",  "max_type": "Type II",  "min_f1": 0.27,  "max_f1": 0.476},
    },
}

with tab_audit:
    audit = fetch_audit()
    if not audit:
        audit = AUDIT_FALLBACK
        st.info("ℹ️ Showing results from your Colab Phase 4 audit run. Copy `fairness_report.json` locally to load live data.")
    else:
        # ── Overall banner ───────────────────────────────────────────────────
        ov_gap  = audit.get("overall_gap", 0)
        ov_flag = audit.get("overall_flag", "")
        g       = audit.get("global", {})
        flag_em = flag_emoji(ov_flag)

        # ── Overall banner (native) ───────────────────────────────────────────
        banner_colour = gap_colour(ov_gap)
        st.markdown(
            f"### {flag_em} Overall EO Gap: **{ov_gap:.3f}** — {ov_flag}",
        )
        st.caption("Equalized Odds gap across all 9 disease categories × 6 Fitzpatrick skin types. Threshold: ⚠️ ≥ 0.15 | 🚨 ≥ 0.30")
        st.divider()

        # ── Global metrics (native st.metric) ────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Global Accuracy",   f"{g.get('accuracy', 0):.4f}")
        m2.metric("Macro F1",          f"{g.get('f1_macro', 0):.4f}")
        m3.metric("Macro Precision",   f"{g.get('precision_macro', 0):.4f}")
        m4.metric("Macro Recall",      f"{g.get('recall_macro', 0):.4f}")

        st.divider()
        col_left, col_right = st.columns([1, 1], gap="large")

        # ── Per skin type (native st.progress) ───────────────────────────────
        with col_left:
            st.markdown("#### 🎭 Per Fitzpatrick Skin Type")
            pst = audit.get("per_skin_type", {})
            for fitz_name in FIT_NAMES:
                d   = pst.get(fitz_name, {})
                n   = d.get("n", 0)
                acc = d.get("accuracy", 0.0)
                f1  = d.get("f1_macro", 0.0)
                fc, vc = st.columns([2, 1])
                with fc:
                    st.markdown(f"**{fitz_name}** — n={n}")
                    st.progress(float(acc), text=f"Acc {acc:.3f}")
                with vc:
                    st.metric("F1", f"{f1:.3f}", label_visibility="visible")

        # ── Equalized odds (native) ───────────────────────────────────────────
        with col_right:
            st.markdown("#### ⚖️ Equalized Odds Gaps")
            eq = audit.get("equalized_odds", {})
            cat_order = [
                "Malignant", "Inflammatory", "Viral / Parasitic",
                "Fungal / Infective", "Pigmentary", "Benign",
                "Acneiform", "Autoimmune", "Other",
            ]
            for cat in cat_order:
                d        = eq.get(cat, {})
                gap      = d.get("gap", 0.0)
                flag_txt = d.get("flag", "—")
                min_t    = d.get("min_type", "—")
                max_t    = d.get("max_type", "—")
                min_f    = d.get("min_f1", 0.0)
                max_f    = d.get("max_f1", 0.0)
                em       = CATEGORY_EMOJIS.get(cat, "⚫")
                fe       = flag_emoji(flag_txt)
                st.markdown(f"{em} **{cat}** — {fe} gap=`{gap:.3f}`")
                st.caption(f"Low: {min_t} ({min_f:.3f}) → High: {max_t} ({max_f:.3f})")
                st.progress(float(min(gap / 0.35, 1.0)))

        # ── Interpretation ────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 🧠 Interpretation Guide")
        st.markdown("""
- ✅ **OK (gap < 0.15)** — Model performs equitably across skin types for this category.
- ⚠️ **WARN (gap 0.15–0.30)** — Moderate disparity. Consider targeted re-training on underrepresented types.
- 🚨 **SEVERE (gap ≥ 0.30)** — Significant bias. Needs data augmentation or class re-balancing.

**Key finding:** Autoimmune (0.303) and Inflammatory (0.260) show the largest gaps —
likely due to training data imbalance across Fitzpatrick Types I–II vs V–VI.
        """)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 3 — ABOUT
# ═════════════════════════════════════════════════════════════════════════════

with tab_about:
    c1, c2 = st.columns([1.2, 1], gap="large")

    with c1:
        st.markdown("#### 🔬 Project Overview")
        st.markdown("""
This project tackles the **"Melanoma Gap"** in dermatological AI — the well-documented
phenomenon where medical AI models perform significantly worse on darker skin tones
(Fitzpatrick Types IV–VI) due to training data bias.

---

**Architecture**
- 🖼️ **Vision Branch:** EfficientNet-B3 backbone (1536-dim features → 256d)
- 📋 **Metadata Branch:** 1D → 64 → 256d with BatchNorm + ReLU
- 🔗 **Cross-Attention Fusion:** Q = image features, K/V = metadata
- 🏥 **Disease Head:** 9 categories (collapsed from 114 original labels)
- 🎨 **Skin Type Head:** 6 Fitzpatrick types (auxiliary multi-task)

---

**Training Strategy**
- 🎯 Focal Loss (γ=2) — heavy penalty on minority class errors
- ⚖️ Skin-type stratified sampling (1/frequency weighting)
- 🔄 Multi-task learning: disease + skin type optimization
- 📊 Cohort metrics monitored per Fitzpatrick type during training
        """)

    with c2:
        st.markdown("#### 🗺️ Implementation Phases")
        phases = [
            ("✅", "Phase 1", "Data Engineering & EDA"),
            ("✅", "Phase 2", "Model Training (Multi-task)"),
            ("✅", "Phase 3", "XAI — Grad-CAM Heatmaps"),
            ("✅", "Phase 4", "Fairness Audit (EO Analysis)"),
            ("✅", "Phase 5", "Deployment — FastAPI + Streamlit"),
        ]
        for icon, phase, desc in phases:
            st.markdown(f"{icon} **{phase}** — {desc}")
        st.divider()

        st.markdown("#### 📊 Dataset")
        st.markdown("""
**Fitzpatrick 17k** — 16,577 clinical images

| Field | Value |
|---|---|
| Conditions | 114 → collapsed to 9 categories |
| Skin Types | Fitzpatrick I–VI labeled |
| Source | Groh et al., 2021 |
| Split | Stratified by skin type |
        """)


