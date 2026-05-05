"""
category_mapping.py — Clinical Category Mapping
Multi-Ethnic Skin Disease Classifier (Fairness-Aware Medical AI)
Author: Yash Bais

Maps all 114 Fitzpatrick 17k disease labels → 9 broader clinical categories.

Categories (9 total):
    0  Malignant       — cancers and pre-cancerous lesions
    1  Inflammatory    — immune-driven, non-infectious inflammation
    2  Viral           — virus-caused skin conditions
    3  Fungal          — fungal and parasitic infections
    4  Pigmentary      — disorders of skin pigmentation / melanocytes
    5  Benign          — benign growths, cysts, structural lesions
    6  Acneiform       — acne spectrum + follicular disorders
    7  Autoimmune      — systemic autoimmune skin manifestations
    8  Other           — rare / multisystem / unclassified

Clinical rationale per category:
    Malignant     — BCC, SCC, melanoma variants, MF, Kaposi, lentigo maligna
    Inflammatory  — eczema, psoriasis, lichen, urticaria, neutrophilic diseases
    Viral         — not present as named class in this dataset; reserved
    Fungal        — scabies, pediculosis, myiasis, nematode, tungiasis
    Pigmentary    — vitiligo, melasma-spectrum, drug pigment, acanthosis
    Benign        — nevi, cysts, fibromas, keratoses, sebaceous lesions
    Acneiform     — acne, rosacea, folliculitis, hidradenitis, perioral
    Autoimmune    — lupus, scleroderma, dermatomyositis, bullous disease
    Other         — sarcoidosis, porphyria, genodermatoses, rare conditions

Usage:
    from category_mapping import LABEL_TO_CATEGORY, CATEGORY_NAMES, NUM_CATEGORIES
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Category index → human-readable name
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_NAMES = {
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

NUM_CATEGORIES = len(CATEGORY_NAMES)   # 9


# ─────────────────────────────────────────────────────────────────────────────
#  Full mapping: disease label (lowercase, stripped) → category index
# ─────────────────────────────────────────────────────────────────────────────

LABEL_TO_CATEGORY = {

    # ── 0: MALIGNANT ─────────────────────────────────────────────────────────
    # Cancers and pre-malignant lesions
    "actinic keratosis"                     : 0,
    "basal cell carcinoma"                  : 0,
    "basal cell carcinoma morpheiform"      : 0,
    "solid cystic basal cell carcinoma"     : 0,
    "squamous cell carcinoma"               : 0,
    "lentigo maligna"                       : 0,
    "malignant melanoma"                    : 0,
    "melanoma"                              : 0,
    "superficial spreading melanoma ssm"    : 0,
    "mycosis fungoides"                     : 0,
    "kaposi sarcoma"                        : 0,
    "langerhans cell histiocytosis"         : 0,
    "xeroderma pigmentosum"                 : 0,

    # ── 1: INFLAMMATORY ──────────────────────────────────────────────────────
    # Immune-mediated, non-infectious inflammation
    "allergic contact dermatitis"           : 1,
    "dyshidrotic eczema"                    : 1,
    "eczema"                                : 1,
    "erythema annulare centrifigum"         : 1,
    "erythema elevatum diutinum"            : 1,
    "erythema multiforme"                   : 1,
    "erythema nodosum"                      : 1,
    "fixed eruptions"                       : 1,
    "granuloma annulare"                    : 1,
    "lichen amyloidosis"                    : 1,
    "lichen planus"                         : 1,
    "lichen simplex"                        : 1,
    "livedo reticularis"                    : 1,
    "neurodermatitis"                       : 1,
    "neurotic excoriations"                 : 1,
    "neutrophilic dermatoses"               : 1,
    "photodermatoses"                       : 1,
    "pityriasis lichenoides chronica"       : 1,
    "pityriasis rosea"                      : 1,
    "pityriasis rubra pilaris"              : 1,
    "porokeratosis actinic"                 : 1,
    "porokeratosis of mibelli"              : 1,
    "prurigo nodularis"                     : 1,
    "psoriasis"                             : 1,
    "pustular psoriasis"                    : 1,
    "seborrheic dermatitis"                 : 1,
    "stasis edema"                          : 1,
    "stevens johnson syndrome"              : 1,
    "sun damaged skin"                      : 1,
    "urticaria"                             : 1,
    "drug eruption"                         : 1,
    "factitial dermatitis"                  : 1,
    "perioral dermatitis"                   : 1,

    # ── 2: VIRAL / PARASITIC ─────────────────────────────────────────────────
    # Infectious — viral and parasitic
    "lyme disease"                          : 2,
    "tick bite"                             : 2,
    "myiasis"                               : 2,
    "nematode infection"                    : 2,
    "pediculosis lids"                      : 2,
    "tungiasis"                             : 2,

    # ── 3: FUNGAL / INFECTIVE ────────────────────────────────────────────────
    # Bacterial, fungal, and ectoparasitic
    "scabies"                               : 3,
    "folliculitis"                          : 3,
    "paronychia"                            : 3,
    "granuloma pyogenic"                    : 3,
    "pyogenic granuloma"                    : 3,
    "behcets disease"                       : 3,

    # ── 4: PIGMENTARY ────────────────────────────────────────────────────────
    # Melanocyte disorders and pigmentation abnormalities
    "acanthosis nigricans"                  : 4,
    "drug induced pigmentary changes"       : 4,
    "incontinentia pigmenti"                : 4,
    "port wine stain"                       : 4,
    "urticaria pigmentosa"                  : 4,
    "vitiligo"                              : 4,
    "porphyria"                             : 4,
    "telangiectases"                        : 4,

    # ── 5: BENIGN ────────────────────────────────────────────────────────────
    # Non-cancerous growths, cysts, structural and hamartomatous lesions
    "becker nevus"                          : 5,
    "calcinosis cutis"                      : 5,
    "congenital nevus"                      : 5,
    "dermatofibroma"                        : 5,
    "disseminated actinic porokeratosis"    : 5,
    "epidermal nevus"                       : 5,
    "epidermolysis bullosa"                 : 5,
    "fordyce spots"                         : 5,
    "halo nevus"                            : 5,
    "juvenile xanthogranuloma"              : 5,
    "keloid"                                : 5,
    "keratosis pilaris"                     : 5,
    "lymphangioma"                          : 5,
    "milia"                                 : 5,
    "mucous cyst"                           : 5,
    "naevus comedonicus"                    : 5,
    "neurofibromatosis"                     : 5,
    "nevocytic nevus"                       : 5,
    "nevus sebaceous of jadassohn"          : 5,
    "papilomatosis confluentes and reticulate": 5,
    "pilar cyst"                            : 5,
    "pilomatricoma"                         : 5,
    "seborrheic keratosis"                  : 5,
    "striae"                                : 5,
    "syringoma"                             : 5,
    "tuberous sclerosis"                    : 5,
    "xanthomas"                             : 5,
    "aplasia cutis"                         : 5,
    "cheilitis"                             : 5,

    # ── 6: ACNEIFORM ─────────────────────────────────────────────────────────
    # Acne spectrum, follicular and sebaceous disorders
    "acne"                                  : 6,
    "acne vulgaris"                         : 6,
    "hidradenitis"                          : 6,
    "rhinophyma"                            : 6,
    "rosacea"                               : 6,

    # ── 7: AUTOIMMUNE ────────────────────────────────────────────────────────
    # Systemic autoimmune diseases with skin involvement
    "acquired autoimmune bullous diseaseherpes gestationis": 7,
    "dariers disease"                       : 7,
    "dermatomyositis"                       : 7,
    "ehlers danlos syndrome"                : 7,
    "hailey hailey disease"                 : 7,
    "ichthyosis vulgaris"                   : 7,
    "lupus erythematosus"                   : 7,
    "lupus subacute"                        : 7,
    "scleroderma"                           : 7,
    "scleromyxedema"                        : 7,

    # ── 8: OTHER ─────────────────────────────────────────────────────────────
    # Rare, multisystem, metabolic, or unclassifiable conditions
    "acrodermatitis enteropathica"          : 8,
    "mucinosis"                             : 8,
    "necrobiosis lipoidica"                 : 8,
    "sarcoidosis"                           : 8,
    "mucinosis"                             : 8,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Validation helper — run this to check all CSV labels are covered
# ─────────────────────────────────────────────────────────────────────────────

def validate_mapping(csv_path: str) -> None:
    """
    Cross-check every label in the CSV against LABEL_TO_CATEGORY.
    Prints unmapped labels so they can be assigned before training.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    csv_labels = set(df["label"].str.strip().str.lower().dropna().unique())
    mapped     = set(LABEL_TO_CATEGORY.keys())

    unmapped = csv_labels - mapped
    extra    = mapped - csv_labels

    print(f"CSV labels      : {len(csv_labels)}")
    print(f"Mapped labels   : {len(mapped)}")
    print(f"Unmapped in CSV : {len(unmapped)}")
    if unmapped:
        print("\n⚠️  UNMAPPED (need to add to LABEL_TO_CATEGORY):")
        for l in sorted(unmapped):
            print(f"    '{l}'")
    else:
        print("✅ All CSV labels are mapped!")

    if extra:
        print(f"\nℹ️  Keys in mapping not found in CSV (harmless):")
        for l in sorted(extra):
            print(f"    '{l}'")

    print("\nCategory distribution:")
    import collections
    counts = collections.Counter()
    for lbl in csv_labels:
        cat = LABEL_TO_CATEGORY.get(lbl, -1)
        counts[cat] += 1
    for cat_id in sorted(counts):
        name = CATEGORY_NAMES.get(cat_id, "UNMAPPED")
        print(f"  {cat_id}  {name:25s}: {counts[cat_id]:>4} labels")


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "/content/data/New folder/fitzpatrick17k.csv"
    validate_mapping(csv_path)
