"""Order-independent six-category drug-combination pair classifier."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from drug_classification.classify_drugs import (
    UNVERIFIED_CLASS,
    VALID_DRUG_CLASSES,
    DrugClassificationEntry,
    classify_drug,
)

SIX_CATEGORIES: Tuple[str, ...] = (
    "Chemotherapy–Chemotherapy",
    "Chemotherapy–Targeted",
    "Chemotherapy–Other",
    "Targeted–Targeted",
    "Targeted–Other",
    "Other–Other",
)
UNCLASSIFIED_CATEGORY = "Unclassified"
ALL_CATEGORY_LABELS: Tuple[str, ...] = SIX_CATEGORIES + (UNCLASSIFIED_CATEGORY,)

_CLASS_ORDER: Dict[str, int] = {
    "Chemotherapy": 0,
    "Targeted": 1,
    "Other": 2,
}


def classify_drug_pair_from_classes(
    class_a: Optional[str],
    class_b: Optional[str],
) -> str:
    """Classify a drug pair into one of six order-independent categories or 'Unclassified'.

    Both (Chemotherapy, Targeted) and (Targeted, Chemotherapy) produce
    'Chemotherapy–Targeted'. Any missing, invalid, or unverified class produces
    'Unclassified'.
    """
    ca = str(class_a).strip() if class_a is not None else ""
    cb = str(class_b).strip() if class_b is not None else ""
    if ca not in VALID_DRUG_CLASSES or cb not in VALID_DRUG_CLASSES:
        return UNCLASSIFIED_CATEGORY

    ordered = sorted((ca, cb), key=lambda c: _CLASS_ORDER[c])
    return f"{ordered[0]}–{ordered[1]}"


def classify_drug_pair(
    nsc_a: Any,
    nsc_b: Any,
    mapping: Mapping[str, DrugClassificationEntry],
) -> str:
    """Classify an (nsc_a, nsc_b) pair order-independently using verified drug classes."""
    class_a = classify_drug(nsc_a, mapping)
    class_b = classify_drug(nsc_b, mapping)
    if class_a == UNVERIFIED_CLASS or class_b == UNVERIFIED_CLASS:
        return UNCLASSIFIED_CATEGORY
    return classify_drug_pair_from_classes(class_a, class_b)


def annotate_records_categories(
    records: Sequence[Mapping[str, Any]],
    mapping: Mapping[str, DrugClassificationEntry],
) -> List[Dict[str, str]]:
    """Return aligned per-record drug classes and pair categories for record dicts."""
    annotations: List[Dict[str, str]] = []
    for rec in records:
        nsc_a = rec.get("nsc_a", rec.get("Drug1_NSC", ""))
        nsc_b = rec.get("nsc_b", rec.get("Drug2_NSC", ""))
        class_a = classify_drug(nsc_a, mapping)
        class_b = classify_drug(nsc_b, mapping)
        category = classify_drug_pair_from_classes(class_a, class_b)
        annotations.append(
            {
                "drug_a_class": class_a,
                "drug_b_class": class_b,
                "pair_category": category,
            }
        )
    return annotations


def annotate_dataframe_categories(
    df: pd.DataFrame,
    mapping: Mapping[str, DrugClassificationEntry],
    nsc_a_col: str = "nsc_a",
    nsc_b_col: str = "nsc_b",
) -> pd.DataFrame:
    """Return a copy of df with drug_a_class, drug_b_class, and pair_category columns."""
    out = df.copy()
    classes_a = [classify_drug(v, mapping) for v in out[nsc_a_col].tolist()]
    classes_b = [classify_drug(v, mapping) for v in out[nsc_b_col].tolist()]
    categories = [
        classify_drug_pair_from_classes(ca, cb) for ca, cb in zip(classes_a, classes_b)
    ]
    out["drug_a_class"] = classes_a
    out["drug_b_class"] = classes_b
    out["pair_category"] = categories
    return out


def summarize_pair_categories(
    categories: Sequence[str],
    *,
    include_unclassified: bool = True,
) -> Dict[str, int]:
    """Count rows per category in canonical six-category order."""
    labels = ALL_CATEGORY_LABELS if include_unclassified else SIX_CATEGORIES
    counts = {label: 0 for label in labels}
    for cat in categories:
        if cat in counts:
            counts[cat] += 1
        elif include_unclassified:
            counts[UNCLASSIFIED_CATEGORY] += 1
    return counts
