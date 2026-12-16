"""Verified drug classification and order-independent six-category pair mapping."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "ALL_CATEGORY_LABELS",
    "DEFAULT_MAPPING_PATH",
    "DrugClassificationEntry",
    "REQUIRED_MAPPING_COLUMNS",
    "SIX_CATEGORIES",
    "UNCLASSIFIED_CATEGORY",
    "UNVERIFIED_CLASS",
    "VALID_DRUG_CLASSES",
    "VERIFIED_STATUS",
    "annotate_dataframe_categories",
    "annotate_records_categories",
    "classify_drug",
    "classify_drug_pair",
    "classify_drug_pair_from_classes",
    "extract_dataset_nscs",
    "load_drug_classification_mapping",
    "summarize_drug_classes",
    "summarize_pair_categories",
    "validate_mapping_against_dataset",
]

_CLASSIFY_NAMES = {
    "DEFAULT_MAPPING_PATH",
    "REQUIRED_MAPPING_COLUMNS",
    "UNVERIFIED_CLASS",
    "VALID_DRUG_CLASSES",
    "VERIFIED_STATUS",
    "DrugClassificationEntry",
    "classify_drug",
    "extract_dataset_nscs",
    "load_drug_classification_mapping",
    "summarize_drug_classes",
    "validate_mapping_against_dataset",
}

_PAIR_NAMES = {
    "ALL_CATEGORY_LABELS",
    "SIX_CATEGORIES",
    "UNCLASSIFIED_CATEGORY",
    "annotate_dataframe_categories",
    "annotate_records_categories",
    "classify_drug_pair",
    "classify_drug_pair_from_classes",
    "summarize_pair_categories",
}


def __getattr__(name: str) -> Any:
    if name in _CLASSIFY_NAMES:
        mod = importlib.import_module("drug_classification.classify_drugs")
        return getattr(mod, name)
    if name in _PAIR_NAMES:
        mod = importlib.import_module("drug_classification.pair_category")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
