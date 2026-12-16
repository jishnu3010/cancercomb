"""Six-category drug-combination evaluation and visualization package."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "CATEGORY_COUNT_COLUMNS",
    "CATEGORY_METRIC_COLUMNS",
    "evaluate_categories_from_arrays",
    "evaluate_from_exported_predictions",
    "plot_category_comparison",
    "run_category_evaluation",
]

_EXPORTS = {
    "CATEGORY_COUNT_COLUMNS": ("analysis.category_evaluation", "CATEGORY_COUNT_COLUMNS"),
    "CATEGORY_METRIC_COLUMNS": ("analysis.category_evaluation", "CATEGORY_METRIC_COLUMNS"),
    "evaluate_categories_from_arrays": ("analysis.category_evaluation", "evaluate_categories_from_arrays"),
    "evaluate_from_exported_predictions": ("analysis.category_evaluation", "evaluate_from_exported_predictions"),
    "run_category_evaluation": ("analysis.category_evaluation", "run_category_evaluation"),
    "plot_category_comparison": ("analysis.category_visualization", "plot_category_comparison"),
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
