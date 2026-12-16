"""Drug classification loader, schema validator, and dataset-NSC audit CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dataset import normalize_clean_nsc

VALID_DRUG_CLASSES = ("Chemotherapy", "Targeted", "Other")
VERIFIED_STATUS = "verified"
UNVERIFIED_CLASS = "Unverified"
REQUIRED_MAPPING_COLUMNS = (
    "nsc_id",
    "drug_name",
    "drug_class",
    "source",
    "verification_status",
)
DEFAULT_MAPPING_PATH = Path(__file__).resolve().parent / "drug_class_mapping.csv"


@dataclass(frozen=True)
class DrugClassificationEntry:
    """Single drug classification record loaded from drug_class_mapping.csv."""

    nsc_id: str
    drug_name: str
    drug_class: str
    source: str
    verification_status: str

    @property
    def is_verified(self) -> bool:
        """Return True only when verification_status is 'verified' and drug_class is valid."""
        return (
            self.verification_status.strip().lower() == VERIFIED_STATUS
            and self.drug_class in VALID_DRUG_CLASSES
        )


def _clean_cell(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    if pd.isna(val):
        return ""
    return str(val).strip()


def load_drug_classification_mapping(
    mapping_path: Optional[os.PathLike | str] = None,
    *,
    strict: bool = True,
) -> Dict[str, DrugClassificationEntry]:
    """Load and validate drug_class_mapping.csv keyed by normalized NSC ID.

    Args:
        mapping_path: Path to CSV file; defaults to package drug_class_mapping.csv.
        strict: If True, raise ValueError on invalid drug_class values for verified rows.

    Raises:
        FileNotFoundError: If mapping_path does not exist.
        ValueError: On missing columns, empty/duplicate NSC IDs, or invalid classes in strict mode.
    """
    path = Path(mapping_path) if mapping_path is not None else DEFAULT_MAPPING_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Drug classification mapping CSV not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED_MAPPING_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Drug classification mapping '{path}' is missing required columns: {missing_cols}"
        )

    mapping: Dict[str, DrugClassificationEntry] = {}
    for row_idx, row in df.iterrows():
        raw_nsc = _clean_cell(row["nsc_id"])
        norm_nsc = normalize_clean_nsc(raw_nsc)
        if not norm_nsc:
            raise ValueError(f"Empty or invalid nsc_id at row {row_idx} in '{path}': {raw_nsc!r}")
        if norm_nsc in mapping:
            raise ValueError(
                f"Duplicate normalized nsc_id '{norm_nsc}' found in '{path}' (row {row_idx})."
            )

        drug_name = _clean_cell(row["drug_name"])
        drug_class = _clean_cell(row["drug_class"])
        source = _clean_cell(row["source"])
        verification_status = _clean_cell(row["verification_status"]).lower()

        if verification_status == VERIFIED_STATUS:
            if drug_class not in VALID_DRUG_CLASSES:
                raise ValueError(
                    f"Invalid drug_class {drug_class!r} for verified NSC '{norm_nsc}' in '{path}'. "
                    f"Expected one of {VALID_DRUG_CLASSES}."
                )
            if not source:
                raise ValueError(
                    f"Verified NSC '{norm_nsc}' in '{path}' must preserve a non-empty pharmacological source."
                )
        elif strict and drug_class and drug_class not in (*VALID_DRUG_CLASSES, UNVERIFIED_CLASS):
            raise ValueError(
                f"Invalid drug_class {drug_class!r} for NSC '{norm_nsc}' in '{path}'. "
                f"Expected one of {VALID_DRUG_CLASSES} or '{UNVERIFIED_CLASS}'."
            )

        mapping[norm_nsc] = DrugClassificationEntry(
            nsc_id=norm_nsc,
            drug_name=drug_name,
            drug_class=drug_class,
            source=source,
            verification_status=verification_status,
        )

    return mapping


def classify_drug(
    nsc_id: Any,
    mapping: Mapping[str, DrugClassificationEntry],
) -> str:
    """Return verified drug class ('Chemotherapy', 'Targeted', 'Other') or 'Unverified'.

    Unknown NSC IDs, empty IDs, missing classes, or unverified rows never silently
    fall back to 'Other'.
    """
    norm_nsc = normalize_clean_nsc(nsc_id)
    if not norm_nsc:
        return UNVERIFIED_CLASS
    entry = mapping.get(norm_nsc)
    if entry is None or not entry.is_verified:
        return UNVERIFIED_CLASS
    return entry.drug_class


def extract_dataset_nscs(
    split_csv: os.PathLike | str,
    nsc_a_col: str = "nsc_a",
    nsc_b_col: str = "nsc_b",
) -> Set[str]:
    """Extract sorted set of unique normalized NSC IDs from a dataset split CSV."""
    df = pd.read_csv(split_csv, usecols=[nsc_a_col, nsc_b_col], dtype=str, keep_default_na=False)
    nscs_a = {normalize_clean_nsc(v) for v in df[nsc_a_col].tolist()}
    nscs_b = {normalize_clean_nsc(v) for v in df[nsc_b_col].tolist()}
    nscs = (nscs_a | nscs_b) - {""}
    return nscs


def validate_mapping_against_dataset(
    mapping: Mapping[str, DrugClassificationEntry],
    dataset_nscs: Iterable[Any],
    *,
    raise_on_missing: bool = True,
    raise_on_unverified: bool = False,
) -> Dict[str, Any]:
    """Validate mapping coverage against an iterable of dataset NSC IDs."""
    normalized_dataset = sorted(
        {normalize_clean_nsc(x) for x in dataset_nscs if normalize_clean_nsc(x)},
        key=lambda s: (int(s) if s.isdigit() else sys.maxsize, s),
    )
    dataset_set = set(normalized_dataset)
    mapping_set = set(mapping.keys())

    missing_in_mapping = sorted(dataset_set - mapping_set)
    extra_in_mapping = sorted(mapping_set - dataset_set)
    unverified_in_dataset = sorted(
        nsc for nsc in dataset_set if nsc in mapping and not mapping[nsc].is_verified
    )

    if raise_on_missing and missing_in_mapping:
        raise ValueError(
            f"{len(missing_in_mapping)} dataset NSC IDs are missing from drug classification mapping: "
            f"{missing_in_mapping}"
        )
    if raise_on_unverified and unverified_in_dataset:
        raise ValueError(
            f"{len(unverified_in_dataset)} dataset NSC IDs are unverified in mapping: "
            f"{unverified_in_dataset}"
        )

    return {
        "dataset_nsc_count": len(dataset_set),
        "mapping_nsc_count": len(mapping_set),
        "covered_count": len(dataset_set & mapping_set),
        "missing_in_mapping": missing_in_mapping,
        "extra_in_mapping": extra_in_mapping,
        "unverified_in_dataset": unverified_in_dataset,
    }


def summarize_drug_classes(
    mapping: Mapping[str, DrugClassificationEntry],
    dataset_nscs: Optional[Iterable[Any]] = None,
) -> Dict[str, int]:
    """Count drugs per class (including Unverified) across mapping or dataset NSC subset."""
    counts: Dict[str, int] = {cls: 0 for cls in VALID_DRUG_CLASSES}
    counts[UNVERIFIED_CLASS] = 0

    keys: Sequence[str]
    if dataset_nscs is None:
        keys = list(mapping.keys())
    else:
        keys = sorted({normalize_clean_nsc(x) for x in dataset_nscs if normalize_clean_nsc(x)})

    for nsc in keys:
        cls = classify_drug(nsc, mapping)
        counts[cls] = counts.get(cls, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and summarize verified NSC drug classifications against a split CSV."
    )
    parser.add_argument(
        "--mapping_csv",
        type=str,
        default=str(DEFAULT_MAPPING_PATH),
        help="Path to drug_class_mapping.csv",
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default="data/splits/scenario3_drug_60_20_20.csv",
        help="Split CSV to validate NSC coverage against",
    )
    parser.add_argument(
        "--output_summary_csv",
        type=str,
        default=None,
        help="Optional path to write per-class drug counts CSV",
    )
    args = parser.parse_args()

    mapping = load_drug_classification_mapping(args.mapping_csv)
    dataset_nscs = extract_dataset_nscs(args.split_csv) if os.path.exists(args.split_csv) else None
    summary = summarize_drug_classes(mapping, dataset_nscs=dataset_nscs)

    print(f"Loaded {len(mapping)} drugs from '{args.mapping_csv}'.")
    if dataset_nscs is not None:
        audit = validate_mapping_against_dataset(mapping, dataset_nscs, raise_on_missing=True)
        print(
            f"Validated against '{args.split_csv}': {audit['covered_count']}/{audit['dataset_nsc_count']} "
            f"dataset NSCs covered | extra={len(audit['extra_in_mapping'])} | "
            f"unverified={len(audit['unverified_in_dataset'])}"
        )
    for cls, cnt in summary.items():
        print(f"  {cls:15s}: {cnt}")

    if args.output_summary_csv:
        out_path = Path(args.output_summary_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{"drug_class": k, "drug_count": v} for k, v in summary.items()]
        ).to_csv(out_path, index=False)
        print(f"Saved drug class summary CSV to '{out_path}'.")


if __name__ == "__main__":
    main()
