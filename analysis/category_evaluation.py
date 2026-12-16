"""Category-wise evaluation integrating drug_classification with CancerCombo metrics & checkpoints."""

from __future__ import annotations

import os

for _k in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread, resolve_artifact_path, resolve_device

enforce_single_thread()

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from analysis.category_visualization import plot_category_comparison
from cancercombo import CancerCombo
from config import (
    RAW_FEATURE_STORE_PATH,
    get_scenario_scaler_path,
    get_scenario_split_path,
    load_config,
)
from dataset import (
    DrugComboDataset,
    extract_scenario_nscs,
    load_descriptor_scaler,
    load_dti_embeddings,
    load_nci60_gex,
    load_pathway_embeddings,
    load_precomputed_drug_features,
    normalize_clean_nsc,
    parse_dataframe_to_records,
)
from drug_classification.classify_drugs import (
    DEFAULT_MAPPING_PATH,
    DrugClassificationEntry,
    load_drug_classification_mapping,
    validate_mapping_against_dataset,
)
from drug_classification.pair_category import (
    SIX_CATEGORIES,
    UNCLASSIFIED_CATEGORY,
    annotate_records_categories,
)
from evaluate import (
    ModelEvaluator,
    build_artifact_context,
    compute_file_sha256,
    compute_lf_sha256,
    load_checkpoint_strictly,
    resolve_feature_store_path,
    verify_train_nsc_hash_consistency,
)
from logger import setup_logger
from metrics import (
    _validate_metric_arrays,
    calculate_metrics,
    verify_records_alignment,
)

CATEGORY_COUNT_COLUMNS: Tuple[str, ...] = (
    "category",
    "surface_count",
    "point_count",
    "fraction_of_surfaces",
    "unique_drug_pairs",
    "unique_cell_lines",
    "status",
    "min_surfaces_threshold",
    "statistical_note",
)

CATEGORY_METRIC_COLUMNS: Tuple[str, ...] = (
    "category",
    "status",
    "surface_count",
    "point_count",
    "unique_drug_pairs",
    "unique_cell_lines",
    "mse",
    "rmse",
    "mae",
    "r2",
    "pearson",
    "spearman",
    "top_k_precision",
    "top_k_recall",
    "top_k_hit_rate",
    "surface_rmse_mean",
    "surface_rmse_median",
    "surface_mae_mean",
    "surface_mae_median",
    "per_surface_top1_precision",
    "per_surface_top1_recall",
    "per_surface_top1_hit_rate",
    "per_surface_top2_precision",
    "per_surface_top2_recall",
    "per_surface_top2_hit_rate",
    "statistical_note",
)


def _canonical_unordered_pair(nsc_a: Any, nsc_b: Any) -> Tuple[str, str]:
    a = normalize_clean_nsc(nsc_a) or str(nsc_a).strip()
    b = normalize_clean_nsc(nsc_b) or str(nsc_b).strip()
    return (a, b) if a <= b else (b, a)


def _build_statistical_note(
    category: str,
    surface_count: int,
    unique_pairs: int,
    min_surfaces: int,
    *,
    zero_variance: bool = False,
) -> str:
    if surface_count == 0:
        return "Empty category (0 surfaces); all metrics withheld to avoid misleading values."
    if surface_count < min_surfaces:
        return (
            f"Insufficient samples ({surface_count} < min_surfaces={min_surfaces}); "
            "all metrics withheld to avoid unstable estimates."
        )
    notes: List[str] = []
    if surface_count < 30 or unique_pairs < 10:
        notes.append(
            f"Small sample group (n_surfaces={surface_count}, n_pairs={unique_pairs}); "
            "interpret correlation and R2 with wide uncertainty."
        )
    if zero_variance:
        notes.append("Target viability variance near zero; R2/Pearson/Spearman withheld (NaN).")
    if category == UNCLASSIFIED_CATEGORY:
        notes.append("Contains drug pairs with unverified or unknown NSC classifications.")
    return " ".join(notes) if notes else "Sufficient sample size for category-level evaluation."


def evaluate_categories_from_arrays(
    preds: np.ndarray,
    trues: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    mapping: Optional[Mapping[str, DrugClassificationEntry]] = None,
    *,
    min_surfaces: int = 5,
    top_k_ratio: float = 0.1,
    verify_alignment: bool = True,
    include_unclassified: bool = True,
) -> Dict[str, Any]:
    """Compute six-category metrics, counts, and aligned predictions from (N, 4, 4) arrays."""
    if min_surfaces < 1:
        raise ValueError(f"min_surfaces must be >= 1, got {min_surfaces}.")

    pred_arr, true_arr = _validate_metric_arrays(preds, trues)
    if pred_arr.ndim != 3 or pred_arr.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected (N, 4, 4) viability surface arrays, got preds={pred_arr.shape}, trues={true_arr.shape}."
        )
    if len(records) != len(pred_arr):
        raise ValueError(
            f"Record count ({len(records)}) does not match prediction surface count ({len(pred_arr)})."
        )
    if verify_alignment:
        verify_records_alignment(true_arr, records)

    active_mapping = mapping if mapping is not None else load_drug_classification_mapping()
    annotations = annotate_records_categories(records, active_mapping)

    n_total = len(records)
    categories_per_row = [ann["pair_category"] for ann in annotations]

    # Build aligned per-surface prediction DataFrame
    pred_rows: List[Dict[str, Any]] = []
    for idx, (rec, ann) in enumerate(zip(records, annotations)):
        nsc_a = normalize_clean_nsc(rec.get("nsc_a", rec.get("Drug1_NSC", "")))
        nsc_b = normalize_clean_nsc(rec.get("nsc_b", rec.get("Drug2_NSC", "")))
        name_a = active_mapping[nsc_a].drug_name if nsc_a in active_mapping else str(rec.get("drug_name_a", ""))
        name_b = active_mapping[nsc_b].drug_name if nsc_b in active_mapping else str(rec.get("drug_name_b", ""))
        p_mat = pred_arr[idx]
        t_mat = true_arr[idx]
        s_mse = float(np.mean((p_mat - t_mat) ** 2))
        s_rmse = float(np.sqrt(s_mse))
        s_mae = float(np.mean(np.abs(p_mat - t_mat)))
        row: Dict[str, Any] = {
            "sample_index": idx,
            "nsc_a": nsc_a,
            "nsc_b": nsc_b,
            "drug_a_name": name_a,
            "drug_b_name": name_b,
            "drug_a_class": ann["drug_a_class"],
            "drug_b_class": ann["drug_b_class"],
            "pair_category": ann["pair_category"],
            "cell_line": str(rec.get("cell_line_name", rec.get("Sample", ""))).strip(),
            "mean_pred_viability": float(np.mean(p_mat)),
            "mean_true_viability": float(np.mean(t_mat)),
            "surface_mse": s_mse,
            "surface_rmse": s_rmse,
            "surface_mae": s_mae,
        }
        for r in range(4):
            for c in range(4):
                row[f"Pred_V_d1_{r}_d2_{c}"] = float(p_mat[r, c])
                row[f"True_V_d1_{r}_d2_{c}"] = float(t_mat[r, c])
        pred_rows.append(row)
    predictions_df = pd.DataFrame(pred_rows)

    category_order: List[str] = list(SIX_CATEGORIES)
    has_unclassified = any(cat == UNCLASSIFIED_CATEGORY for cat in categories_per_row)
    if include_unclassified or has_unclassified:
        category_order.append(UNCLASSIFIED_CATEGORY)

    cat_to_indices: Dict[str, List[int]] = {cat: [] for cat in category_order}
    for idx, cat in enumerate(categories_per_row):
        cat_to_indices.setdefault(cat, []).append(idx)

    count_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []

    for cat in category_order:
        idxs = cat_to_indices.get(cat, [])
        n_surf = len(idxs)
        n_points = n_surf * 16
        frac = float(n_surf / n_total) if n_total > 0 else 0.0

        unique_pairs = len(
            {
                _canonical_unordered_pair(
                    records[i].get("nsc_a", records[i].get("Drug1_NSC", "")),
                    records[i].get("nsc_b", records[i].get("Drug2_NSC", "")),
                )
                for i in idxs
            }
        )
        unique_cells = len(
            {
                str(records[i].get("cell_line_name", records[i].get("Sample", ""))).strip()
                for i in idxs
            }
        )

        if n_surf == 0:
            status = "empty"
            zero_var = False
            computed: Optional[Dict[str, float]] = None
        elif n_surf < min_surfaces:
            status = "insufficient_samples"
            zero_var = False
            computed = None
        else:
            status = "ok"
            sub_pred = pred_arr[idxs]
            sub_true = true_arr[idxs]
            zero_var = bool(np.std(sub_true.ravel()) < 1e-9)
            computed = calculate_metrics(sub_pred, sub_true, top_k_ratio=top_k_ratio)
            if zero_var:
                computed["r2"] = float("nan")
                computed["pearson"] = float("nan")
                computed["spearman"] = float("nan")

        note = _build_statistical_note(
            cat,
            n_surf,
            unique_pairs,
            min_surfaces,
            zero_variance=zero_var,
        )

        count_rows.append(
            {
                "category": cat,
                "surface_count": n_surf,
                "point_count": n_points,
                "fraction_of_surfaces": frac,
                "unique_drug_pairs": unique_pairs,
                "unique_cell_lines": unique_cells,
                "status": status,
                "min_surfaces_threshold": min_surfaces,
                "statistical_note": note,
            }
        )

        metric_row: Dict[str, Any] = {col: np.nan for col in CATEGORY_METRIC_COLUMNS}
        metric_row.update(
            {
                "category": cat,
                "status": status,
                "surface_count": n_surf,
                "point_count": n_points,
                "unique_drug_pairs": unique_pairs,
                "unique_cell_lines": unique_cells,
                "statistical_note": note,
            }
        )
        if computed is not None:
            for col in (
                "mse",
                "rmse",
                "mae",
                "r2",
                "pearson",
                "spearman",
                "top_k_precision",
                "top_k_recall",
                "top_k_hit_rate",
                "surface_rmse_mean",
                "surface_rmse_median",
                "surface_mae_mean",
                "surface_mae_median",
                "per_surface_top1_precision",
                "per_surface_top1_recall",
                "per_surface_top1_hit_rate",
                "per_surface_top2_precision",
                "per_surface_top2_recall",
                "per_surface_top2_hit_rate",
            ):
                metric_row[col] = float(computed[col])
        metric_rows.append(metric_row)

    counts_df = pd.DataFrame(count_rows, columns=list(CATEGORY_COUNT_COLUMNS))
    metrics_df = pd.DataFrame(metric_rows, columns=list(CATEGORY_METRIC_COLUMNS))
    overall_metrics = calculate_metrics(pred_arr, true_arr, top_k_ratio=top_k_ratio)

    return {
        "overall_metrics": overall_metrics,
        "counts_df": counts_df,
        "metrics_df": metrics_df,
        "predictions_df": predictions_df,
    }


def _save_category_outputs(
    result: Dict[str, Any],
    output_dir: os.PathLike | str,
    *,
    plot_title: Optional[str] = None,
) -> Dict[str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "category_metrics.csv"
    counts_path = out_dir / "category_counts.csv"
    predictions_path = out_dir / "category_predictions.csv"
    plot_path = out_dir / "category_comparison.png"

    result["metrics_df"].to_csv(metrics_path, index=False)
    result["counts_df"].to_csv(counts_path, index=False)
    result["predictions_df"].to_csv(predictions_path, index=False)
    plot_category_comparison(
        metrics_path,
        counts_path,
        plot_path,
        title=plot_title,
    )
    return {
        "metrics_csv": metrics_path,
        "counts_csv": counts_path,
        "predictions_csv": predictions_path,
        "comparison_png": plot_path,
    }


def evaluate_from_exported_predictions(
    predictions_csv: os.PathLike | str,
    *,
    mapping_csv: os.PathLike | str = DEFAULT_MAPPING_PATH,
    output_dir: os.PathLike | str = "results/drug_category_analysis",
    min_surfaces: int = 5,
    top_k_ratio: float = 0.1,
    max_samples: Optional[int] = None,
    plot_title: Optional[str] = None,
) -> Dict[str, Any]:
    """Run six-category evaluation directly on a CSV exported by export_scenario_predictions.py."""
    df = pd.read_csv(
        predictions_csv,
        dtype={"Drug1_NSC": str, "Drug2_NSC": str, "Cell_Line": str},
    )
    if max_samples is not None and max_samples > 0:
        df = df.head(max_samples).copy()
    if df.empty:
        raise ValueError(f"Exported predictions CSV '{predictions_csv}' contains no rows.")
    pred_cols = [f"Pred_V_d1_{r}_d2_{c}" for r in range(4) for c in range(4)]
    true_cols = [f"True_V_d1_{r}_d2_{c}" for r in range(4) for c in range(4)]
    missing = [c for c in ("Drug1_NSC", "Drug2_NSC", "Cell_Line", *pred_cols, *true_cols) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Exported predictions CSV '{predictions_csv}' missing required columns: {missing[:8]}"
        )

    preds = df[pred_cols].to_numpy(dtype=np.float64).reshape(-1, 4, 4)
    trues = df[true_cols].to_numpy(dtype=np.float64).reshape(-1, 4, 4)
    records = [
        {
            "nsc_a": row["Drug1_NSC"],
            "nsc_b": row["Drug2_NSC"],
            "cell_line_name": row["Cell_Line"],
            "viability_matrix": trues[idx],
        }
        for idx, row in enumerate(df[["Drug1_NSC", "Drug2_NSC", "Cell_Line"]].to_dict("records"))
    ]

    mapping = load_drug_classification_mapping(mapping_csv)
    result = evaluate_categories_from_arrays(
        preds,
        trues,
        records,
        mapping,
        min_surfaces=min_surfaces,
        top_k_ratio=top_k_ratio,
        verify_alignment=True,
    )
    paths = _save_category_outputs(result, output_dir, plot_title=plot_title)
    result["output_paths"] = paths
    return result


def run_category_evaluation(
    checkpoint_path: str = "checkpoints/drugcell_crossattention/cancercombo_best.ckpt",
    config_path: str = "config.yaml",
    scenario: int = 3,
    split_type: str = "test",
    mapping_csv: str = str(DEFAULT_MAPPING_PATH),
    output_dir: str = "results/drug_category_analysis",
    batch_size: Optional[int] = None,
    max_samples: Optional[int] = None,
    min_surfaces: int = 5,
    top_k_ratio: float = 0.1,
    allow_legacy: bool = False,
    feature_store_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single trained checkpoint across all six drug-combination categories."""
    logger = setup_logger("CategoryEvaluator")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Requested checkpoint missing: {checkpoint_path}")

    m_config, t_config = load_config(config_path)
    device = str(resolve_device(getattr(t_config, "device", None)))
    eval_batch_size = int(batch_size) if batch_size is not None else int(getattr(t_config, "batch_size", 128))

    split_path = get_scenario_split_path(scenario)
    split_df = pd.read_csv(split_path)
    split_map = {"train": 1, "val": 2, "test": 3}
    if split_type in split_map:
        eval_df = split_df[split_df["split"] == split_map[split_type]].copy()
    elif split_type == "all":
        eval_df = split_df.copy()
    else:
        raise ValueError(f"Unsupported split_type {split_type!r}. Choose from train, val, test, all.")

    if eval_df.empty:
        raise ValueError(f"No rows found for split_type={split_type!r} in '{split_path}'.")
    if max_samples is not None and max_samples > 0:
        eval_df = eval_df.head(max_samples).copy()

    gex_path = "data/features/NCI-60_landmark_gex.csv"
    cell_features = load_nci60_gex(gex_path, target_dim=m_config.cell_in_dim)
    records = parse_dataframe_to_records(eval_df, known_gex_dict=cell_features)

    mapping = load_drug_classification_mapping(mapping_csv)
    eval_nscs = {
        normalize_clean_nsc(r.get(k, ""))
        for r in records
        for k in ("nsc_a", "nsc_b")
        if normalize_clean_nsc(r.get(k, ""))
    }
    validate_mapping_against_dataset(mapping, eval_nscs, raise_on_missing=False, raise_on_unverified=False)

    dti_path = resolve_artifact_path(
        getattr(m_config, "dti_path", "data/drug_target_embeddings_2048.xlsx"),
        ("data/drug_target_embeddings_2048.xlsx", "data/drug_target_embeddings_2048.csv"),
    )
    dti_store = load_dti_embeddings(dti_path)
    pathway_path = resolve_artifact_path(
        getattr(m_config, "pathway_path", "data/drug_pathway_embeddings.xlsx"),
        (
            "data/drug_pathway_embeddings.xlsx",
            "data/drug_pathway_embeddings.csv",
            "data/drug_pathway_embeddings_16.xlsx",
            "data/drug_pathway_embeddings_16.csv",
        ),
    )
    pathway_store = load_pathway_embeddings(pathway_path)
    resolved_feature_store = resolve_feature_store_path(checkpoint_path, feature_store_path)
    drug_features = load_precomputed_drug_features(resolved_feature_store, config=m_config)

    train_nscs, _, _ = extract_scenario_nscs(split_df)
    scaler_path = get_scenario_scaler_path(os.path.dirname(checkpoint_path), scenario)
    desc_scaler = load_descriptor_scaler(scaler_path, train_nsc_ids=train_nscs)
    nsc_hashes = verify_train_nsc_hash_consistency(scaler_path, train_nscs)

    model = CancerCombo(m_config)
    expected_context = build_artifact_context(
        m_config,
        scenario=scenario,
        split_path=split_path,
        train_nsc_ids=train_nscs,
        feature_store_path=resolved_feature_store,
        scaler_path=scaler_path,
        dti_path=dti_path,
        pathway_path=pathway_path,
        gex_path=gex_path,
        fold=getattr(t_config, "fold", None),
    )
    loaded_ckpt = load_checkpoint_strictly(
        model,
        checkpoint_path,
        config=m_config,
        device=device,
        expected_context=expected_context,
        allow_legacy=allow_legacy,
    )

    dataset = DrugComboDataset(
        records,
        cell_features,
        drug_feature_store=drug_features,
        descriptor_scaler=desc_scaler,
        feature_store_path=resolved_feature_store,
        dti_store=dti_store,
        pathway_store=pathway_store,
    )
    dataloader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)

    evaluator = ModelEvaluator(device=device)
    preds, trues = evaluator._collect_predictions(model, dataloader)

    result = evaluate_categories_from_arrays(
        preds,
        trues,
        records,
        mapping,
        min_surfaces=min_surfaces,
        top_k_ratio=top_k_ratio,
        verify_alignment=True,
    )
    title = f"DoseWeave Six-Category Evaluation — Scenario {scenario} ({split_type}, n={len(records):,})"
    paths = _save_category_outputs(result, output_dir, plot_title=title)
    result["output_paths"] = paths
    result["provenance"] = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "checkpoint_epoch": loaded_ckpt.get("epoch") if isinstance(loaded_ckpt, dict) else None,
        "feature_store_path": resolved_feature_store,
        "feature_store_sha256": expected_context.get("molecular_feature_store_hash"),
        "scaler_path": scaler_path,
        "scaler_sha256": expected_context.get("descriptor_scaler_hash"),
        "split_path": split_path,
        "split_raw_sha256": expected_context.get("split_sha256"),
        "split_lf_sha256": compute_lf_sha256(split_path),
        "dti_path": dti_path,
        "dti_sha256": expected_context.get("dti_feature_store_hash"),
        "pathway_path": pathway_path,
        "pathway_sha256": expected_context.get("pathway_feature_store_hash"),
        "gex_path": gex_path,
        "gex_sha256": expected_context.get("gex_feature_store_hash"),
        "config_hash": expected_context.get("config_hash"),
        "code_revision": expected_context.get("code_revision"),
        "scaler_comma_train_nsc_hash": nsc_hashes["scaler_comma_hash"],
        "checkpoint_newline_train_nsc_hash": nsc_hashes["checkpoint_newline_hash"],
        "device": device,
        "inference_seconds": float(getattr(evaluator, "inference_seconds", 0.0) or 0.0),
    }

    logger.info(f"Six-category evaluation saved to '{output_dir}':")
    for _, row in result["metrics_df"].iterrows():
        logger.info(
            f"  {row['category']:28s} | status={row['status']} | n={int(row['surface_count'])} | "
            f"RMSE={row['rmse']:.4f} | MAE={row['mae']:.4f} | Pearson={row['pearson']:.4f}"
            if pd.notna(row["rmse"])
            else f"  {row['category']:28s} | status={row['status']} | n={int(row['surface_count'])} | metrics=WITHHELD"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CancerCombo checkpoint across six drug-combination categories."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/drugcell_crossattention/cancercombo_best.ckpt",
        help="Path to trained model checkpoint (.ckpt)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--scenario",
        type=int,
        default=3,
        choices=[1, 2, 3],
        help="Scenario split number (1, 2, or 3; default: 3)",
    )
    parser.add_argument(
        "--split_type",
        type=str,
        default="test",
        choices=["test", "val", "train", "all"],
        help="Split partition to evaluate (default: test)",
    )
    parser.add_argument(
        "--mapping_csv",
        type=str,
        default=str(DEFAULT_MAPPING_PATH),
        help="Path to drug_class_mapping.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/drug_category_analysis",
        help="Directory to write category CSVs and comparison plot",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Optional evaluation batch size override",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional maximum number of surfaces for quick smoke runs",
    )
    parser.add_argument(
        "--min_surfaces",
        type=int,
        default=5,
        help="Minimum surface count required before computing category metrics (default: 5)",
    )
    parser.add_argument(
        "--top_k_ratio",
        type=float,
        default=0.1,
        help="Global Top-K ratio passed to metrics.calculate_metrics (default: 0.1)",
    )
    parser.add_argument(
        "--feature_store",
        type=str,
        default=None,
        help="Optional explicit path to precomputed molecular feature store (.pt)",
    )
    parser.add_argument(
        "--allow_legacy_checkpoint",
        action="store_true",
        help="Allow legacy checkpoints missing full provenance metadata",
    )
    parser.add_argument(
        "--predictions_csv",
        type=str,
        default=None,
        help="Optional pre-exported predictions CSV from export_scenario_predictions.py (skips model inference)",
    )
    args = parser.parse_args()

    if args.predictions_csv:
        evaluate_from_exported_predictions(
            args.predictions_csv,
            mapping_csv=args.mapping_csv,
            output_dir=args.output_dir,
            min_surfaces=args.min_surfaces,
            top_k_ratio=args.top_k_ratio,
            max_samples=args.max_samples,
        )
    else:
        run_category_evaluation(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            scenario=args.scenario,
            split_type=args.split_type,
            mapping_csv=args.mapping_csv,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            min_surfaces=args.min_surfaces,
            top_k_ratio=args.top_k_ratio,
            allow_legacy=args.allow_legacy_checkpoint,
            feature_store_path=args.feature_store,
        )


if __name__ == "__main__":
    main()
