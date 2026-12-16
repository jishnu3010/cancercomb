"""Visualization utilities for six-category drug-combination evaluation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from drug_classification.pair_category import SIX_CATEGORIES, UNCLASSIFIED_CATEGORY

_SHORT_LABELS = {
    "Chemotherapy–Chemotherapy": "Chemo–Chemo",
    "Chemotherapy–Targeted": "Chemo–Targeted",
    "Chemotherapy–Other": "Chemo–Other",
    "Targeted–Targeted": "Targeted–Targeted",
    "Targeted–Other": "Targeted–Other",
    "Other–Other": "Other–Other",
    "Unclassified": "Unclassified",
}


def _ordered_frame(df: pd.DataFrame) -> pd.DataFrame:
    order = list(SIX_CATEGORIES)
    if UNCLASSIFIED_CATEGORY in set(df["category"].astype(str)):
        uncl_rows = df[df["category"] == UNCLASSIFIED_CATEGORY]
        if not uncl_rows.empty and int(uncl_rows["surface_count"].iloc[0]) > 0:
            order.append(UNCLASSIFIED_CATEGORY)
    ordered = df.set_index("category").reindex(order).reset_index()
    return ordered


def _annotate_missing_bars(ax, x_positions, statuses, y_fallback=0.0):
    for x, status in zip(x_positions, statuses):
        if status != "ok":
            label = "Empty" if status == "empty" else "Insuff."
            ax.text(
                x,
                y_fallback,
                label,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#7f1d1d",
                fontweight="bold",
                rotation=90,
            )


def plot_category_comparison(
    metrics_csv: os.PathLike | str,
    counts_csv: os.PathLike | str,
    output_png: os.PathLike | str = "results/drug_category_analysis/category_comparison.png",
    *,
    title: Optional[str] = None,
) -> Path:
    """Generate a 4-panel category comparison figure from category_metrics.csv and category_counts.csv."""
    metrics_df = _ordered_frame(pd.read_csv(metrics_csv))
    counts_df = _ordered_frame(pd.read_csv(counts_csv))

    categories = metrics_df["category"].astype(str).tolist()
    short_labels = [_SHORT_LABELS.get(c, c) for c in categories]
    x = np.arange(len(categories))
    statuses = metrics_df["status"].astype(str).tolist()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.subplots_adjust(hspace=0.40, wspace=0.26, top=0.88, bottom=0.14)

    # Panel A: Sample Counts
    ax_a = axes[0, 0]
    counts = counts_df["surface_count"].fillna(0).astype(int).to_numpy()
    pair_counts = counts_df["unique_drug_pairs"].fillna(0).astype(int).to_numpy()
    bars_a = ax_a.bar(x, counts, color="#2563eb", edgecolor="#1e3a8a", width=0.62)
    ax_a.set_title("A. Evaluated Surface Counts by Category", fontsize=11, fontweight="bold")
    ax_a.set_ylabel("Number of 4×4 Surfaces")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=8.5)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    max_cnt = max(int(counts.max()), 1)
    ax_a.set_ylim(0, max_cnt * 1.18)
    for bar, cnt, npairs in zip(bars_a, counts, pair_counts):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_cnt * 0.015,
            f"{cnt:,}\n({npairs:,} pairs)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel B: Error Metrics (RMSE & MAE)
    ax_b = axes[0, 1]
    rmse = pd.to_numeric(metrics_df["rmse"], errors="coerce").to_numpy()
    mae = pd.to_numeric(metrics_df["mae"], errors="coerce").to_numpy()
    w = 0.36
    ax_b.bar(x - w / 2, np.nan_to_num(rmse, nan=0.0), width=w, label="RMSE", color="#dc2626", alpha=0.88)
    ax_b.bar(x + w / 2, np.nan_to_num(mae, nan=0.0), width=w, label="MAE", color="#f59e0b", alpha=0.88)
    ax_b.set_title("B. Viability Prediction Error (RMSE & MAE)", fontsize=11, fontweight="bold")
    ax_b.set_ylabel("Viability Error (points)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=8.5)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(frameon=False, fontsize=9)
    finite_err = np.concatenate([rmse[np.isfinite(rmse)], mae[np.isfinite(mae)]])
    err_top = float(finite_err.max()) * 1.18 if finite_err.size else 1.0
    ax_b.set_ylim(0, max(err_top, 1.0))
    for xi, r_val, m_val in zip(x, rmse, mae):
        if np.isfinite(r_val):
            ax_b.text(xi - w / 2, r_val + err_top * 0.015, f"{r_val:.2f}", ha="center", va="bottom", fontsize=7)
        if np.isfinite(m_val):
            ax_b.text(xi + w / 2, m_val + err_top * 0.015, f"{m_val:.2f}", ha="center", va="bottom", fontsize=7)
    _annotate_missing_bars(ax_b, x, statuses, y_fallback=err_top * 0.03)

    # Panel C: Correlation & R²
    ax_c = axes[1, 0]
    pearson = pd.to_numeric(metrics_df["pearson"], errors="coerce").to_numpy()
    spearman = pd.to_numeric(metrics_df["spearman"], errors="coerce").to_numpy()
    r2 = pd.to_numeric(metrics_df["r2"], errors="coerce").to_numpy()
    w3 = 0.25
    # Keep R² bars visually bounded at -1.0 when strongly negative (e.g. 1-epoch smoke ckpts)
    # so positive Pearson/Spearman correlations stay readable, and annotate exact R² values.
    r2_plotted = np.clip(np.nan_to_num(r2, nan=0.0), -1.0, 1.0)
    ax_c.bar(x - w3, np.nan_to_num(pearson, nan=0.0), width=w3, label="Pearson r", color="#059669")
    ax_c.bar(x, np.nan_to_num(spearman, nan=0.0), width=w3, label="Spearman ρ", color="#0d9488")
    ax_c.bar(x + w3, r2_plotted, width=w3, label="R² (clipped ≥ -1)", color="#6366f1")
    ax_c.axhline(0.0, color="#374151", linewidth=0.8)
    ax_c.set_title("C. Correlation & Explained Variance (Pearson, Spearman, R²)", fontsize=11, fontweight="bold")
    ax_c.set_ylabel("Metric Value")
    has_neg_r2 = bool(np.any(r2[np.isfinite(r2)] < -0.05))
    ax_c.set_ylim(-1.18 if has_neg_r2 else -0.1, 1.15)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=8.5)
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center")
    for xi, p_val, s_val, r2_val in zip(x, pearson, spearman, r2):
        if np.isfinite(p_val):
            ax_c.text(xi - w3, max(p_val, 0.0) + 0.02, f"{p_val:.2f}", ha="center", va="bottom", fontsize=6.8)
        if np.isfinite(s_val):
            ax_c.text(xi, max(s_val, 0.0) + 0.02, f"{s_val:.2f}", ha="center", va="bottom", fontsize=6.8)
        if np.isfinite(r2_val):
            if r2_val < -1.0:
                ax_c.text(xi + w3, -1.03, f"{r2_val:.1f}", ha="center", va="top", fontsize=6.8, color="#312e81")
            elif r2_val < 0.0:
                ax_c.text(xi + w3, r2_val - 0.03, f"{r2_val:.2f}", ha="center", va="top", fontsize=6.8)
            else:
                ax_c.text(xi + w3, r2_val + 0.02, f"{r2_val:.2f}", ha="center", va="bottom", fontsize=6.8)
    _annotate_missing_bars(ax_c, x, statuses, y_fallback=0.02)

    # Panel D: Top-K Localization Metrics
    ax_d = axes[1, 1]
    topk_p = pd.to_numeric(metrics_df["top_k_precision"], errors="coerce").to_numpy()
    topk_r = pd.to_numeric(metrics_df["top_k_recall"], errors="coerce").to_numpy()
    topk_hr = pd.to_numeric(metrics_df["top_k_hit_rate"], errors="coerce").to_numpy()
    ax_d.bar(x - w3, np.nan_to_num(topk_p, nan=0.0), width=w3, label="Top-K Precision", color="#7c3aed")
    ax_d.bar(x, np.nan_to_num(topk_r, nan=0.0), width=w3, label="Top-K Recall", color="#db2777")
    ax_d.bar(x + w3, np.nan_to_num(topk_hr, nan=0.0), width=w3, label="Top-K Hit Rate", color="#0284c7")
    ax_d.set_title("D. Global Top-K Cytotoxicity Ranking (k = 10%)", fontsize=11, fontweight="bold")
    ax_d.set_ylabel("Score [0, 1]")
    ax_d.set_ylim(0, 1.15)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(short_labels, rotation=25, ha="right", fontsize=8.5)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    _annotate_missing_bars(ax_d, x, statuses, y_fallback=0.02)

    sup = title or "DoseWeave (CancerCombo) — Six-Category Drug Combination Evaluation"
    fig.suptitle(sup, fontsize=13.5, fontweight="bold")

    withheld = [c for c, s in zip(categories, statuses) if s != "ok"]
    footnote = (
        f"Note: Metrics withheld for categories below minimum sample threshold: {', '.join(withheld)}."
        if withheld
        else "All six categories meet the minimum sample threshold; correlation/Top-K reliability scales with unique drug-pair count."
    )
    fig.text(0.5, 0.02, footnote, ha="center", fontsize=8.5, color="#374151", style="italic")

    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate category_comparison.png from six-category evaluation CSVs."
    )
    parser.add_argument(
        "--metrics_csv",
        type=str,
        default="results/drug_category_analysis/category_metrics.csv",
        help="Path to category_metrics.csv",
    )
    parser.add_argument(
        "--counts_csv",
        type=str,
        default="results/drug_category_analysis/category_counts.csv",
        help="Path to category_counts.csv",
    )
    parser.add_argument(
        "--output_png",
        type=str,
        default="results/drug_category_analysis/category_comparison.png",
        help="Output path for comparison plot PNG",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional figure super-title",
    )
    args = parser.parse_args()

    out = plot_category_comparison(
        metrics_csv=args.metrics_csv,
        counts_csv=args.counts_csv,
        output_png=args.output_png,
        title=args.title,
    )
    print(f"Saved category comparison visualization to '{out}'.")


if __name__ == "__main__":
    main()
