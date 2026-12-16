"""Automated tests for drug classification, six-category pairing, evaluation, and plotting."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from analysis.category_evaluation import (
    CATEGORY_COUNT_COLUMNS,
    CATEGORY_METRIC_COLUMNS,
    evaluate_categories_from_arrays,
    evaluate_from_exported_predictions,
)
from analysis.category_visualization import plot_category_comparison
from drug_classification.classify_drugs import (
    DEFAULT_MAPPING_PATH,
    UNVERIFIED_CLASS,
    VALID_DRUG_CLASSES,
    classify_drug,
    extract_dataset_nscs,
    load_drug_classification_mapping,
    validate_mapping_against_dataset,
)
from drug_classification.pair_category import (
    ALL_CATEGORY_LABELS,
    SIX_CATEGORIES,
    UNCLASSIFIED_CATEGORY,
    annotate_dataframe_categories,
    classify_drug_pair,
    classify_drug_pair_from_classes,
)
from metrics import calculate_metrics


def _make_surface_records(pairs_and_cells, rng_seed: int = 42):
    rng = np.random.default_rng(rng_seed)
    records = []
    trues = []
    preds = []
    for nsc_a, nsc_b, cell in pairs_and_cells:
        t_mat = rng.uniform(20.0, 98.0, size=(4, 4)).astype(np.float64)
        t_mat[0, 0] = 100.0
        p_mat = np.clip(t_mat + rng.normal(0.0, 5.0, size=(4, 4)), 0.1, 100.0)
        p_mat[0, 0] = 100.0
        records.append(
            {
                "nsc_a": nsc_a,
                "nsc_b": nsc_b,
                "cell_line_name": cell,
                "viability_matrix": t_mat.copy(),
            }
        )
        trues.append(t_mat)
        preds.append(p_mat)
    return np.stack(preds, axis=0), np.stack(trues, axis=0), records


def test_all_six_classification_categories_and_reverse_order():
    """Verify all six categories and strict order-independence across pair directions."""
    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    # Verified representatives: 740 (Chemotherapy), 715055 (Targeted), 180973 (Other)
    chemo_a, chemo_b = "740", "750"
    targ_a, targ_b = "715055", "718781"
    other_a, other_b = "180973", "719344"

    assert classify_drug_pair(chemo_a, chemo_b, mapping) == "Chemotherapy–Chemotherapy"
    assert classify_drug_pair(chemo_a, targ_a, mapping) == "Chemotherapy–Targeted"
    assert classify_drug_pair(targ_a, chemo_a, mapping) == "Chemotherapy–Targeted"
    assert classify_drug_pair(chemo_a, other_a, mapping) == "Chemotherapy–Other"
    assert classify_drug_pair(other_a, chemo_a, mapping) == "Chemotherapy–Other"
    assert classify_drug_pair(targ_a, targ_b, mapping) == "Targeted–Targeted"
    assert classify_drug_pair(targ_a, other_a, mapping) == "Targeted–Other"
    assert classify_drug_pair(other_a, targ_a, mapping) == "Targeted–Other"
    assert classify_drug_pair(other_a, other_b, mapping) == "Other–Other"

    # Also verify class-level symmetry directly across all 9 class combinations
    seen = set()
    for ca in VALID_DRUG_CLASSES:
        for cb in VALID_DRUG_CLASSES:
            cat_ab = classify_drug_pair_from_classes(ca, cb)
            cat_ba = classify_drug_pair_from_classes(cb, ca)
            assert cat_ab == cat_ba
            assert cat_ab in SIX_CATEGORIES
            seen.add(cat_ab)
    assert seen == set(SIX_CATEGORIES)


def test_unknown_nsc_and_missing_classifications_never_default_to_other(tmp_path):
    """Unknown NSCs, missing classes, or unverified drugs must produce Unverified/Unclassified."""
    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    assert classify_drug("9999999", mapping) == UNVERIFIED_CLASS
    assert classify_drug("", mapping) == UNVERIFIED_CLASS
    assert classify_drug(None, mapping) == UNVERIFIED_CLASS
    assert classify_drug_pair("740", "9999999", mapping) == UNCLASSIFIED_CATEGORY
    assert classify_drug_pair("9999999", "715055", mapping) == UNCLASSIFIED_CATEGORY

    csv_path = tmp_path / "partial_mapping.csv"
    csv_path.write_text(
        "\n".join(
            [
                "nsc_id,drug_name,drug_class,source,verification_status",
                "740,Methotrexate,Chemotherapy,NCI Drug Dictionary,verified",
                "715055,Gefitinib,,NCI Drug Dictionary,unverified",
                "180973,Tamoxifen citrate,Other,NCI Drug Dictionary,unverified",
            ]
        ),
        encoding="utf-8",
    )
    partial = load_drug_classification_mapping(csv_path)
    assert classify_drug("740", partial) == "Chemotherapy"
    assert classify_drug("715055", partial) == UNVERIFIED_CLASS
    assert classify_drug("180973", partial) == UNVERIFIED_CLASS
    assert classify_drug_pair("740", "715055", partial) == UNCLASSIFIED_CATEGORY
    assert classify_drug_pair("740", "180973", partial) == UNCLASSIFIED_CATEGORY


def test_duplicate_nsc_ids_and_invalid_drug_classes_rejected(tmp_path):
    """Duplicate normalized NSC IDs and invalid drug classes must raise ValueError."""
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text(
        "\n".join(
            [
                "nsc_id,drug_name,drug_class,source,verification_status",
                "740,Methotrexate,Chemotherapy,NCI Drug Dictionary,verified",
                "NSC-740,Methotrexate,Chemotherapy,NCI Drug Dictionary,verified",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate normalized nsc_id"):
        load_drug_classification_mapping(dup_csv)

    bad_class_csv = tmp_path / "bad_class.csv"
    bad_class_csv.write_text(
        "\n".join(
            [
                "nsc_id,drug_name,drug_class,source,verification_status",
                "740,Methotrexate,CytotoxicMagic,NCI Drug Dictionary,verified",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid drug_class"):
        load_drug_classification_mapping(bad_class_csv)


def test_dataset_integration_95_nscs_and_zero_unclassified():
    """Verify verified mapping covers all 95 active NSCs in Scenario 3 split with 0 missing/unverified."""
    s3_path = Path("data/splits/scenario3_drug_60_20_20.csv")
    if not s3_path.is_file():
        pytest.skip("Real Scenario 3 split file absent")

    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    assert len(mapping) == 95

    nscs = extract_dataset_nscs(s3_path)
    audit = validate_mapping_against_dataset(
        mapping,
        nscs,
        raise_on_missing=True,
        raise_on_unverified=True,
    )
    assert audit["dataset_nsc_count"] == 95
    assert audit["covered_count"] == 95
    assert audit["missing_in_mapping"] == []
    assert audit["unverified_in_dataset"] == []

    sample_df = pd.read_csv(s3_path, usecols=["nsc_a", "nsc_b", "split"], nrows=2000)
    annotated = annotate_dataframe_categories(sample_df, mapping)
    assert (annotated["pair_category"] != UNCLASSIFIED_CATEGORY).all()


def test_prediction_alignment_and_mismatch_rejection():
    """Aligned records match exact viability matrices; misaligned records fail loudly."""
    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    preds, trues, records = _make_surface_records(
        [
            ("740", "750", "MCF7"),
            ("740", "715055", "A549"),
            ("715055", "180973", "K562"),
        ]
    )
    # Shuffled records must fail alignment verification
    with pytest.raises(ValueError, match="alignment mismatch"):
        evaluate_categories_from_arrays(preds, trues, list(reversed(records)), mapping, min_surfaces=1)

    res = evaluate_categories_from_arrays(preds, trues, records, mapping, min_surfaces=1)
    pred_df = res["predictions_df"]
    assert len(pred_df) == 3
    assert pred_df["pair_category"].tolist() == [
        "Chemotherapy–Chemotherapy",
        "Chemotherapy–Targeted",
        "Targeted–Other",
    ]
    for i in range(3):
        np.testing.assert_allclose(pred_df.loc[i, "Pred_V_d1_1_d2_2"], preds[i, 1, 2])
        np.testing.assert_allclose(pred_df.loc[i, "True_V_d1_1_d2_2"], trues[i, 1, 2])


def test_empty_and_insufficient_categories_withhold_metrics(tmp_path):
    """Empty and below-threshold categories report counts cleanly and withhold misleading metrics."""
    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    # 6 Chemo-Chemo surfaces (ok with min_surfaces=5), 2 Chemo-Targeted (insufficient), 0 for others (empty)
    pairs = [("740", "750", f"CELL{i}") for i in range(6)] + [("740", "715055", "A549"), ("715055", "740", "MCF7")]
    preds, trues, records = _make_surface_records(pairs)

    res = evaluate_categories_from_arrays(preds, trues, records, mapping, min_surfaces=5)
    metrics_df = res["metrics_df"].set_index("category")
    counts_df = res["counts_df"].set_index("category")

    assert list(metrics_df.index) == list(ALL_CATEGORY_LABELS)
    assert metrics_df.loc["Chemotherapy–Chemotherapy", "status"] == "ok"
    assert int(counts_df.loc["Chemotherapy–Chemotherapy", "surface_count"]) == 6
    assert np.isfinite(metrics_df.loc["Chemotherapy–Chemotherapy", "rmse"])

    assert metrics_df.loc["Chemotherapy–Targeted", "status"] == "insufficient_samples"
    assert int(counts_df.loc["Chemotherapy–Targeted", "surface_count"]) == 2
    assert pd.isna(metrics_df.loc["Chemotherapy–Targeted", "rmse"])
    assert pd.isna(metrics_df.loc["Chemotherapy–Targeted", "pearson"])

    for empty_cat in ("Chemotherapy–Other", "Targeted–Targeted", "Targeted–Other", "Other–Other"):
        assert metrics_df.loc[empty_cat, "status"] == "empty"
        assert int(counts_df.loc[empty_cat, "surface_count"]) == 0
        assert pd.isna(metrics_df.loc[empty_cat, "mse"])
        assert pd.isna(metrics_df.loc[empty_cat, "top_k_precision"])

    # Also verify visualization succeeds even with empty and insufficient categories
    m_csv = tmp_path / "category_metrics.csv"
    c_csv = tmp_path / "category_counts.csv"
    png_path = tmp_path / "category_comparison.png"
    res["metrics_df"].to_csv(m_csv, index=False)
    res["counts_df"].to_csv(c_csv, index=False)
    plot_category_comparison(m_csv, c_csv, png_path)
    assert png_path.is_file() and png_path.stat().st_size > 5000


def test_category_metric_calculations_csv_exports_and_plot(tmp_path):
    """Verify exact metric parity with metrics.py, CSV exports, round-trip export eval, and plot."""
    mapping = load_drug_classification_mapping(DEFAULT_MAPPING_PATH)
    # 6 surfaces per category across all 6 categories = 36 surfaces
    category_pairs = [
        ("740", "750"),      # Chemotherapy–Chemotherapy
        ("740", "715055"),   # Chemotherapy–Targeted
        ("740", "180973"),   # Chemotherapy–Other
        ("715055", "718781"),# Targeted–Targeted
        ("715055", "180973"),# Targeted–Other
        ("180973", "719344"),# Other–Other
    ]
    all_items = []
    for cat_idx, (a, b) in enumerate(category_pairs):
        for j in range(6):
            # Mix forward and reverse order for heterogeneous pairs
            pair = (b, a) if (j % 2 == 1 and a != b) else (a, b)
            all_items.append((pair[0], pair[1], f"CELL_{cat_idx}_{j}"))

    preds, trues, records = _make_surface_records(all_items, rng_seed=123)
    res = evaluate_categories_from_arrays(preds, trues, records, mapping, min_surfaces=5)

    metrics_df = res["metrics_df"]
    counts_df = res["counts_df"]
    predictions_df = res["predictions_df"]

    assert tuple(metrics_df.columns) == CATEGORY_METRIC_COLUMNS
    assert tuple(counts_df.columns) == CATEGORY_COUNT_COLUMNS
    assert len(predictions_df) == 36

    # Check exact numerical parity against metrics.calculate_metrics for each category
    for cat_idx, cat_name in enumerate(SIX_CATEGORIES):
        start, end = cat_idx * 6, (cat_idx + 1) * 6
        expected = calculate_metrics(preds[start:end], trues[start:end], top_k_ratio=0.1)
        row = metrics_df[metrics_df["category"] == cat_name].iloc[0]
        assert row["status"] == "ok"
        for key in (
            "mse",
            "rmse",
            "mae",
            "r2",
            "pearson",
            "spearman",
            "top_k_precision",
            "top_k_recall",
            "top_k_hit_rate",
        ):
            assert np.isclose(row[key], expected[key], rtol=1e-10, atol=1e-10), f"{cat_name}.{key} mismatch"

    # Verify round-trip via evaluate_from_exported_predictions
    exported_rows = []
    for idx, rec in enumerate(records):
        r_dict = {
            "Drug1_NSC": rec["nsc_a"],
            "Drug2_NSC": rec["nsc_b"],
            "Cell_Line": rec["cell_line_name"],
        }
        for r in range(4):
            for c in range(4):
                r_dict[f"Pred_V_d1_{r}_d2_{c}"] = float(preds[idx, r, c])
                r_dict[f"True_V_d1_{r}_d2_{c}"] = float(trues[idx, r, c])
        exported_rows.append(r_dict)
    exported_csv = tmp_path / "exported.csv"
    pd.DataFrame(exported_rows).to_csv(exported_csv, index=False)

    out_dir = tmp_path / "out_analysis"
    rt_res = evaluate_from_exported_predictions(exported_csv, output_dir=out_dir, min_surfaces=5)
    for fname in ("category_metrics.csv", "category_counts.csv", "category_predictions.csv", "category_comparison.png"):
        f = out_dir / fname
        assert f.is_file() and f.stat().st_size > 0
    pd.testing.assert_frame_equal(rt_res["metrics_df"], metrics_df)

    sub_res = evaluate_from_exported_predictions(
        exported_csv, output_dir=tmp_path / "out_sub", min_surfaces=1, max_samples=6
    )
    assert len(sub_res["predictions_df"]) == 6
    assert int(sub_res["counts_df"]["surface_count"].sum()) == 6
