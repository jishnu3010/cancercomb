#!/usr/bin/env python3
"""
export_scenario_predictions.py - Export Drug Combinations & Model Predictions to Excel/CSV

Loads a trained CancerCombo checkpoint and generates predictions for a specified scenario split
(Scenario 1, Scenario 2, or Scenario 3). Exports Drug 1, Drug 2, Cell Line, predicted viability
matrices (4x4), biophysical parameters (e1, e2, e3, log_c1, log_c2, h1, h2, alpha), and summary
metrics directly to Excel (.xlsx) and CSV (.csv).

Usage:
    # Export Scenario 1 Test Set predictions to Excel:
    python export_scenario_predictions.py \
        --checkpoint checkpoints/scenario1/cancercombo_best.ckpt \
        --scenario 1 \
        --split_type test \
        --output_excel scenario1_test_predictions.xlsx
"""

import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread
enforce_single_thread()

import argparse
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from config import load_config, RAW_FEATURE_STORE_PATH, get_scenario_split_path, get_scenario_scaler_path
from dataset import (
    DrugComboDataset,
    load_nci60_gex,
    parse_dataframe_to_records,
    load_precomputed_drug_features,
    load_descriptor_scaler,
    extract_scenario_nscs,
    load_dti_embeddings,
    load_pathway_embeddings,
)
from cancercombo import CancerCombo
from evaluate import build_artifact_context, load_checkpoint_strictly
from logger import setup_logger
from metrics import calculate_metrics, calculate_grouped_metrics


def export_predictions(
    checkpoint_path: str,
    config_path: str = "config.yaml",
    scenario: int = 1,
    split_type: str = "test",
    output_excel: str = "scenario1_predictions.xlsx",
    output_csv: str = None,
    batch_size: int = 128,
    max_samples: int = None,
    allow_legacy: bool = False,
):
    logger = setup_logger("PredictionExporter")
    logger.info("=" * 70)
    logger.info(f"CANCERCOMBO PREDICTION EXPORTER -> SCENARIO {scenario}")
    logger.info("=" * 70)

    # 1. Validate checkpoint path
    if not os.path.exists(checkpoint_path):
        # Check standard alternative paths
        alt_paths = [
            os.path.join("checkpoints", "scenario1", "cancercombo_best.ckpt"),
            os.path.join("checkpoints", "drugcell_crossattention", "cancercombo_best.ckpt"),
            os.path.join("checkpoints", "drugcell_bio", "cancercombo_best.ckpt"),
            os.path.join("checkpoints", "cancercombo_best.ckpt"),
        ]
        found = False
        for alt in alt_paths:
            if os.path.exists(alt):
                checkpoint_path = alt
                found = True
                break
        if not found:
            raise FileNotFoundError(
                f"Checkpoint not found at '{checkpoint_path}'. Train the model first or provide a valid --checkpoint."
            )

    logger.info(f"Using checkpoint: {checkpoint_path}")

    # 2. Load configurations and resolve scenario artifacts BEFORE checkpoint validation
    m_config, t_config = load_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Compute device: {device}")

    # 3. Resolve scenario split CSV
    split_csv_path = get_scenario_split_path(scenario)
    logger.info(f"Loading split dataset from: {split_csv_path}")
    split_df = pd.read_csv(split_csv_path)

    # Select split subset: 1=train, 2=val, 3=test
    split_map = {"train": 1, "val": 2, "test": 3}
    if split_type in split_map:
        target_split_id = split_map[split_type]
        eval_df = split_df[split_df["split"] == target_split_id].copy()
        logger.info(f"Selected split '{split_type}' (split == {target_split_id}) with {len(eval_df)} rows.")
    else:
        eval_df = split_df.copy()
        logger.info(f"Selected all splits with {len(eval_df)} rows.")

    if max_samples is not None and max_samples > 0:
        eval_df = eval_df.head(max_samples)
        logger.info(f"Subsampled to {len(eval_df)} records via --max_samples.")

    # 4. Load required multimodal stores
    gex_path = "data/features/NCI-60_landmark_gex.csv"
    cell_features = load_nci60_gex(gex_path, target_dim=m_config.cell_in_dim)
    records = parse_dataframe_to_records(eval_df, known_gex_dict=cell_features)
    logger.info(f"Parsed {len(records)} combination records for inference.")

    dti_path = "data/drug_target_embeddings_2048.xlsx"
    dti_store = load_dti_embeddings(dti_path)

    pathway_path = getattr(m_config, "pathway_path", "data/drug_pathway_embeddings.xlsx")
    if not os.path.exists(pathway_path):
        for candidate in [
            "data/drug_pathway_embeddings.xlsx",
            "data/drug_pathway_embeddings.csv",
            "data/drug_pathway_embeddings_16.xlsx",
            "data/drug_pathway_embeddings_16.csv"
        ]:
            if os.path.exists(candidate):
                pathway_path = candidate
                break
    pathway_store = load_pathway_embeddings(pathway_path)

    drug_features = load_precomputed_drug_features(RAW_FEATURE_STORE_PATH, config=m_config)

    # Resolve DescriptorScaler
    train_nscs, _, _ = extract_scenario_nscs(split_df)
    ckpt_dir = getattr(t_config, "checkpoint_dir", "checkpoints/drugcell_crossattention")
    scaler_path = get_scenario_scaler_path(ckpt_dir, scenario)
    if not os.path.exists(scaler_path):
        for alt_s in [
            os.path.join("checkpoints", "drugcell_crossattention", f"descriptor_scaler_s{scenario}.npz"),
            os.path.join(os.path.dirname(checkpoint_path), f"descriptor_scaler_s{scenario}.npz"),
            os.path.join("checkpoints", "scenario1", f"descriptor_scaler_s{scenario}.npz")
        ]:
            if os.path.exists(alt_s):
                scaler_path = alt_s
                break

    desc_scaler = load_descriptor_scaler(scaler_path, train_nsc_ids=train_nscs)
    logger.info(f"Loaded DescriptorScaler from: {scaler_path}")

    # Validate checkpoint strictly against scenario, split, scaler, feature stores, and config
    model = CancerCombo(m_config)
    expected_context = build_artifact_context(
        m_config,
        scenario=scenario,
        split_path=split_csv_path,
        train_nsc_ids=train_nscs,
        feature_store_path=RAW_FEATURE_STORE_PATH,
        scaler_path=scaler_path,
        dti_path=dti_path,
        pathway_path=pathway_path,
        gex_path=gex_path,
        fold=getattr(t_config, "fold", None),
    )
    ckpt = load_checkpoint_strictly(
        model,
        checkpoint_path,
        config=m_config,
        device=device,
        expected_context=expected_context,
        allow_legacy=allow_legacy,
    )
    model.to(device)
    model.eval()
    logger.info(f"Loaded model weights successfully (Trained Epoch: {ckpt.get('epoch', 'N/A')}).")

    # 5. Build DataLoader
    dataset = DrugComboDataset(
        records,
        cell_features,
        drug_feature_store=drug_features,
        descriptor_scaler=desc_scaler,
        feature_store_path=RAW_FEATURE_STORE_PATH,
        dti_store=dti_store,
        pathway_store=pathway_store,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 6. Execute Model Inference
    logger.info("Executing model inference batch-by-batch...")
    all_preds = []
    all_params = {
        "e1": [], "e2": [], "e3": [],
        "log_c1": [], "log_c2": [],
        "h1": [], "h2": [], "alpha": []
    }

    with torch.no_grad():
        for batch in dataloader:
            b_gpu = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            y_pred, (e1, e2, e3, log_c1, log_c2, h1, h2, alpha) = model(
                drug_a_morgan=b_gpu.get("drug_a_morgan"),
                drug_a_desc=b_gpu.get("drug_a_desc"),
                drug_a_dti=b_gpu.get("drug_a_dti"),
                drug_a_pathway=b_gpu.get("drug_a_pathway"),
                drug_a_m_dti=b_gpu.get("drug_a_m_dti"),
                drug_a_m_pathway=b_gpu.get("drug_a_m_pathway"),
                drug_b_morgan=b_gpu.get("drug_b_morgan"),
                drug_b_desc=b_gpu.get("drug_b_desc"),
                drug_b_dti=b_gpu.get("drug_b_dti"),
                drug_b_pathway=b_gpu.get("drug_b_pathway"),
                drug_b_m_dti=b_gpu.get("drug_b_m_dti"),
                drug_b_m_pathway=b_gpu.get("drug_b_m_pathway"),
                cell_line=b_gpu.get("cell_line"),
                doses_a=b_gpu.get("doses_a"),
                doses_b=b_gpu.get("doses_b")
            )
            all_preds.append(y_pred.cpu().numpy())
            all_params["e1"].append(e1.cpu().numpy().flatten())
            all_params["e2"].append(e2.cpu().numpy().flatten())
            all_params["e3"].append(e3.cpu().numpy().flatten())
            all_params["log_c1"].append(log_c1.cpu().numpy().flatten())
            all_params["log_c2"].append(log_c2.cpu().numpy().flatten())
            all_params["h1"].append(h1.cpu().numpy().flatten())
            all_params["h2"].append(h2.cpu().numpy().flatten())
            all_params["alpha"].append(alpha.cpu().numpy().flatten())

    preds = np.concatenate(all_preds, axis=0)  # Shape: (N, 4, 4)
    params_arr = {k: np.concatenate(v, axis=0) for k, v in all_params.items()}
    trues_arr = np.array([rec["viability_matrix"] for rec in records], dtype=np.float32)

    logger.info(f"Generated predictions for {len(preds)} combinations.")
    eval_metrics = calculate_metrics(preds, trues_arr)
    grouped_metrics = calculate_grouped_metrics(preds, trues_arr, records, verify_alignment=True)
    logger.info(
        f"Summary Metrics | RMSE: {eval_metrics['rmse']:.4f} | MAE: {eval_metrics['mae']:.4f} | "
        f"Pearson: {eval_metrics['pearson']:.4f} | Spearman: {eval_metrics['spearman']:.4f} | "
        f"SurfRMSE Median: {eval_metrics['surface_rmse_median']:.4f} "
        f"(DrugPairs={grouped_metrics['summary']['n_drug_pairs']}, CellLines={grouped_metrics['summary']['n_cell_lines']})"
    )

    # 7. Build Formatted Export Table
    rows = []
    for idx, rec in enumerate(records):
        pred_mat = preds[idx]  # 4x4 matrix
        true_mat = np.array(rec["viability_matrix"])

        mean_pred = float(np.mean(pred_mat))
        mean_true = float(np.mean(true_mat))
        rmse = float(np.sqrt(np.mean((pred_mat - true_mat) ** 2)))

        row_dict = {
            "Drug1_NSC": str(rec.get("nsc_a", "")),
            "Drug2_NSC": str(rec.get("nsc_b", "")),
            "Drug1_SMILES": rec.get("smiles_a", ""),
            "Drug2_SMILES": rec.get("smiles_b", ""),
            "Cell_Line": rec.get("cell_line_name", ""),
            "Mean_Predicted_Viability": round(mean_pred, 3),
            "Mean_Observed_Viability": round(mean_true, 3),
            "Viability_Error_RMSE": round(rmse, 3),
            # Biophysical Parameters
            "Param_e1": round(float(params_arr["e1"][idx]), 4),
            "Param_e2": round(float(params_arr["e2"][idx]), 4),
            "Param_e3": round(float(params_arr["e3"][idx]), 4),
            "Param_log_c1": round(float(params_arr["log_c1"][idx]), 4),
            "Param_log_c2": round(float(params_arr["log_c2"][idx]), 4),
            "Param_IC50_Drug1_uM": round(float(np.exp(params_arr["log_c1"][idx])), 4),
            "Param_IC50_Drug2_uM": round(float(np.exp(params_arr["log_c2"][idx])), 4),
            "Param_h1": round(float(params_arr["h1"][idx]), 4),
            "Param_h2": round(float(params_arr["h2"][idx]), 4),
            "Param_alpha": round(float(params_arr["alpha"][idx]), 4),
        }

        # Add flattened 4x4 dose-response matrix columns
        for r in range(4):
            for c in range(4):
                row_dict[f"Pred_V_d1_{r}_d2_{c}"] = round(float(pred_mat[r, c]), 2)
                row_dict[f"True_V_d1_{r}_d2_{c}"] = round(float(true_mat[r, c]), 2)

        rows.append(row_dict)

    export_df = pd.DataFrame(rows)

    # 8. Save to CSV and Excel
    if output_csv is None:
        output_csv = os.path.splitext(output_excel)[0] + ".csv"

    logger.info(f"Writing CSV export to: {output_csv} ...")
    export_df.to_csv(output_csv, index=False)
    logger.info(f"  [SUCCESS] CSV saved ({len(export_df)} rows, {len(export_df.columns)} columns).")

    logger.info(f"Writing Excel export to: {output_excel} ...")
    try:
        export_df.to_excel(output_excel, index=False, engine="openpyxl")
        logger.info(f"  [SUCCESS] Excel file saved: {output_excel}")
    except Exception as e:
        logger.warning(f"Could not save Excel directly via openpyxl ({e}). The CSV file '{output_csv}' is ready and fully compatible with Excel.")

    logger.info("=" * 70)
    logger.info("PREDICTION EXPORT COMPLETED SUCCESSFULLY!")
    logger.info(f"Excel File : {output_excel}")
    logger.info(f"CSV File   : {output_csv}")
    logger.info("=" * 70)
    return export_df


def main():
    parser = argparse.ArgumentParser(description="Export CancerCombo Predictions to Excel & CSV")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/scenario1/cancercombo_best.ckpt",
                        help="Path to trained model checkpoint (.ckpt)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to YAML configuration file")
    parser.add_argument("--scenario", type=int, default=1, choices=[1, 2, 3],
                        help="Scenario split to export (default: 1)")
    parser.add_argument("--split_type", type=str, default="test", choices=["test", "val", "train", "all"],
                        help="Split subset to export (test, val, train, all; default: test)")
    parser.add_argument("--output_excel", type=str, default="scenario1_test_predictions.xlsx",
                        help="Path to output Excel file (.xlsx)")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Path to output CSV file (.csv)")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Inference batch size")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional maximum number of samples to export")
    parser.add_argument("--allow_legacy_checkpoint", action="store_true",
                        help="Explicitly allow legacy checkpoints missing provenance metadata")
    args = parser.parse_args()

    export_predictions(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        scenario=args.scenario,
        split_type=args.split_type,
        output_excel=args.output_excel,
        output_csv=args.output_csv,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        allow_legacy=args.allow_legacy_checkpoint,
    )


if __name__ == "__main__":
    main()
