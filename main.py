import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread, resolve_device
enforce_single_thread()

import argparse
import torch
from train import run_training
from evaluate import run_evaluation
from predictor import EXPRESSION_CONVENTION, SynergyPredictor, known_cell_expression
from dataset import load_nci60_gex, normalize_clean_nsc
from gene_schema import get_authoritative_gene_names
from config import load_config
from logger import setup_logger
import numpy as np

def run_prediction_cli(
    checkpoint_path: str,
    config_path: str = "config.yaml",
    scaler_path: str = None,
    nsc_a: str = None,
    nsc_b: str = None,
    drug_name_a: str = None,
    drug_name_b: str = None,
    dti_path: str = "data/drug_target_embeddings_2048.xlsx",
    pathway_path: str = "data/drug_pathway_embeddings.xlsx",
    cell_line: str = None,
    gex_path: str = "data/features/NCI-60_landmark_gex.csv",
):
    logger = setup_logger("CancerCombo Predict CLI")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    if not cell_line:
        raise ValueError("Scientific prediction requires an explicit cell-line identifier.")
    gex = load_nci60_gex(gex_path)
    cell_line_gene_expr = known_cell_expression(cell_line, gex)
    m_config, t_config = load_config(config_path)
    device = str(resolve_device(getattr(t_config, "device", None)))
    
    predictor = SynergyPredictor(
        checkpoint_path,
        m_config,
        device=device,
        scaler_path=scaler_path,
        cell_gex_path=gex_path,
        dti_path=dti_path if os.path.exists(dti_path) else None,
        pathway_path=pathway_path if os.path.exists(pathway_path) else None,
    )
    
    # Resolve sample or user-specified NSC -> SMILES consistently with loaded biological stores
    if nsc_a is None and nsc_b is None and (predictor.dti_store is not None or predictor.pathway_store is not None):
        nsc_a, nsc_b = "118218", "761431"

    def _resolve_cli_smiles(nsc_val, default_smiles: str, label: str) -> str:
        if nsc_val is None:
            return default_smiles
        clean_nsc = normalize_clean_nsc(nsc_val)
        if clean_nsc not in predictor.nsc_to_smiles_map:
            raise ValueError(f"Unknown {label} NSC ID '{nsc_val}' (normalized: '{clean_nsc}') not found in nsc_to_smiles_map.")
        return predictor.nsc_to_smiles_map[clean_nsc][1]

    smiles_a = _resolve_cli_smiles(nsc_a, "CC(=O)NC1=CC=C(C=C1)O", "Drug A")
    smiles_b = _resolve_cli_smiles(
        nsc_b,
        "CC1=CC(=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
        "Drug B",
    )

    doses_a = np.array([0.0, 0.1, 1.0, 10.0], dtype=np.float32)
    doses_b = np.array([0.0, 0.2, 2.0, 20.0], dtype=np.float32)
    
    logger.info("Executing CLI sample prediction...")
    res = predictor.predict(
        smiles_a=smiles_a,
        smiles_b=smiles_b,
        cell_line_gene_expr=cell_line_gene_expr,
        cell_line_expression_convention=EXPRESSION_CONVENTION,
        cell_line_gene_names=get_authoritative_gene_names(),
        doses_a=doses_a,
        doses_b=doses_b,
        doses_unit="uM",
        nsc_a=nsc_a,
        nsc_b=nsc_b,
        drug_name_a=drug_name_a or ("Acetaminophen" if nsc_a is None else None),
        drug_name_b=drug_name_b or ("Imatinib" if nsc_b is None else None),
    )
    
    logger.info("Prediction successful.")
    logger.info("Estimated parameters:")
    for p, val in res["pharmacological_parameters"].items():
        logger.info(f"  {p}: {val:.6f}")
        
    logger.info("Response surface grid viability:")
    logger.info("\n" + str(res["predicted_viability_matrix"]))

def main():
    parser = argparse.ArgumentParser(description="CancerCombo CLI Management Tool")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "predict"],
        help="CancerCombo execution pipeline mode (default: train)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/drugcell_crossattention/cancercombo_best.ckpt",
        help="Path to model checkpoint (.ckpt or .pt)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--scenario",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Scenario split number: 1 (combination-wise), 2 (cell-wise), or 3 (drug-wise) (default: 1)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Sub-sample dataset for fast debug or testing"
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default=None,
        help="Optional explicit path to fitted DescriptorScaler (.npz or .pkl)"
    )
    parser.add_argument("--nsc_a", type=str, default=None, help="Optional Drug A NSC ID for biological lookup in predict mode")
    parser.add_argument("--nsc_b", type=str, default=None, help="Optional Drug B NSC ID for biological lookup in predict mode")
    parser.add_argument("--drug_name_a", type=str, default=None, help="Optional Drug A name for pair ordering when nsc_a is omitted")
    parser.add_argument("--drug_name_b", type=str, default=None, help="Optional Drug B name for pair ordering when nsc_b is omitted")
    
    parser.add_argument("--cell_line", help="Required NCI-60 cell identifier for prediction")
    args = parser.parse_args()
    
    if args.mode == "train":
        run_training(
            config_path=args.config,
            scenario=args.scenario,
            epochs=args.epochs,
            max_samples=args.max_samples
        )
    elif args.mode == "evaluate":
        run_evaluation(checkpoint_path=args.checkpoint, config_path=args.config, scenario=args.scenario)
    elif args.mode == "predict":
        run_prediction_cli(
            args.checkpoint,
            config_path=args.config,
            scaler_path=args.scaler,
            cell_line=args.cell_line,
            nsc_a=args.nsc_a,
            nsc_b=args.nsc_b,
            drug_name_a=args.drug_name_a,
            drug_name_b=args.drug_name_b,
        )
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
