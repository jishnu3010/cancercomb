"""Phase 4 tests: Scenario 3 split integrity (unchanged targets/splits, 0 duplicate matrices) and 1-step train + eval + predict smoke test."""

import os

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from cancercombo import CancerCombo
from gene_schema import get_authoritative_gene_names
from config import load_config, get_scenario_split_path
from dataset import (
    DrugComboDataset,
    extract_scenario_nscs,
    normalize_clean_nsc,
    save_preprocessing_artifacts,
)
from evaluate import ModelEvaluator, build_checkpoint_metadata, load_checkpoint_strictly
from losses import CancerComboLoss
from nsc_mapping import AUTHORITATIVE_NSC_TO_DRUG_NAME, AUTHORITATIVE_NSC_TO_SMILES
from precompute_molecular_features import fit_scenario_scaler, precompute_molecular_features
from predictor import SynergyPredictor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_scenario3_split_integrity_and_unclipped_targets():
    """Verify Scenario 3 T/V/S disjointness, mixed-group rules, 0 duplicate matrices, Drug1<=Drug2, and unclipped targets."""
    s3_path = get_scenario_split_path(3) if os.path.exists(os.path.join(ROOT_DIR, "data/splits/scenario3_drug_60_20_20.csv")) else None
    if s3_path is None:
        pytest.skip("Authoritative Scenario 3 split CSV absent")

    df = pd.read_csv(os.path.join(ROOT_DIR, "data/splits/scenario3_drug_60_20_20.csv"))
    assert set(df["split"].unique()) == {1, 2, 3}
    # Targets are serialized 4x4 response matrices and remain unclipped (> 100.0 preserved)
    import json
    sample_mats = df["viability_matrix"].head(500).apply(lambda s: max(np.asarray(json.loads(s), dtype=float).ravel()))
    assert sample_mats.max() > 100.0

    d1 = df["nsc_a"].apply(normalize_clean_nsc)
    d2 = df["nsc_b"].apply(normalize_clean_nsc)
    unique_nscs = sorted(set(d1).union(set(d2)))
    assert len(unique_nscs) == 95

    shuffled = np.random.default_rng(42).permutation(unique_nscs)
    n_train = int(0.60 * len(unique_nscs))
    n_val = int(0.20 * len(unique_nscs))
    pool_t = set(shuffled[:n_train])
    pool_v = set(shuffled[n_train:n_train + n_val])
    pool_s = set(shuffled[n_train + n_val:])
    assert pool_t.isdisjoint(pool_v) and pool_t.isdisjoint(pool_s) and pool_v.isdisjoint(pool_s)

    trn_mask = df["split"] == 1
    val_mask = df["split"] == 2
    tst_mask = df["split"] == 3
    assert (d1[trn_mask].isin(pool_t) & d2[trn_mask].isin(pool_t)).all()
    assert ((d1[val_mask].isin(pool_v) | d2[val_mask].isin(pool_v)) & ~d1[val_mask].isin(pool_s) & ~d2[val_mask].isin(pool_s)).all()
    assert (d1[tst_mask].isin(pool_s) | d2[tst_mask].isin(pool_s)).all()

    # Every combination follows Drug1 <= Drug2 alphabetically
    n1 = d1.map(AUTHORITATIVE_NSC_TO_DRUG_NAME)
    n2 = d2.map(AUTHORITATIVE_NSC_TO_DRUG_NAME)
    assert (n1 <= n2).all()

    # Zero duplicate (unordered drug pair, cell line) matrices across the split
    cell_col = "cell_line_name" if "cell_line_name" in df.columns else "cell_line"
    pair_keys = [tuple(sorted((normalize_clean_nsc(a), normalize_clean_nsc(b)))) for a, b in zip(d1, d2)]
    dup_df = pd.DataFrame({"pair": pair_keys, "cell": df[cell_col].astype(str)})
    assert not dup_df.duplicated().any()


@pytest.mark.parametrize("pooling_mode", ["attention", "mean"])
def test_end_to_end_1step_train_eval_predict_smoke(tmp_path, pooling_mode):
    """Full 1-step smoke test: build stores -> train 1 batch -> save ckpt -> evaluate -> predict uM/M."""
    nscs = ["698037", "702294", "119875"]
    combo_rows = []
    pairs = [("702294", "698037", 1), ("119875", "698037", 1), ("119875", "702294", 2)]
    for s_idx, (a, b, sp) in enumerate(pairs):
        for da in (0.0, 1e-7, 1e-6, 1e-5):
            for db in (0.0, 1e-7, 1e-6, 1e-5):
                combo_rows.append({
                    "Sample": f"{AUTHORITATIVE_NSC_TO_DRUG_NAME[a]}_{AUTHORITATIVE_NSC_TO_DRUG_NAME[b]}_MCF7_{s_idx}",
                    "nsc_a": a,
                    "nsc_b": b,
                    "smiles_a": AUTHORITATIVE_NSC_TO_SMILES[a][0],
                    "smiles_b": AUTHORITATIVE_NSC_TO_SMILES[b][0],
                    "cell_line": "MCF7",
                    "conc_a": da,
                    "conc_b": db,
                    "viability": 100.0 if (da == 0.0 and db == 0.0) else 65.0,
                    "split": sp,
                })
    split_csv = str(tmp_path / "mini_split.csv")
    pd.DataFrame(combo_rows).to_csv(split_csv, index=False)

    feat_pt = str(tmp_path / "features.pt")
    feat_store = precompute_molecular_features(split_csv, feat_pt, morgan_bits=1024, morgan_radius=2, n_descriptors=200)

    pw_store = {n: np.linspace(0.1 * (i + 1), 1.0 + 0.1 * i, 16, dtype=np.float32) for i, n in enumerate(nscs)}
    dti_store = {n: np.full(2048, 0.25 * (i + 1), dtype=np.float32) for i, n in enumerate(nscs)}
    gex_dict = {"MCF7": np.ones(976, dtype=np.float32)}

    ckpt_dir = str(tmp_path / "ckpt")
    scaler_npz = os.path.join(ckpt_dir, "descriptor_scaler_s3.npz")
    scaler = fit_scenario_scaler(split_csv, feat_store, scaler_npz, pathway_store=pw_store)
    train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(split_csv))

    def _to_records(sub_df):
        recs = []
        for _, grp in sub_df.groupby("Sample", sort=False):
            recs.append({
                "sample_id": grp["Sample"].iloc[0],
                "nsc_a": grp["nsc_a"].iloc[0],
                "nsc_b": grp["nsc_b"].iloc[0],
                "smiles_a": grp["smiles_a"].iloc[0],
                "smiles_b": grp["smiles_b"].iloc[0],
                "cell_line_name": "MCF7",
                "doses_a": sorted(grp["conc_a"].unique()),
                "doses_b": sorted(grp["conc_b"].unique()),
                "viability_matrix": grp["viability"].to_numpy(dtype=np.float32).reshape(4, 4),
            })
        return recs

    full_df = pd.read_csv(split_csv)
    train_ds = DrugComboDataset(
        _to_records(full_df[full_df["split"] == 1]), gex_dict,
        drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=feat_pt, dti_store=dti_store, pathway_store=pw_store,
    )
    val_ds = DrugComboDataset(
        _to_records(full_df[full_df["split"] == 2]), gex_dict,
        drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=feat_pt, dti_store=dti_store, pathway_store=pw_store,
    )

    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    m_cfg.pooling_mode = pooling_mode
    model = CancerCombo(m_cfg)
    loss_fn = CancerComboLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch = next(iter(DataLoader(train_ds, batch_size=2)))
    model.train()
    opt.zero_grad()
    y_pred, _ = model(
        batch["drug_a_morgan"], batch["drug_a_desc"], batch["drug_b_morgan"], batch["drug_b_desc"],
        batch["cell_line"], batch["doses_a"], batch["doses_b"],
        batch["drug_a_dti"], batch["drug_a_pathway"], batch["drug_a_m_dti"], batch["drug_a_m_pathway"],
        batch["drug_b_dti"], batch["drug_b_pathway"], batch["drug_b_m_dti"], batch["drug_b_m_pathway"],
    )
    loss = loss_fn(y_pred, batch["viability"])
    assert y_pred.shape == batch["viability"].shape
    assert torch.isfinite(y_pred).all()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert model.drug_cell_attn.q_proj.weight.grad.abs().sum() > 0
    opt.step()
    assert torch.isfinite(loss)

    ckpt_path = os.path.join(ckpt_dir, "cancercombo_best.ckpt")
    prep_cfg = save_preprocessing_artifacts(
        checkpoint_dir=ckpt_dir, scaler=scaler, train_nsc_ids=train_nscs,
        model_config=m_cfg, scenario=3, scaler_npz_path=scaler_npz, checkpoint_path=ckpt_path,
    )
    meta = build_checkpoint_metadata(m_cfg, prep_cfg)
    torch.save({"state_dict": model.state_dict(), "preprocessing_config": prep_cfg, **meta}, ckpt_path)

    # Evaluate strictly on saved checkpoint + val loader
    eval_model = CancerCombo(m_cfg)
    load_checkpoint_strictly(eval_model, ckpt_path, config=m_cfg)
    metrics_res = ModelEvaluator(device="cpu").evaluate(eval_model, DataLoader(val_ds, batch_size=1))
    assert np.isfinite(metrics_res["rmse"]) and np.isfinite(metrics_res["mae"])

    # Online predictor verification with loaded checkpoint & scaler
    predictor = SynergyPredictor(
        checkpoint_path=ckpt_path, config=m_cfg,
        scaler_path=scaler_npz, train_nsc_ids=train_nscs,
        dti_store=dti_store, pathway_store=pw_store,
    )
    d_m = np.array([0.0, 1e-7, 1e-6, 1e-5], dtype=np.float32)
    out = predictor.predict(
        AUTHORITATIVE_NSC_TO_SMILES["698037"][0],
        AUTHORITATIVE_NSC_TO_SMILES["702294"][0],
        gex_dict["MCF7"], d_m, d_m, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="M", nsc_a="698037", nsc_b="702294",
    )
    mat = out["predicted_viability_matrix"]
    assert mat.shape == (4, 4)
    assert np.all(mat > 0.0) and np.all(mat <= 100.0)
    assert np.isclose(mat[0, 0], 100.0, atol=1e-4)
