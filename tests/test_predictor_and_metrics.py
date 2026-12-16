"""Phase 2 & 3 tests: Predictor dose units, alphabetical pair ordering, transpose restoration, and evaluation metrics."""

import inspect
import os

import numpy as np
import pytest
from scipy.stats import pearsonr, spearmanr
import torch

from gene_schema import get_authoritative_gene_names
from config import load_config
from cancercombo import CancerCombo
from dataset import DescriptorScaler
from evaluate import build_checkpoint_metadata
from metrics import (
    calculate_grouped_metrics,
    calculate_metrics,
    calculate_per_surface_metrics,
    calculate_per_surface_topk_metrics,
)
from nsc_mapping import AUTHORITATIVE_NSC_TO_DRUG_NAME, AUTHORITATIVE_NSC_TO_SMILES
from predictor import SynergyPredictor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_test_predictor(tmp_path):
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    meta = build_checkpoint_metadata(m_cfg)
    ckpt_path = tmp_path / "test.ckpt"
    torch.save({"state_dict": model.state_dict(), **meta}, ckpt_path)

    scaler = DescriptorScaler()
    scaler.fit([np.ones(200, dtype=np.float32), np.full(200, 2.0, dtype=np.float32)])
    scaler.fit_pathway([np.linspace(0.0, 1.0, 16, dtype=np.float32), np.linspace(1.0, 2.0, 16, dtype=np.float32)])
    from dataset import save_descriptor_scaler
    scaler_path = tmp_path / "scaler.npz"
    save_descriptor_scaler(scaler, str(scaler_path), ["698037", "702294"])

    dti_store = {"698037": np.ones(2048, dtype=np.float32), "702294": np.full(2048, 0.5, dtype=np.float32)}
    pw_store = {"698037": np.linspace(0.0, 1.0, 16, dtype=np.float32), "702294": np.linspace(1.0, 2.0, 16, dtype=np.float32)}
    pred = SynergyPredictor(
        checkpoint_path=str(ckpt_path),
        config=m_cfg,
        scaler_path=str(scaler_path),
        train_nsc_ids=["698037", "702294"],
        dti_store=dti_store,
        pathway_store=pw_store,
    )
    return pred


def test_explicit_doses_unit_no_default_and_molar_conversion(tmp_path):
    """doses_unit is strictly required ('uM' or 'M'), converts Molar once, and rejects invalid inputs."""
    pred = _build_test_predictor(tmp_path)
    sig = inspect.signature(SynergyPredictor.predict)
    assert sig.parameters["doses_unit"].default is inspect.Parameter.empty

    smi_a = AUTHORITATIVE_NSC_TO_SMILES["698037"][0]
    smi_b = AUTHORITATIVE_NSC_TO_SMILES["702294"][0]
    gex = np.ones(976, dtype=np.float32)
    doses_um = np.array([0.0, 0.1, 1.0, 10.0], dtype=np.float32)
    doses_m = doses_um * 1e-6

    with pytest.raises(TypeError):
        pred.predict(smi_a, smi_b, gex, doses_um, doses_um, nsc_a="698037", nsc_b="702294")

    with pytest.raises(ValueError, match="doses_unit"):
        pred.predict(smi_a, smi_b, gex, doses_um, doses_um, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="nM", nsc_a="698037", nsc_b="702294")

    out_um = pred.predict(smi_a, smi_b, gex, doses_um, doses_um, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="698037", nsc_b="702294")
    out_m = pred.predict(smi_a, smi_b, gex, doses_m, doses_m, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="M", nsc_a="698037", nsc_b="702294")
    np.testing.assert_allclose(out_um["predicted_viability_matrix"], out_m["predicted_viability_matrix"], atol=1e-5)

    # Reject negative/NaN doses and boolean cell-line expression arrays
    with pytest.raises(ValueError):
        pred.predict(smi_a, smi_b, gex, np.array([0.0, -1.0, 1.0, 2.0]), doses_um, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="698037", nsc_b="702294")
    with pytest.raises(ValueError, match="boolean"):
        pred.predict(smi_a, smi_b, np.ones(976, dtype=bool), doses_um, doses_um, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="698037", nsc_b="702294")


def test_training_pair_ordering_and_transpose_restoration(tmp_path):
    """Verify Drug1 <= Drug2 alphabetical ordering, explicit name fallback, and transposed matrix restoration."""
    assert len(AUTHORITATIVE_NSC_TO_DRUG_NAME) == 101
    pred = _build_test_predictor(tmp_path)

    # NSC 698037 = Pemetrexed disodium, NSC 702294 = Estramustine phosphate sodium ('E...' <= 'P...')
    assert AUTHORITATIVE_NSC_TO_DRUG_NAME["702294"] < AUTHORITATIVE_NSC_TO_DRUG_NAME["698037"]
    swapped, name_a, name_b = pred.order_pair_like_training(nsc_a="698037", nsc_b="702294")
    assert swapped is True

    # Missing both NSC and explicit drug name must fail loudly
    with pytest.raises(ValueError, match="Drug identity"):
        pred.order_pair_like_training()

    smi_est = AUTHORITATIVE_NSC_TO_SMILES["702294"][0]
    smi_pem = AUTHORITATIVE_NSC_TO_SMILES["698037"][0]
    gex = np.ones(976, dtype=np.float32)
    da = np.array([0.0, 0.2, 2.0, 20.0], dtype=np.float32)
    db = np.array([0.0, 0.5, 5.0, 50.0], dtype=np.float32)

    out_canon = pred.predict(smi_est, smi_pem, gex, da, db, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="702294", nsc_b="698037")
    out_rev = pred.predict(smi_pem, smi_est, gex, db, da, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="698037", nsc_b="702294")

    np.testing.assert_allclose(
        out_rev["predicted_viability_matrix"],
        out_canon["predicted_viability_matrix"].T,
        rtol=1e-5,
        atol=1e-3,
    )
    assert np.isclose(out_rev["pharmacological_parameters"]["c1"], out_canon["pharmacological_parameters"]["c2"], rtol=1e-5)
    assert np.isclose(out_rev["pharmacological_parameters"]["c2"], out_canon["pharmacological_parameters"]["c1"], rtol=1e-5)

    # Without NSC IDs, explicit drug names enforce exact same ordering
    out_names = pred.predict(
        smi_pem, smi_est, gex, db, da, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM",
        drug_name_a=AUTHORITATIVE_NSC_TO_DRUG_NAME["698037"],
        drug_name_b=AUTHORITATIVE_NSC_TO_DRUG_NAME["702294"],
        drug_a_dti=np.ones(2048, dtype=np.float32),
        drug_b_dti=np.full(2048, 0.5, dtype=np.float32),
        drug_a_pathway=np.linspace(0.0, 1.0, 16, dtype=np.float32),
        drug_b_pathway=np.linspace(1.0, 2.0, 16, dtype=np.float32),
    )
    np.testing.assert_allclose(out_names["predicted_viability_matrix"], out_rev["predicted_viability_matrix"], rtol=1e-5, atol=1e-3)

    # Batch prediction with all items swapped AND asymmetric dose grids (M=4 vs N=6)
    da_asym = np.array([[0.0, 0.1, 1.0, 10.0]], dtype=np.float32)
    db_asym = np.array([[0.0, 0.2, 2.0, 20.0, 50.0, 100.0]], dtype=np.float32)
    out_b_asym = pred.predict_batch(
        [smi_pem], [smi_est], np.expand_dims(gex, 0), db_asym, da_asym,
        cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a_list=["698037"], nsc_b_list=["702294"],
    )
    assert out_b_asym["predicted_viability_matrix"].shape == (1, 6, 4)
    out_single_asym = pred.predict(
        smi_est, smi_pem, gex, da_asym[0], db_asym[0],
        cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM", nsc_a="702294", nsc_b="698037",
    )
    np.testing.assert_allclose(
        out_b_asym["predicted_viability_matrix"][0],
        out_single_asym["predicted_viability_matrix"].T,
        rtol=1e-5,
        atol=1e-3,
    )


def test_metrics_spearman_grouped_and_per_surface_topk():
    """Verify Spearman ties, NaN rejection, per-surface localization, and grouped metrics."""
    rng = np.random.default_rng(10)
    y_true = rng.uniform(5.0, 140.0, size=(8, 4, 4))
    y_pred = y_true + rng.normal(0.0, 4.0, size=(8, 4, 4))
    res = calculate_metrics(y_pred, y_true)
    assert np.isclose(res["spearman"], spearmanr(y_pred.flatten(), y_true.flatten())[0], atol=1e-10)
    assert np.isclose(res["pearson"], pearsonr(y_pred.flatten(), y_true.flatten())[0], atol=1e-10)

    bad = y_pred.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        calculate_metrics(bad, y_true)

    surf_res = calculate_per_surface_metrics(y_pred, y_true)
    assert "surface_rmse_mean" in surf_res and "surface_spearman_median" in surf_res

    topk = calculate_per_surface_topk_metrics(y_pred, y_true)
    assert "per_surface_top1_precision" in topk and "per_surface_top2_hit_rate" in topk

    records = [{"nsc_a": str(i), "nsc_b": str(i + 10), "cell_line_name": "MCF7" if i < 4 else "A549", "viability_matrix": y_true[i]} for i in range(8)]
    grp = calculate_grouped_metrics(y_pred, y_true, records, verify_alignment=True)
    assert len(grp["by_cell_line"]) == 2
