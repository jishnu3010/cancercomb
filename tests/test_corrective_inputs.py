"""Regression tests for scientific input validation and artifact isolation."""
import numpy as np
import pytest
import rdkit
import torch

from config import load_config
from descriptor_schema import validate_descriptor_schema
from export_scenario_predictions import export_predictions
from gene_schema import EXPECTED_GENE_ORDER_SHA256, get_authoritative_gene_names
from main import run_prediction_cli
from predictor import EXPRESSION_CONVENTION, SynergyPredictor
from blocks.multimodal_drug_encoder import MultimodalDrugEncoder


def test_rdkit_guard_after_schema_cache(monkeypatch):
    validate_descriptor_schema()
    monkeypatch.setattr(rdkit, "__version__", "2026.03.6")
    with pytest.raises(RuntimeError, match="2025.09.4"):
        validate_descriptor_schema()


def test_external_expression_contract():
    pred = SynergyPredictor.__new__(SynergyPredictor)
    genes = get_authoritative_gene_names()
    pred.expected_gene_names = genes
    pred.expected_gene_order_sha256 = EXPECTED_GENE_ORDER_SHA256
    values = np.arange(976, dtype=np.float32)
    check = pred._expression_array
    np.testing.assert_array_equal(check(values, (976,), genes, EXPRESSION_CONVENTION), values)
    for bad in (values[:-1], np.full(976, np.nan), np.full(976, np.inf),
                [True] + [0.] * 975, ["0"] * 976):
        with pytest.raises(ValueError):
            check(bad, (976,), genes, EXPRESSION_CONVENTION)
    for labels, convention in ((None, EXPRESSION_CONVENTION), (genes[::-1], EXPRESSION_CONVENTION),
                               (genes, "raw_counts"), (genes, None)):
        with pytest.raises(ValueError):
            check(values, (976,), labels, convention)


def test_cli_requires_real_named_expression(tmp_path):
    checkpoint = tmp_path / "placeholder"
    checkpoint.touch()
    with pytest.raises(ValueError, match="explicit cell-line"):
        run_prediction_cli(str(checkpoint))
    with pytest.raises(FileNotFoundError, match="gene expression file"):
        run_prediction_cli(str(checkpoint), cell_line="MCF7", gex_path=str(tmp_path / "missing.csv"))
    with pytest.raises(ValueError, match="Unknown cell"):
        run_prediction_cli(str(checkpoint), cell_line="unrelated-MCF7")


def test_export_rejects_missing_requested_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Requested checkpoint"):
        export_predictions(checkpoint_path=str(tmp_path / "missing.ckpt"))


def test_mean_pool_uses_post_dropout_masks_and_chemistry_fallback():
    config,_ = load_config()
    config.pooling_mode = "mean"
    enc = MultimodalDrugEncoder(config).train()
    enc.p_both_bio_drop = 1
    args = [torch.ones(2,dim) for dim in (1024,200,2048,16,1,1)]
    z,c = enc(*args, return_components=True)
    torch.testing.assert_close(c["C"], (c["M"]+c["R"])/2)
    for key in ("eff_m_dti","eff_m_pathway","B","bio_weights"):
        assert torch.count_nonzero(c[key]) == 0
    torch.testing.assert_close(z,c["C"])
def test_legacy_scaler_lookup_stays_with_checkpoint(tmp_path):
    import json
    from dataset import load_preprocessing_and_scaler_for_checkpoint

    run = tmp_path / "experiment"
    run.mkdir()
    sidecar = run / "preprocessing_config.json"
    sidecar.write_text(json.dumps({"scaler_npz_file": "../baseline/scaler.npz"}))
    with pytest.raises(ValueError, match="outside the checkpoint directory"):
        load_preprocessing_and_scaler_for_checkpoint(str(run / "model.ckpt"))
    sidecar.write_text(json.dumps({"scaler_npz_file": "missing.npz"}))
    (run / "descriptor_scaler.pkl").touch()
    with pytest.raises(FileNotFoundError, match="No DescriptorScaler"):
        load_preprocessing_and_scaler_for_checkpoint(str(run / "model.ckpt"))


def test_resolve_device_and_artifact_path_helpers(monkeypatch, tmp_path):
    from helpers import resolve_artifact_path, resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("cuda") == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cuda") == torch.device("cpu")
    assert resolve_device(None) == torch.device("cpu")

    csv_fallback = tmp_path / "alt.csv"
    csv_fallback.write_text("col\n1\n", encoding="utf-8")
    missing_xlsx = str(tmp_path / "missing.xlsx")
    assert resolve_artifact_path(missing_xlsx, (missing_xlsx, str(csv_fallback))) == str(csv_fallback)


def test_export_predictions_rejects_invalid_split_type(tmp_path):
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.touch()
    with pytest.raises(ValueError, match="Unsupported split_type"):
        export_predictions(checkpoint_path=str(ckpt), split_type="validation")


def test_predictor_missing_scenario_with_scaler_hash_raises_value_error(tmp_path):
    from evaluate import build_checkpoint_metadata

    m_cfg, _ = load_config()
    ckpt_path = tmp_path / "bad_meta.ckpt"
    meta = build_checkpoint_metadata(m_cfg)
    meta["descriptor_scaler_hash"] = "abc123"
    torch.save({"state_dict": {}, "config": m_cfg, **meta}, ckpt_path)
    with pytest.raises(ValueError, match="without 'scenario' metadata"):
        SynergyPredictor(checkpoint_path=str(ckpt_path), config=m_cfg)
