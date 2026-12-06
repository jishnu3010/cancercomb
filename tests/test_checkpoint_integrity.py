import dataclasses
import os
import subprocess
import sys

import pytest
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cancercombo import CancerCombo
from config import load_config
from evaluate import (
    build_artifact_context,
    build_checkpoint_metadata,
    compute_code_revision_hash,
    compute_config_hash,
    compute_file_sha256,
    compute_train_nsc_hash,
    load_checkpoint_strictly,
    validate_checkpoint_compatibility,
)


def _make_dummy_artifacts(tmp_path):
    split_p = tmp_path / "split_s3.csv"
    split_p.write_text("nsc_a,nsc_b,split\n1,2,1\n", encoding="utf-8")
    feat_p = tmp_path / "feat.pt"
    feat_p.write_bytes(b"feature-store-v1")
    scaler_p = tmp_path / "scaler_s3.npz"
    scaler_p.write_bytes(b"scaler-v1")
    dti_p = tmp_path / "dti.xlsx"
    dti_p.write_bytes(b"dti-v1")
    pw_p = tmp_path / "pw.xlsx"
    pw_p.write_bytes(b"pw-v1")
    gex_p = tmp_path / "gex.csv"
    gex_p.write_bytes(b"gex-v1")
    return {
        "split_path": str(split_p),
        "feature_store_path": str(feat_p),
        "scaler_path": str(scaler_p),
        "dti_path": str(dti_p),
        "pathway_path": str(pw_p),
        "gex_path": str(gex_p),
    }


def test_hashes_are_deterministic(tmp_path):
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    f = tmp_path / "sample.bin"
    f.write_bytes(b"abc123")
    assert compute_file_sha256(str(f)) == compute_file_sha256(str(f))
    assert compute_config_hash(m_cfg) == compute_config_hash(m_cfg)
    assert compute_code_revision_hash() == compute_code_revision_hash()
    assert compute_train_nsc_hash(["10", "2", "NSC-10"]) == compute_train_nsc_hash(["2", "10"])


def test_checkpoint_metadata_and_negative_rejections(tmp_path):
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    arts = _make_dummy_artifacts(tmp_path)

    ctx_s3 = build_artifact_context(
        m_cfg,
        scenario=3,
        train_nsc_ids=["1", "2"],
        seed=42,
        fold=None,
        **arts,
    )
    meta_s3 = build_checkpoint_metadata(m_cfg, artifact_context=ctx_s3)
    ckpt_path = tmp_path / "s3_valid.ckpt"
    torch.save({"state_dict": model.state_dict(), "config": m_cfg, **meta_s3}, ckpt_path)

    # 0. Exact match passes
    loaded = load_checkpoint_strictly(model, str(ckpt_path), config=m_cfg, expected_context=ctx_s3)
    assert loaded["scenario"] == 3

    # 1. Scenario 1 checkpoint requested for Scenario 3 -> reject
    ctx_s1 = dict(ctx_s3, scenario=1)
    ckpt_s1 = tmp_path / "s1.ckpt"
    torch.save({"state_dict": model.state_dict(), "config": m_cfg, **build_checkpoint_metadata(m_cfg, artifact_context=ctx_s1)}, ckpt_s1)
    with pytest.raises(ValueError, match="scenario"):
        load_checkpoint_strictly(model, str(ckpt_s1), config=m_cfg, expected_context=ctx_s3)

    # 2. Scenario 2 checkpoint requested for Scenario 3 -> reject
    ctx_s2 = dict(ctx_s3, scenario=2)
    ckpt_s2 = tmp_path / "s2.ckpt"
    torch.save({"state_dict": model.state_dict(), "config": m_cfg, **build_checkpoint_metadata(m_cfg, artifact_context=ctx_s2)}, ckpt_s2)
    with pytest.raises(ValueError, match="scenario"):
        load_checkpoint_strictly(model, str(ckpt_s2), config=m_cfg, expected_context=ctx_s3)

    # 3. Different split hash -> reject
    bad_split = dict(ctx_s3, split_sha256="deadbeef" * 8)
    with pytest.raises(ValueError, match="split_sha256"):
        load_checkpoint_strictly(model, str(ckpt_path), config=m_cfg, expected_context=bad_split)

    # 4. Different scaler hash -> reject
    bad_scaler = dict(ctx_s3, descriptor_scaler_hash="cafebabe" * 8)
    with pytest.raises(ValueError, match="descriptor_scaler_hash"):
        load_checkpoint_strictly(model, str(ckpt_path), config=m_cfg, expected_context=bad_scaler)

    # 5. Different molecular feature-store hash -> reject
    bad_feat = dict(ctx_s3, molecular_feature_store_hash="01234567" * 8)
    with pytest.raises(ValueError, match="molecular_feature_store_hash"):
        load_checkpoint_strictly(model, str(ckpt_path), config=m_cfg, expected_context=bad_feat)

    # 6. Incompatible model configuration -> reject
    m_cfg_diff = dataclasses.replace(m_cfg, d_ff=1024)
    bad_cfg_ctx = dict(ctx_s3, config_hash=compute_config_hash(m_cfg_diff))
    with pytest.raises(ValueError, match="config_hash"):
        validate_checkpoint_compatibility(loaded, m_cfg, expected_context=bad_cfg_ctx)

    # 7. Different fold -> reject
    bad_fold = dict(ctx_s3, fold=1)
    with pytest.raises(ValueError, match="fold"):
        load_checkpoint_strictly(model, str(ckpt_path), config=m_cfg, expected_context=bad_fold)

    # 8. Legacy checkpoint missing provenance metadata -> reject by default, allow only with explicit override
    legacy_meta = {
        "e_min": float(m_cfg.e_min),
        "e_max": float(m_cfg.e_max),
        "preprocessing_policy_version": meta_s3["preprocessing_policy_version"],
        "feature_schema_version": meta_s3["feature_schema_version"],
    }
    legacy_ckpt = tmp_path / "legacy.ckpt"
    torch.save({"state_dict": model.state_dict(), "config": m_cfg, **legacy_meta}, legacy_ckpt)
    with pytest.raises(ValueError, match="Legacy checkpoint"):
        load_checkpoint_strictly(model, str(legacy_ckpt), config=m_cfg, expected_context=ctx_s3, allow_legacy=False)

    load_checkpoint_strictly(model, str(legacy_ckpt), config=m_cfg, expected_context=ctx_s3, allow_legacy=True)


def test_evaluate_cli_does_not_silently_fallback_on_missing_checkpoint(tmp_path):
    missing_ckpt = tmp_path / "does_not_exist.ckpt"
    proc = subprocess.run(
        [sys.executable, "evaluate.py", "--checkpoint", str(missing_ckpt), "--scenario", "3"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "does not exist" in proc.stdout
