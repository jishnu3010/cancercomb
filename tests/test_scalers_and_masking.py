"""Phase 2 & 3 tests: Train-only DescriptorScaler, pathway standardization, PC1 check, and missing-modality masking."""

import logging
import os

import numpy as np
import pandas as pd
import pytest
import rdkit
import torch

from blocks.multimodal_drug_encoder import MultimodalDrugEncoder
from cancercombo import CancerCombo
from config import load_config
from dataset import (
    DescriptorScaler,
    DrugComboDataset,
    load_descriptor_scaler,
    load_descriptor_scaler_pkl,
    load_pathway_embeddings,
    save_descriptor_scaler,
    save_descriptor_scaler_pkl,
)
from descriptor_schema import EXPECTED_DESCRIPTOR_SHA256
from precompute_molecular_features import fit_scenario_scaler
from preprocessor import MolecularPreprocessor, get_preprocessing_metadata

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_meta():
    prep = MolecularPreprocessor()
    return {
        "morgan_nbits": 1024,
        "morgan_radius": 2,
        "n_descriptors": 200,
        "descriptor_count": 200,
        "descriptor_names": list(prep.descriptor_names[:200]),
        "rdkit_version": str(rdkit.__version__),
        "key_type": "NSC",
        "descriptor_sha256": EXPECTED_DESCRIPTOR_SHA256,
        "standardisation": get_preprocessing_metadata(preprocessor=prep)["standardisation"],
    }


def test_train_only_descriptor_scaler_and_duplicate_invariance(tmp_path):
    """Validation/test drugs cannot influence scaler stats; duplicate grid combinations do not alter stats."""
    meta = _make_meta()
    features = {
        "10": {"descriptors": torch.full((200,), 5.0), "morgan": torch.zeros(1024)},
        "20": {"descriptors": torch.full((200,), 15.0), "morgan": torch.zeros(1024)},
        "99": {"descriptors": torch.full((200,), 99999.0), "morgan": torch.zeros(1024)},
        "metadata": meta,
        "__metadata__": meta,
    }
    feat_path = str(tmp_path / "feat.pt")
    torch.save(features, feat_path)

    split_df = pd.DataFrame({
        "nsc_a": ["10", "20", "10", "10", "99", "99"],
        "nsc_b": ["20", "10", "20", "20", "99", "99"],
        "split": [1, 1, 1, 1, 2, 3],
    })
    split_path = str(tmp_path / "split.csv")
    split_df.to_csv(split_path, index=False)

    scaler_out = str(tmp_path / "scaler.npz")
    scaler = fit_scenario_scaler(split_path, feat_path, scaler_out)
    assert scaler.is_fitted
    np.testing.assert_allclose(scaler.mean_vec, np.full(200, 10.0, dtype=np.float32))
    np.testing.assert_allclose(scaler.median_vec, np.full(200, 10.0, dtype=np.float32))

    # Hash check rejects wrong train NSCs or missing train_nsc_ids
    with pytest.raises(ValueError, match="train_nsc_ids must be provided"):
        load_descriptor_scaler(scaler_out, train_nsc_ids=None)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_descriptor_scaler(scaler_out, train_nsc_ids=["10", "999"])


def test_pathway_scaling_pc1_warning_and_persistence(tmp_path, caplog):
    """Train-only pathway z-score scaling clips to [-5, 5], preserves mask=0 zeros, and warns when PC1 > 0.95."""
    scaler = DescriptorScaler()
    scaler.fit([np.ones(200, dtype=np.float32), np.full(200, 3.0, dtype=np.float32)])

    # Create high-PC1 (>95%) synthetic training pathway vectors
    pw_vecs = [np.full(16, float(i + 1), dtype=np.float32) + np.random.RandomState(i).normal(0, 0.01, 16).astype(np.float32)
               for i in range(10)]
    with caplog.at_level(logging.WARNING, logger="CancerCombo"):
        scaler.fit_pathway(pw_vecs)

    assert scaler.pathway_fitted is True
    assert scaler.pathway_pc1_variance_ratio is not None and scaler.pathway_pc1_variance_ratio > 0.95
    assert any("PC1 variance ratio" in rec.message for rec in caplog.records)

    # Normal transform bounded in [-5, 5], missing mask=0 stays exact zeros
    scaled = scaler.transform_pathway(np.full(16, 100.0, dtype=np.float32), mask=1.0)
    assert np.all(scaled <= 5.0) and np.all(scaled >= -5.0)
    zeros = scaler.transform_pathway(np.full(16, 100.0, dtype=np.float32), mask=0.0)
    np.testing.assert_array_equal(zeros, np.zeros(16, dtype=np.float32))

    # Persist and reload via both .npz and .pkl
    npz_path = str(tmp_path / "s.npz")
    pkl_path = str(tmp_path / "s.pkl")
    nscs = ["10", "20"]
    save_descriptor_scaler(scaler, npz_path, nscs)
    save_descriptor_scaler_pkl(scaler, pkl_path, nscs)
    s_npz = load_descriptor_scaler(npz_path, nscs)
    s_pkl = load_descriptor_scaler_pkl(pkl_path, nscs)
    np.testing.assert_allclose(s_npz.pathway_mean_vec, scaler.pathway_mean_vec)
    np.testing.assert_allclose(s_pkl.pathway_mean_vec, scaler.pathway_mean_vec)
    np.testing.assert_allclose(s_npz.transform_pathway(pw_vecs[0], 1.0), scaler.transform_pathway(pw_vecs[0], 1.0))


def test_real_scenario3_scaler_has_pathway_and_pc1_warning():
    """Verify regenerated Scenario 3 scaler includes pathway stats & observed PC1 ratio > 0.95."""
    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    pw_xlsx = os.path.join(ROOT_DIR, "data", "drug_pathway_embeddings.xlsx")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    if not (os.path.exists(s3_npz) and os.path.exists(pw_xlsx) and os.path.exists(s3_csv)):
        pytest.skip("Regenerated Scenario 3 scaler or real dataset files absent")

    from dataset import extract_scenario_nscs
    train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(s3_csv))
    scaler = load_descriptor_scaler(s3_npz, train_nscs)
    assert scaler.pathway_fitted is True
    assert scaler.pathway_num_train_drugs == 57
    assert scaler.pathway_pc1_variance_ratio > 0.95


def test_pathway_scaler_validation_and_no_silent_fallback(tmp_path):
    """Verify transform_pathway, DrugComboDataset, and SynergyPredictor fail loudly on missing/invalid pathway scaler stats."""
    from evaluate import build_checkpoint_metadata
    from predictor import SynergyPredictor

    valid_pw = np.ones(16, dtype=np.float32)

    # 1. pathway_fitted=False raises ValueError when mask=1.0
    unfitted = DescriptorScaler()
    unfitted.fit([np.ones(200, dtype=np.float32), np.zeros(200, dtype=np.float32)])
    with pytest.raises(ValueError, match="Pathway scaler is not fitted"):
        unfitted.transform_pathway(valid_pw, mask=1.0)
    # Intentionally disabled (mask=0.0) still returns zeros
    np.testing.assert_array_equal(unfitted.transform_pathway(valid_pw, mask=0.0), np.zeros(16, dtype=np.float32))

    # 2. Missing mean or std
    s_no_mean = DescriptorScaler()
    s_no_mean.fit_pathway([np.zeros(16), np.ones(16)])
    s_no_mean.pathway_mean_vec = None
    with pytest.raises(ValueError, match="pathway_mean_vec"):
        s_no_mean.transform_pathway(valid_pw, mask=1.0)

    s_no_std = DescriptorScaler()
    s_no_std.fit_pathway([np.zeros(16), np.ones(16)])
    s_no_std.pathway_std_vec = None
    with pytest.raises(ValueError, match="pathway_std_vec"):
        s_no_std.transform_pathway(valid_pw, mask=1.0)

    # 3. Wrong dimension
    s_bad_dim = DescriptorScaler()
    s_bad_dim.fit_pathway([np.zeros(16), np.ones(16)])
    s_bad_dim.pathway_mean_vec = np.zeros(8, dtype=np.float32)
    with pytest.raises(ValueError, match="dimension mismatch"):
        s_bad_dim.transform_pathway(valid_pw, mask=1.0)
    s_ok = DescriptorScaler()
    s_ok.fit_pathway([np.zeros(16), np.ones(16)])
    with pytest.raises(ValueError, match="shape"):
        s_ok.transform_pathway(np.ones(8, dtype=np.float32), mask=1.0)

    # 4. Non-finite scaler stats & non-positive std
    s_nan = DescriptorScaler()
    s_nan.fit_pathway([np.zeros(16), np.ones(16)])
    s_nan.pathway_mean_vec[0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        s_nan.transform_pathway(valid_pw, mask=1.0)

    s_zero_std = DescriptorScaler()
    s_zero_std.fit_pathway([np.zeros(16), np.ones(16)])
    s_zero_std.pathway_std_vec[0] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        s_zero_std.transform_pathway(valid_pw, mask=1.0)

    # 5. Non-finite input vector
    with pytest.raises(ValueError, match="Non-finite"):
        s_ok.transform_pathway(np.full(16, np.nan, dtype=np.float32), mask=1.0)

    # 6. DrugComboDataset and SynergyPredictor reject unfitted pathway scaler when pathway_store is active
    pw_store = {"10": np.ones(16, dtype=np.float32)}
    with pytest.raises(ValueError, match="Pathway scaler is not fitted"):
        DrugComboDataset([], {}, drug_feature_store={"10": {}}, descriptor_scaler=unfitted, pathway_store=pw_store)

    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    ckpt_p = str(tmp_path / "pw_guard.ckpt")
    scaler_p = str(tmp_path / "unfitted_pw.npz")
    save_descriptor_scaler(unfitted, scaler_p, train_nsc_ids=["10"])
    torch.save({"state_dict": model.state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)
    with pytest.raises(ValueError, match="Pathway scaler is not fitted"):
        SynergyPredictor(
            checkpoint_path=ckpt_p, config=m_cfg, scaler_path=scaler_p,
            train_nsc_ids=["10"], pathway_store=pw_store,
        )


def test_current_architecture_docs_consistency():
    """Verify active architecture docs reflect 5,915,400 total parameters and 512->256->128->64->1 heads."""
    with open(os.path.join(ROOT_DIR, "docs", "ARCHITECTURE.md"), "r", encoding="utf-8") as f:
        arch_doc = f.read()
    with open(os.path.join(ROOT_DIR, "README.md"), "r", encoding="utf-8") as f:
        readme_doc = f.read()
    assert "5,915,400" in arch_doc
    assert "512 -> 256 -> 128 -> 64 -> 1" in arch_doc
    assert "5,915,400" in readme_doc


def test_pathway_missingness_and_train_inference_consistency(tmp_path):
    """Verify missing pathway drugs stay zero-masked across dataset/predictor, receive zero attention weight, and present drugs match identically."""
    from blocks.multimodal_drug_encoder import BiologyAttentionPooling
    from dataset import extract_scenario_nscs, load_dti_embeddings, load_nci60_gex, load_precomputed_drug_features
    from evaluate import build_checkpoint_metadata
    from predictor import SynergyPredictor

    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    pw_xlsx = os.path.join(ROOT_DIR, "data", "drug_pathway_embeddings.xlsx")
    dti_xlsx = os.path.join(ROOT_DIR, "data", "drug_target_embeddings_2048.xlsx")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    raw_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    gex_csv = os.path.join(ROOT_DIR, "data", "features", "NCI-60_landmark_gex.csv")
    if not all(os.path.exists(p) for p in (s3_npz, pw_xlsx, dti_xlsx, s3_csv, raw_pt, gex_csv)):
        pytest.skip("Real Scenario 3 artifacts absent")

    train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(s3_csv))
    scaler = load_descriptor_scaler(s3_npz, train_nscs)
    pw_store = load_pathway_embeddings(pw_xlsx)
    dti_store = load_dti_embeddings(dti_xlsx)
    feat_store = load_precomputed_drug_features(raw_pt)
    if "762" not in feat_store:
        from preprocessor import get_shared_preprocessor
        m_762, d_762 = get_shared_preprocessor(1024, 2, 200).generate_molecular_features("CN(CCCl)CCCl.Cl", raise_on_invalid=True)
        feat_store = dict(feat_store)
        feat_store["762"] = {"morgan": torch.from_numpy(m_762), "descriptors": torch.from_numpy(d_762)}
    gex_dict = load_nci60_gex(gex_csv, 976)

    # Confirm exact 5 missing pathway drugs: 45388, 762, 77213 (train), 92859 (val), 85998 (test)
    for miss_nsc in ("45388", "762", "77213", "92859", "85998"):
        assert miss_nsc not in pw_store

    # Compare DrugComboDataset vs SynergyPredictor for a pair with 1 missing-PW drug (762) and 1 present-PW drug (740)
    recs = [{
        "nsc_a": "740", "nsc_b": "762",
        "smiles_a": "CN(CC1=CN=C2C(=N1)C(=NC(=N2)N)N)C3=CC=C(C=C3)C(=O)NC(CCC(=O)O)C(=O)O",
        "smiles_b": "CN(CCCl)CCCl.Cl",
        "cell_line_name": next(iter(gex_dict.keys())),
        "doses_a": [0.0, 1e-7, 1e-6, 1e-5],
        "doses_b": [0.0, 1e-7, 1e-6, 1e-5],
        "viability_matrix": np.full((4, 4), 100.0, dtype=np.float32),
    }]
    ds = DrugComboDataset(
        recs, gex_dict, drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=raw_pt, dti_store=dti_store, pathway_store=pw_store,
    )
    item = ds[0]
    assert item["drug_a_m_pathway"].item() == 1.0
    assert item["drug_b_m_pathway"].item() == 0.0
    np.testing.assert_array_equal(item["drug_b_pathway"].numpy(), np.zeros(16, dtype=np.float32))

    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    ckpt_p = str(tmp_path / "pw_parity.ckpt")
    torch.save({"state_dict": CancerCombo(m_cfg).state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)
    pred = SynergyPredictor(
        checkpoint_path=ckpt_p, config=m_cfg, scaler_path=s3_npz,
        train_nsc_ids=train_nscs, dti_store=dti_store, pathway_store=pw_store,
    )
    _, _, pwa, mpa = pred._resolve_single_bio("Drug A", "740", None, None, None, None)
    _, _, pwb, mpb = pred._resolve_single_bio("Drug B", "762", None, None, None, None)
    assert mpa == 1.0 and mpb == 0.0
    np.testing.assert_allclose(item["drug_a_pathway"].numpy(), pwa, atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(pwb, np.zeros(16, dtype=np.float32))

    # Missing pathway receives exact 0.0 attention weight in BiologyAttentionPooling
    pool = BiologyAttentionPooling(d_model=256)
    _, w = pool(torch.randn(1, 256), torch.randn(1, 256), torch.tensor([[1.0]]), torch.tensor([[0.0]]))
    assert w[0, 0].item() == 1.0 and w[0, 1].item() == 0.0


def test_missing_modality_masking_all_four_combos_and_mixed_batch():
    """Verify all 4 modality mask combos (1,1), (0,1), (1,0), (0,0) individually and in a mixed batch."""
    torch.manual_seed(0)
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    model.eval()

    bsz = 4
    morgan = torch.randn(bsz, 1024)
    desc = torch.randn(bsz, 200)
    cell = torch.randn(bsz, 976)
    dti_real = torch.randn(bsz, 2048)
    pw_real = torch.randn(bsz, 16)
    dti_noise = torch.randn(bsz, 2048) * 100.0
    pw_noise = torch.randn(bsz, 16) * 100.0
    doses_a = torch.tensor([[0.0, 0.1, 1.0, 10.0]] * bsz)
    doses_b = torch.tensor([[0.0, 0.2, 2.0, 20.0]] * bsz)

    with torch.no_grad():
        # 1. Uniform checks across all 4 (m_DTI, m_Pathway) patterns
        # (0, 0): biological contribution is identically 0 and Z == C
        m0 = torch.zeros(bsz, 1)
        m1 = torch.ones(bsz, 1)
        z_00, c_00 = model.drug_encoder(morgan, desc, dti_noise, pw_noise, m0, m0, return_components=True)
        assert torch.allclose(c_00["B"], torch.zeros_like(c_00["B"]), atol=0.0, rtol=0.0)
        assert torch.allclose(z_00, c_00["C"], atol=0.0, rtol=0.0)
        assert torch.all(torch.isfinite(c_00["bio_weights"]))

        # (0, 1): Pathway contributes, corrupted DTI excluded (zero attention weight on DTI)
        z_01a, c_01a = model.drug_encoder(morgan, desc, dti_real, pw_real, m0, m1, return_components=True)
        z_01b, c_01b = model.drug_encoder(morgan, desc, dti_noise, pw_real, m0, m1, return_components=True)
        assert torch.allclose(z_01a, z_01b, atol=0.0, rtol=0.0)
        assert torch.all(c_01a["bio_weights"][:, 0] == 0.0)
        assert torch.allclose(c_01a["bio_weights"][:, 1], torch.ones(bsz), atol=1e-6)

        # (1, 0): DTI contributes, corrupted Pathway excluded (zero attention weight on Pathway)
        z_10a, c_10a = model.drug_encoder(morgan, desc, dti_real, pw_real, m1, m0, return_components=True)
        z_10b, c_10b = model.drug_encoder(morgan, desc, dti_real, pw_noise, m1, m0, return_components=True)
        assert torch.allclose(z_10a, z_10b, atol=0.0, rtol=0.0)
        assert torch.all(c_10a["bio_weights"][:, 1] == 0.0)
        assert torch.allclose(c_10a["bio_weights"][:, 0], torch.ones(bsz), atol=1e-6)

        # (1, 1): Both modalities contribute with non-zero finite softmax weights summing to ~1
        z_11, c_11 = model.drug_encoder(morgan, desc, dti_real, pw_real, m1, m1, return_components=True)
        assert torch.all(torch.isfinite(z_11)) and not torch.allclose(z_11, c_11["C"])
        assert torch.allclose(c_11["bio_weights"].sum(dim=-1), torch.ones(bsz), atol=1e-6)

        # 2. Mixed batch with all 4 patterns simultaneously
        md_mix = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
        mp_mix = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
        z_mix, comp_mix = model.drug_encoder(morgan, desc, dti_real, pw_real, md_mix, mp_mix, return_components=True)
        assert torch.all(torch.isfinite(z_mix))
        assert torch.allclose(z_mix[3], comp_mix["C"][3], atol=0.0, rtol=0.0)
        assert torch.allclose(z_mix[0], z_11[0], atol=1e-5)
        assert torch.allclose(z_mix[1], z_01a[1], atol=1e-5)
        assert torch.allclose(z_mix[2], z_10a[2], atol=1e-5)

        # 3. Full-model end-to-end invariance when both bio masks == 0
        y_zero, _ = model(
            morgan, desc, morgan, desc, cell, doses_a, doses_b,
            torch.zeros(bsz, 2048), torch.zeros(bsz, 16), m0, m0,
            torch.zeros(bsz, 2048), torch.zeros(bsz, 16), m0, m0,
        )
        y_noise, _ = model(
            morgan, desc, morgan, desc, cell, doses_a, doses_b,
            dti_noise, pw_noise, m0, m0, dti_noise, pw_noise, m0, m0,
        )
        assert torch.allclose(y_zero, y_noise, atol=0.0, rtol=0.0)


def test_cell_line_encoder_output_shape_gene_order_and_gradients():
    """Verify CellLineEncoder (Cell-Line Expression Encoder) emits [B, 300, 256] learned latent tokens with renamed attributes, exact math parity, and intact gradients."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    cell_enc = model.cell_enc

    # Verify renamed attributes exist and misleading pathway_* attributes are absent
    for new_attr in ("expression_to_token_scores", "token_score_projection", "cell_token_embeddings"):
        assert hasattr(cell_enc, new_attr)
    for old_attr in ("pathway_map", "pathway_projection", "pathway_embeddings"):
        assert not hasattr(cell_enc, old_attr)

    # Verify mathematical equivalence in eval mode: T_i = f(W x + b)_i * E_i
    cell_enc.eval()
    x_eval = torch.randn(4, 976)
    with torch.no_grad():
        tokens_eval = cell_enc(x_eval)
        scores_ref = cell_enc.token_score_projection(cell_enc.expression_to_token_scores(x_eval))
        tokens_ref = scores_ref.unsqueeze(-1) * cell_enc.cell_token_embeddings.unsqueeze(0)
        assert torch.allclose(tokens_eval, tokens_ref, atol=0.0, rtol=0.0)

    model.train()
    x = torch.randn(4, 976, requires_grad=True)
    tokens = cell_enc(x)
    assert tokens.shape == (4, 300, 256)
    assert torch.all(torch.isfinite(tokens))
    tokens.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad)) and x.grad.abs().sum().item() > 0
    params = list(cell_enc.parameters())
    assert len(params) == 7
    for p in params:
        assert p.grad is not None and p.grad.abs().sum().item() > 0

    gex_csv = os.path.join(ROOT_DIR, "data", "features", "NCI-60_landmark_gex.csv")
    if os.path.exists(gex_csv):
        import pandas as pd
        from dataset import load_nci60_gex
        df = pd.read_csv(gex_csv)
        assert df.shape[0] == 976
        gex_map = load_nci60_gex(gex_csv, target_dim=976)
        assert len(gex_map) >= 60


def test_biology_attention_pooling_extreme_scores_and_gradients():
    """BiologyAttentionPooling excludes masked scores before exp() and stays finite under extreme scores."""
    from unittest.mock import patch
    from blocks.multimodal_drug_encoder import BiologyAttentionPooling

    pool = BiologyAttentionPooling(d_model=256)
    pool.train()

    # 1. Force extreme positive (+1e4) on masked slot and negative (-1e10) on valid slot
    # Old implementation computed exp(1e4 - (-1e10)) -> inf * 0 = NaN!
    cases = [
        (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1e4]])),     # DTI valid, PW masked w/ +1e4
        (torch.tensor([[0.0, 1.0]]), torch.tensor([[1e4, 0.0]])),     # DTI masked w/ +1e4, PW valid
        (torch.tensor([[1.0, 1.0]]), torch.tensor([[1e4, -1e4]])),    # Both valid, extreme +/- gap
        (torch.tensor([[1.0, 0.0]]), torch.tensor([[-1e10, 1e10]])),  # Valid extreme negative, masked +1e10
        (torch.tensor([[0.0, 0.0]]), torch.tensor([[1e4, 1e4]])),     # Both missing w/ +1e4
    ]
    for masks, fake_scores in cases:
        T = torch.randn(1, 256, requires_grad=True)
        P = torch.randn(1, 256, requires_grad=True)
        m_dti = masks[:, 0]
        m_pw = masks[:, 1]
        with patch.object(pool.v_attn, "forward", return_value=fake_scores.unsqueeze(-1)):
            B, w = pool(T, P, m_dti, m_pw)
        assert torch.all(torch.isfinite(B)), f"Non-finite B for masks={masks}, scores={fake_scores}"
        assert torch.all(torch.isfinite(w)), f"Non-finite weights for masks={masks}, scores={fake_scores}"
        if m_dti.item() == 0.0 and m_pw.item() == 0.0:
            assert torch.all(B == 0.0)
            assert torch.all(w == 0.0)
        elif m_dti.item() == 1.0 and m_pw.item() == 0.0:
            assert torch.isclose(w[0, 0], torch.tensor(1.0), atol=1e-6)
            assert w[0, 1].item() == 0.0
        elif m_dti.item() == 0.0 and m_pw.item() == 1.0:
            assert w[0, 0].item() == 0.0
            assert torch.isclose(w[0, 1], torch.tensor(1.0), atol=1e-6)
        B.sum().backward()
        assert T.grad is not None and torch.all(torch.isfinite(T.grad))
        assert P.grad is not None and torch.all(torch.isfinite(P.grad))
        if m_dti.item() == 0.0:
            assert torch.all(T.grad == 0.0)
        if m_pw.item() == 0.0:
            assert torch.all(P.grad == 0.0)

    # 2. NaN in masked tensor slot must not poison output
    T_nan = torch.full((1, 256), float("nan"))
    P_ok = torch.ones(1, 256)
    B_safe, w_safe = pool(T_nan, P_ok, torch.tensor([0.0]), torch.tensor([1.0]))
    assert torch.all(torch.isfinite(B_safe)) and torch.all(torch.isfinite(w_safe))


def test_separated_encoder_and_modality_dropout_config(tmp_path):
    """Encoder dropout and DTI/Pathway/joint modality dropouts are configured and applied independently."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert m_cfg.dropout == 0.2
    assert m_cfg.pathway_encoder_dropout == 0.20
    assert m_cfg.dti_modality_dropout == 0.20
    assert m_cfg.pathway_modality_dropout == 0.20
    assert m_cfg.both_biology_dropout == 0.10

    with open(os.path.join(ROOT_DIR, "config.yaml"), "r", encoding="utf-8") as f:
        orig_yaml = f.read()
    mod_yaml = orig_yaml.replace("pathway_encoder_dropout: 0.20", "pathway_encoder_dropout: 0.0").replace(
        "pathway_modality_dropout: 0.20", "pathway_modality_dropout: 0.35"
    )
    cfg_path = tmp_path / "split_dropouts.yaml"
    cfg_path.write_text(mod_yaml, encoding="utf-8")
    mod_cfg, _ = load_config(str(cfg_path))
    assert mod_cfg.pathway_encoder_dropout == 0.0
    assert mod_cfg.pathway_modality_dropout == 0.35

    enc = MultimodalDrugEncoder(mod_cfg)
    assert enc.p_dti_drop == 0.20
    assert enc.p_pathway_drop == 0.35
    assert enc.p_both_bio_drop == 0.10
    assert not any(isinstance(m, torch.nn.Dropout) for m in enc.pathway_enc.net)
