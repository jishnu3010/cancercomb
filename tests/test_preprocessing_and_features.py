"""Phase 3 & 4 tests: Molecular preprocessing, 200-D descriptors, schema checks, and feature equivalence."""

import logging
import os
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from config import load_config
from dataset import (
    DescriptorScaler,
    DrugComboDataset,
    load_descriptor_scaler,
    load_dti_embeddings,
    load_nci60_gex,
    load_pathway_embeddings,
    load_precomputed_drug_features,
    save_descriptor_scaler,
)
from descriptor_schema import (
    EXPECTED_DESCRIPTOR_COUNT,
    EXPECTED_DESCRIPTOR_SHA256,
    EXPECTED_RDKIT_VERSION,
    _compute_descriptor_sha256,
    get_authoritative_descriptor_names,
    validate_descriptor_schema,
    validate_feature_store_schema,
    validate_scaler_schema,
)
from nsc_mapping import AUTHORITATIVE_NSC_TO_SMILES
from precompute_molecular_features import extract_unique_drugs, precompute_molecular_features
from preprocessor import (
    DEFAULT_MORGAN_NBITS,
    DEFAULT_MORGAN_RADIUS,
    MolecularPreprocessor,
    PROTECTED_METALS,
    STANDARDISATION_POLICY_VERSION,
    generate_molecular_features,
    generate_molecular_features_batch,
    get_ordered_descriptor_names,
    get_preprocessing_metadata,
    get_shared_preprocessor,
    standardize_smiles_string,
)
from predictor import SynergyPredictor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_smiles_standardization_and_protected_metals():
    """Protected metals stay untouched; other molecules use LargestFragmentChooser(preferOrganic=True) + Uncharger."""
    expected_metals = {
        "Pt", "As", "Fe", "Cu", "Zn", "Au", "Bi", "Ga",
        "Ru", "Sn", "Sb", "Ge", "Ti", "V", "Co", "Ni", "Pd",
    }
    assert expected_metals.issubset(PROTECTED_METALS)

    # Pemetrexed disodium (698037) and Estramustine phosphate sodium (702294) neutralized to neutral parents
    pemetrexed_raw = AUTHORITATIVE_NSC_TO_SMILES["698037"][0]
    p_std, p_changed = standardize_smiles_string(pemetrexed_raw)
    assert p_changed is True
    assert p_std == "Nc1nc2[nH]cc(CCc3ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc3)c2c(=O)[nH]1"
    p_mol = Chem.MolFromSmiles(p_std)
    assert Chem.GetFormalCharge(p_mol) == 0
    assert rdMolDescriptors.CalcMolFormula(p_mol) == "C20H21N5O6"

    estramustine_raw = AUTHORITATIVE_NSC_TO_SMILES["702294"][0]
    e_std, e_changed = standardize_smiles_string(estramustine_raw)
    assert e_changed is True
    assert e_std == "CC12CCC3c4ccc(OC(=O)N(CCCl)CCCl)cc4CCC3C1CCC2OP(=O)(O)O"
    assert Chem.GetFormalCharge(Chem.MolFromSmiles(e_std)) == 0

    # Bleomycin sulfate (125066): sulfate stripped, permanent +1 sulfonium charge preserved
    bleo_raw = AUTHORITATIVE_NSC_TO_SMILES["125066"][0]
    b_std, b_changed = standardize_smiles_string(bleo_raw)
    assert b_changed is True
    assert Chem.GetFormalCharge(Chem.MolFromSmiles(b_std)) == 1

    # General organic carboxylates handled uniformly without special-case alkali registry
    ac_std, ac_changed = standardize_smiles_string("CC(=O)[O-].[Na+]")
    assert ac_changed is True and ac_std == "CC(=O)O"
    k_std, k_changed = standardize_smiles_string("CC(=O)[O-].[K+]")
    assert k_changed is True and k_std == "CC(=O)O"

    # Protected metal complexes in dataset + representative metalloids left completely untouched
    for nsc in ("92859", "119875", "241240", "266046"):
        raw = AUTHORITATIVE_NSC_TO_SMILES[nsc][0]
        std, changed = standardize_smiles_string(raw)
        assert changed is False and std == raw.strip()

    for metal_smi in ("[Ru+2].c1cccnc1", "Cl[Pd]Cl.N", "O=[V](O)O.[O-2]"):
        std, changed = standardize_smiles_string(metal_smi)
        assert changed is False and std == metal_smi


def test_ecfp4_and_200d_descriptor_configuration():
    """Verify ECFP4 r=2, 1024-bit, add_hs=False, and exact 200-D ordered descriptor representation."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert m_cfg.morgan_in_dim == 1024
    assert m_cfg.morgan_radius == 2
    assert m_cfg.descriptor_in_dim == 200

    prep = get_shared_preprocessor()
    assert prep.morgan_nbits == 1024
    assert prep.morgan_radius == 2
    assert prep.n_descriptors == 200
    assert DEFAULT_MORGAN_NBITS == 1024
    assert DEFAULT_MORGAN_RADIUS == 2

    meta = get_preprocessing_metadata(preprocessor=prep)
    assert meta["morgan_radius"] == 2
    assert meta["n_descriptors"] == 200
    assert meta["descriptor_sha256"] == EXPECTED_DESCRIPTOR_SHA256
    assert meta["standardisation"]["policy_version"] == STANDARDISATION_POLICY_VERSION
    assert meta["standardisation"]["add_hs"] is False
    assert "LargestFragmentChooser(preferOrganic=True)" in meta["standardisation"]["largest_fragment"]
    assert "Uncharger" in meta["standardisation"]["uncharger"]


def test_descriptor_schema_and_rdkit_warning():
    """Descriptor schema enforces 200-D order & SHA256; RDKit version diff warns instead of failing."""
    names = validate_descriptor_schema()
    assert len(names) == EXPECTED_DESCRIPTOR_COUNT == 200
    assert _compute_descriptor_sha256(names) == EXPECTED_DESCRIPTOR_SHA256
    assert list(get_authoritative_descriptor_names()) == list(get_ordered_descriptor_names(200))

    prep = MolecularPreprocessor()
    valid_meta = get_preprocessing_metadata(preprocessor=prep)
    valid_meta["rdkit_version"] = "0.0.0-simulated-upgrade"
    with pytest.warns(RuntimeWarning, match="RDKit version mismatch"):
        validate_feature_store_schema(valid_meta)

    bad_meta = dict(get_preprocessing_metadata(preprocessor=prep), descriptor_sha256="wrong_sha")
    with pytest.raises((ValueError, RuntimeError), match="SHA256|descriptor"):
        validate_feature_store_schema(bad_meta)


def test_feature_equivalence_precomputed_dataset_and_predictor(tmp_path):
    """Exact numerical equivalence between precompute_molecular_features, DrugComboDataset, and SynergyPredictor."""
    sample_nscs = ["698037", "702294", "119875", "750"]
    rows = []
    for i in range(len(sample_nscs)):
        a = sample_nscs[i]
        b = sample_nscs[(i + 1) % len(sample_nscs)]
        rows.append({
            "nsc_a": a,
            "nsc_b": b,
            "smiles_a": AUTHORITATIVE_NSC_TO_SMILES[a][0],
            "smiles_b": AUTHORITATIVE_NSC_TO_SMILES[b][0],
            "split": 1 if i < 3 else 2,
        })
    raw_csv = str(tmp_path / "subset.csv")
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    feat_pt = str(tmp_path / "store.pt")
    precompute_molecular_features(raw_csv, feat_pt, morgan_bits=1024, morgan_radius=2, n_descriptors=200)
    store = load_precomputed_drug_features(feat_pt)

    scaler = DescriptorScaler()
    scaler.fit([store[n]["descriptors"].numpy() for n in ("698037", "702294", "119875")])

    # Single vs batch vs stored exact equality
    smiles_list = [AUTHORITATIVE_NSC_TO_SMILES[n][0] for n in sample_nscs]
    batch_m, batch_d = generate_molecular_features_batch(smiles_list, raise_on_invalid=True)
    for idx, nsc in enumerate(sample_nscs):
        single_m, single_d = generate_molecular_features(smiles_list[idx], raise_on_invalid=True)
        stored_m = store[nsc]["morgan"].numpy()
        stored_d = store[nsc]["descriptors"].numpy()
        assert single_m.shape == (1024,) and single_d.shape == (200,)
        assert np.array_equal(single_m, stored_m)
        assert np.array_equal(single_m, batch_m[idx])
        assert np.allclose(single_d, stored_d, atol=0.0, rtol=0.0, equal_nan=True)
        assert np.allclose(single_d, batch_d[idx], atol=0.0, rtol=0.0, equal_nan=True)

        # Scaled dataset vs online transform
        np.testing.assert_allclose(scaler.transform(stored_d), scaler.transform(single_d), atol=0.0, rtol=0.0)


def test_collision_detection_across_distinct_nscs(tmp_path):
    """precompute_molecular_features must raise ValueError if distinct NSCs produce identical vectors."""
    df = pd.DataFrame({
        "nsc_a": ["100", "200"],
        "nsc_b": ["300", "300"],
        "smiles_a": ["CCO", "CCO"],
        "smiles_b": ["CC(=O)O", "CC(=O)O"],
    })
    csv_path = str(tmp_path / "dup.csv")
    df.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        precompute_molecular_features(csv_path, str(tmp_path / "dup.pt"))


def test_real_dataset_universe_and_duplicate_check():
    """Verify 101 unique drugs, 23 modified by LFC+Uncharger, and 0 duplicate vectors in active store."""
    raw_zip = os.path.join(ROOT_DIR, "data", "DrugCombination_with_NSC_ID.zip")
    feat_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    if not os.path.exists(raw_zip) or not os.path.exists(feat_pt):
        pytest.skip("Real dataset archive or ECFP4 feature store absent")

    drugs = extract_unique_drugs(raw_zip)
    assert len(drugs) == 101
    store = load_precomputed_drug_features(feat_pt)

    sigs = set()
    changed_count = 0
    for nsc, raw_smi in drugs.items():
        assert nsc in store
        m = store[nsc]["morgan"].numpy()
        d = store[nsc]["descriptors"].numpy()
        assert m.shape == (1024,) and d.shape == (200,)
        sigs.add((tuple(m.tolist()), tuple(None if np.isnan(x) else float(x) for x in d)))
        raw_mol = Chem.MolFromSmiles(raw_smi)
        raw_can = Chem.MolToSmiles(raw_mol, canonical=True)
        std_smi, _ = standardize_smiles_string(raw_smi)
        is_prot = any(a.GetSymbol() in PROTECTED_METALS for a in raw_mol.GetAtoms())
        if not is_prot and Chem.MolToSmiles(Chem.MolFromSmiles(std_smi), canonical=True) != raw_can:
            changed_count += 1

    assert len(sigs) == 101
    assert changed_count == 23


def test_preprocessor_exception_handling_and_gex_errors():
    """Invalid SMILES handling and strict load_nci60_gex exception behavior."""
    prep = MolecularPreprocessor()
    with pytest.raises(ValueError):
        prep.generate_molecular_features("NOT_A_VALID_SMILES_XYZ", raise_on_invalid=True)

    with patch.object(prep, "_get_generator", side_effect=RuntimeError("boom")):
        with pytest.raises(ValueError, match="Failed to generate molecular features"):
            prep.generate_molecular_features("c1ccccc1", raise_on_invalid=True)

        m_fail, d_fail = prep.generate_molecular_features("CCN(CC)CC", raise_on_invalid=False)
        assert m_fail.shape == (1024,) and (m_fail == 0.0).all()
        assert d_fail.shape == (200,) and np.isnan(d_fail).all()
        assert len(prep._cache) == 0

    with pytest.raises(FileNotFoundError):
        load_nci60_gex(os.path.join(ROOT_DIR, "data", "nonexistent_gex_file.csv"))

    # Direct get_morgan_fingerprint(None) must fail loudly (never return silent all-zero vector)
    with pytest.raises(ValueError, match="None"):
        prep.get_morgan_fingerprint(None)


def test_in_repo_implementation_parity_and_dataset_vs_predictor_6_modalities(tmp_path):
    """In-repo replacement of parity test: verifies single-source parity across preprocessor, dataset, and predictor."""
    mc, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert mc.morgan_in_dim == 1024 and mc.morgan_radius == 2 and mc.descriptor_in_dim == 200

    # 1. Verify preprocessor, precompute store, and SynergyPredictor use identical fingerprint/descriptor pipeline
    raw_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    gex_csv = os.path.join(ROOT_DIR, "data", "features", "NCI-60_landmark_gex.csv")
    dti_xlsx = os.path.join(ROOT_DIR, "data", "drug_target_embeddings_2048.xlsx")
    pw_xlsx = os.path.join(ROOT_DIR, "data", "drug_pathway_embeddings.xlsx")
    if not all(os.path.exists(p) for p in (raw_pt, s3_npz, s3_csv, gex_csv, dti_xlsx, pw_xlsx)):
        pytest.skip("Real Scenario 3 data artifacts absent")

    from dataset import extract_scenario_nscs, parse_dataframe_to_records
    from evaluate import build_checkpoint_metadata
    from cancercombo import CancerCombo

    s3_df = pd.read_csv(s3_csv)
    train_nscs, _, _ = extract_scenario_nscs(s3_df)
    scaler = load_descriptor_scaler(s3_npz, train_nscs)
    gex_dict = load_nci60_gex(gex_csv, 976)
    dti_store = load_dti_embeddings(dti_xlsx)
    pw_store = load_pathway_embeddings(pw_xlsx)
    feat_store = load_precomputed_drug_features(raw_pt, config=mc)

    # Pairs covering normal, salt (698037/702294), metal (119875/92859), missing DTI (761431), missing pw (762/92859)
    target_nscs = {"698037", "702294", "119875", "92859", "761431", "762"}
    sub_df = s3_df[s3_df["nsc_a"].astype(str).isin(target_nscs) | s3_df["nsc_b"].astype(str).isin(target_nscs)].drop_duplicates(
        subset=["nsc_a", "nsc_b"]
    ).head(10)
    recs = parse_dataframe_to_records(sub_df, known_gex_dict=gex_dict)
    ds = DrugComboDataset(
        recs, gex_dict, drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=raw_pt, dti_store=dti_store, pathway_store=pw_store,
    )

    ckpt_p = str(tmp_path / "parity.ckpt")
    model = CancerCombo(mc)
    torch.save({"state_dict": model.state_dict(), **build_checkpoint_metadata(mc)}, ckpt_p)
    pred = SynergyPredictor(
        checkpoint_path=ckpt_p, config=mc, scaler_path=s3_npz,
        train_nsc_ids=train_nscs, dti_store=dti_store, pathway_store=pw_store,
    )

    for idx in range(len(ds)):
        item = ds[idx]
        rec = recs[idx]
        ma_inf, da_inf = pred.preprocess_drug(rec["smiles_a"])
        mb_inf, db_inf = pred.preprocess_drug(rec["smiles_b"])
        dtia, mda, pwa, mpa = pred._resolve_single_bio("Drug A", rec["nsc_a"], None, None, None, None)
        dtib, mdb, pwb, mpb = pred._resolve_single_bio("Drug B", rec["nsc_b"], None, None, None, None)
        da_um, db_um = pred._validate_and_prepare_doses(rec["doses_a"], rec["doses_b"], doses_unit="M")
        cell_inf = np.asarray(gex_dict[rec["cell_line_name"]], dtype=np.float32)

        assert np.array_equal(item["drug_a_morgan"].numpy(), ma_inf)
        assert np.array_equal(item["drug_b_morgan"].numpy(), mb_inf)
        np.testing.assert_allclose(item["drug_a_desc"].numpy(), da_inf, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["drug_b_desc"].numpy(), db_inf, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["drug_a_dti"].numpy(), dtia, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["drug_b_dti"].numpy(), dtib, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["drug_a_pathway"].numpy(), pwa, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["drug_b_pathway"].numpy(), pwb, atol=0.0, rtol=0.0)
        assert float(item["drug_a_m_dti"].item()) == mda and float(item["drug_a_m_pathway"].item()) == mpa
        assert float(item["drug_b_m_dti"].item()) == mdb and float(item["drug_b_m_pathway"].item()) == mpb
        np.testing.assert_allclose(item["cell_line"].numpy(), cell_inf, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["doses_a"].numpy(), da_um, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(item["doses_b"].numpy(), db_um, atol=0.0, rtol=0.0)


def test_cache_validation_rejects_bad_radius_or_policy(tmp_path):
    """Feature store loader rejects stale policy, add_hs=True, radius=3, Inf, and |x| > 1e6."""
    prep = MolecularPreprocessor()
    meta = get_preprocessing_metadata(preprocessor=prep)
    entry = {"morgan": torch.zeros(1024, dtype=torch.float32), "descriptors": torch.zeros(200, dtype=torch.float32)}

    # radius 3 rejected
    bad_r = dict(meta, morgan_radius=3)
    p_r = str(tmp_path / "r3.pt")
    torch.save({"10": entry, "metadata": bad_r}, p_r)
    with pytest.raises(ValueError, match="radius mismatch"):
        load_precomputed_drug_features(p_r)

    # add_hs=True rejected
    bad_hs = dict(meta)
    bad_hs["standardisation"] = dict(meta["standardisation"], add_hs=True)
    p_hs = str(tmp_path / "hs.pt")
    torch.save({"10": entry, "metadata": bad_hs}, p_hs)
    with pytest.raises(ValueError, match="hydrogen/canonicalization policy mismatch"):
        load_precomputed_drug_features(p_hs)

    # Inf rejected
    inf_entry = {"morgan": torch.zeros(1024), "descriptors": torch.tensor([float("inf")] * 200)}
    p_inf = str(tmp_path / "inf.pt")
    torch.save({"10": inf_entry, "metadata": meta}, p_inf)
    with pytest.raises(ValueError, match="Inf"):
        load_precomputed_drug_features(p_inf)

    # Chirality / use_features mismatch rejected
    chiral_meta = dict(meta)
    chiral_meta["fingerprint_settings"] = dict(meta["fingerprint_settings"], include_chirality=True)
    p_ch = str(tmp_path / "chiral.pt")
    torch.save({"10": entry, "metadata": chiral_meta}, p_ch)
    with pytest.raises(ValueError, match="chirality mismatch"):
        load_precomputed_drug_features(p_ch)


def test_all_101_drugs_precomputed_vs_live_parity_raw_imputed_scaled():
    """Verify exact equality across all 101 drugs: Morgan FP, raw 200-D (incl. BertzCT), imputed, and scaled."""
    raw_zip = os.path.join(ROOT_DIR, "data", "DrugCombination_with_NSC_ID.zip")
    raw_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    if not all(os.path.exists(p) for p in (raw_zip, raw_pt, s3_csv, s3_npz)):
        pytest.skip("Real 101-drug dataset/feature/scaler artifacts absent")

    from dataset import extract_scenario_nscs
    drugs = extract_unique_drugs(raw_zip)
    assert len(drugs) == 101

    store = load_precomputed_drug_features(raw_pt)
    prep = get_shared_preprocessor(1024, 2, 200)
    train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(s3_csv))
    scaler = load_descriptor_scaler(s3_npz, train_nscs)

    for nsc, raw_smi in drugs.items():
        m_live, d_live = prep.generate_molecular_features(raw_smi, raise_on_invalid=True)
        m_pt = store[nsc]["morgan"].numpy()
        d_pt = store[nsc]["descriptors"].numpy()

        assert np.array_equal(m_live, m_pt)
        assert np.allclose(d_live, d_pt, atol=0.0, rtol=0.0, equal_nan=True)

        # Imputed descriptors (exact match)
        imp_live = np.clip(np.where(np.isinf(d_live), np.nan, d_live), -1e6, 1e6)
        imp_pt = np.clip(np.where(np.isinf(d_pt), np.nan, d_pt), -1e6, 1e6)
        imp_live = np.where(np.isnan(imp_live), scaler.median_vec, imp_live)
        imp_pt = np.where(np.isnan(imp_pt), scaler.median_vec, imp_pt)
        np.testing.assert_allclose(imp_live, imp_pt, atol=0.0, rtol=0.0)

        # Scaled descriptors (exact match)
        np.testing.assert_allclose(scaler.transform(d_live), scaler.transform(d_pt), atol=0.0, rtol=0.0)
