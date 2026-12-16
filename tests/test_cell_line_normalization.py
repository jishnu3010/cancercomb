"""Tests verifying DeepSynBa cell-line normalization, MDA-MB-468 -> MDA_N lookup, and training/inference parity."""

import os

import numpy as np
import pandas as pd
import pytest
import torch

from cancercombo import CancerCombo
from gene_schema import get_authoritative_gene_names
from config import load_config
from dataset import (
    DescriptorScaler,
    DrugComboDataset,
    build_known_cells_map,
    convert_cell_name,
    load_nci60_gex,
    lookup_cell_line_gex,
    match_cell_line,
    parse_dataframe_to_records,
    resolve_cell_line,
    save_descriptor_scaler,
)
from evaluate import build_checkpoint_metadata
from nsc_mapping import AUTHORITATIVE_NSC_TO_DRUG_NAME, AUTHORITATIVE_NSC_TO_SMILES
from precompute_molecular_features import precompute_molecular_features
from predictor import SynergyPredictor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEX_CSV = os.path.join(ROOT_DIR, "data", "features", "NCI-60_landmark_gex.csv")
RAW_ZIP = os.path.join(ROOT_DIR, "data", "DrugCombination_with_NSC_ID.zip")


def _deepsynba_convert_cell_name(cell: str) -> str:
    """Exact reference copy of DeepSynBa's NciAlmanacDataset.convert_cell_name."""
    cell = cell.replace("-", "_").replace("/ATCC", "")
    cell = cell.replace(" ", "").replace("(TB)", "").replace("MDA_MB_468", "MDA_N").replace("NCI/", "NCI_")
    cell = cell.replace("RXF393", "RXF_393").replace("T_47D", "T47D")
    return cell


def test_deepsynba_normalization_rules():
    """Verify every DeepSynBa convert_cell_name rule in exact order."""
    cases = {
        "786-0": "786_0",             # '-' -> '_'
        "A549/ATCC": "A549",          # '/ATCC' -> ''
        "COLO 205": "COLO205",        # ' ' -> ''
        "HL-60(TB)": "HL_60",         # '-' -> '_', '(TB)' -> ''
        "MDA-MB-468": "MDA_N",        # '-' -> '_', 'MDA_MB_468' -> 'MDA_N'
        "NCI/ADR-RES": "NCI_ADR_RES", # '-' -> '_', 'NCI/' -> 'NCI_'
        "RXF 393": "RXF_393",         # ' ' -> '', 'RXF393' -> 'RXF_393'
        "RXF393": "RXF_393",          # 'RXF393' -> 'RXF_393'
        "T-47D": "T47D",              # '-' -> '_', 'T_47D' -> 'T47D'
        "T_47D": "T47D",              # 'T_47D' -> 'T47D'
        "MDA-MB-231/ATCC": "MDA_MB_231",
        "HS 578T": "HS578T",
        "LOX IMVI": "LOXIMVI",
        "MCF7": "MCF7",
    }
    for raw, expected in cases.items():
        assert convert_cell_name(raw) == expected
        assert convert_cell_name(raw) == _deepsynba_convert_cell_name(raw)


def test_mda_mb_468_variants_resolve_to_mda_n():
    """MDA-MB-468 and all normalized variants resolve to MDA_N and retrieve the exact 976-D MDA_N profile."""
    if not os.path.exists(GEX_CSV):
        pytest.skip("NCI-60_landmark_gex.csv absent")

    gex_df = pd.read_csv(GEX_CSV)
    expected_mda_n = gex_df["MDA_N"].values.astype(np.float32)
    assert expected_mda_n.shape == (976,)

    gex_dict = load_nci60_gex(GEX_CSV, target_dim=976)
    known_map = build_known_cells_map(gex_dict)

    variants = [
        "MDA-MB-468",
        "MDA_MB_468",
        "MDAMB468",
        "mda-mb-468",
        "mda_mb_468",
        "mdamb468",
        "MDA MB 468",
        "MDA-MB-468/ATCC",
        "MDA-MB-468(TB)",
        "MDA_N",
        "MDAN",
        "DrugA_DrugB_MDA-MB-468",
        "2-Fluoro Ara-A_Allopurinol_MDA-MB-468",
        "DrugA/salt_DrugB_MDA-MB-468/ATCC",
    ]
    for variant in variants:
        assert resolve_cell_line(variant, known_map) == "MDA_N"
        assert match_cell_line(variant, known_map) == "MDA_N"

    # Also verify resolve_cell_line works even when caller only supplies {"MDAN": "MDA_N"}
    minimal_map = {"MDAN": "MDA_N", "MCF7": "MCF7"}
    for variant in ("MDA-MB-468", "MDA_MB_468", "MDAMB468", "DrugA_DrugB_MDA-MB-468"):
        assert resolve_cell_line(variant, minimal_map) == "MDA_N"

    # Verify exact 976-D expression vector without modification
    for bare in ("MDA-MB-468", "MDA_MB_468", "MDAMB468", "mda-mb-468", "MDA MB 468", "MDA_N"):
        vec = lookup_cell_line_gex(bare, gex_dict, target_dim=976)
        assert vec.shape == (976,) and vec.dtype == np.float32
        np.testing.assert_array_equal(vec, expected_mda_n)

    # Verify lookup works against a strict dict containing only CSV column "MDA_N"
    strict_dict = {"MDA_N": expected_mda_n}
    for bare in ("MDA-MB-468", "MDA_MB_468", "MDAMB468", "mda-mb-468"):
        vec = lookup_cell_line_gex(bare, strict_dict, target_dim=976)
        np.testing.assert_array_equal(vec, expected_mda_n)

    # Unknown cell line must fail loudly without zero-padding
    with pytest.raises(KeyError, match="Do not zero-pad"):
        lookup_cell_line_gex("UNKNOWN_CELL_XYZ", gex_dict, target_dim=976)


def test_unrelated_cell_lines_preserved_and_vectors_match_deepsynba():
    """All 59 non-MDA-MB-468 cell lines retain DoseWeave canonical names and identical DeepSynBa 976-D vectors."""
    if not os.path.exists(GEX_CSV):
        pytest.skip("NCI-60_landmark_gex.csv absent")

    gex_df = pd.read_csv(GEX_CSV)
    cols = gex_df.columns[1:]
    gex_imp = gex_df.copy()
    gex_imp[cols] = gex_imp[cols].fillna(0.0)
    ds_cell2gex = {c: gex_imp[c].values.astype(np.float32) for c in cols}

    gex_dict = load_nci60_gex(GEX_CSV, target_dim=976)
    known_map = build_known_cells_map(gex_dict)

    # Expected DoseWeave canonical names for the 59 previously matched NCI-60 cell lines
    expected_existing = {
        "786-0": "7860",
        "A498": "A498",
        "A549/ATCC": "A549",
        "ACHN": "ACHN",
        "BT-549": "BT549",
        "CAKI-1": "CAKI1",
        "CCRF-CEM": "CCRFCEM",
        "COLO 205": "COLO205",
        "DU-145": "DU145",
        "EKVX": "EKVX",
        "HCC-2998": "HCC2998",
        "HCT-116": "HCT116",
        "HCT-15": "HCT15",
        "HL-60(TB)": "HL60",
        "HOP-62": "HOP62",
        "HOP-92": "HOP92",
        "HS 578T": "HS578T",
        "HT29": "HT29",
        "IGROV1": "IGROV1",
        "K-562": "K562",
        "KM12": "KM12",
        "LOX IMVI": "LOXIMVI",
        "M14": "M14",
        "MALME-3M": "MALME3M",
        "MCF7": "MCF7",
        "MDA-MB-231/ATCC": "MDAMB231",
        "MDA-MB-435": "MDAMB435",
        "MOLT-4": "MOLT4",
        "NCI-H226": "NCIH226",
        "NCI-H23": "NCIH23",
        "NCI-H322M": "NCIH322M",
        "NCI-H460": "NCIH460",
        "NCI-H522": "NCIH522",
        "NCI/ADR-RES": "NCIADRRES",
        "OVCAR-3": "OVCAR3",
        "OVCAR-4": "OVCAR4",
        "OVCAR-5": "OVCAR5",
        "OVCAR-8": "OVCAR8",
        "PC-3": "PC3",
        "RPMI-8226": "RPMI8226",
        "RXF 393": "RXF393",
        "SF-268": "SF268",
        "SF-295": "SF295",
        "SF-539": "SF539",
        "SK-MEL-2": "SKMEL2",
        "SK-MEL-28": "SKMEL28",
        "SK-MEL-5": "SKMEL5",
        "SK-OV-3": "SKOV3",
        "SN12C": "SN12C",
        "SNB-19": "SNB19",
        "SNB-75": "SNB75",
        "SR": "SR",
        "SW-620": "SW620",
        "T-47D": "T47D",
        "TK-10": "TK10",
        "U251": "U251",
        "UACC-257": "UACC257",
        "UACC-62": "UACC62",
        "UO-31": "UO31",
    }
    assert len(expected_existing) == 59

    for raw_cell, expected_dw_key in expected_existing.items():
        resolved = resolve_cell_line(f"DrugA_DrugB_{raw_cell}", known_map)
        assert resolved == expected_dw_key
        dw_vec = lookup_cell_line_gex(resolved, gex_dict, target_dim=976)
        ds_vec = ds_cell2gex[_deepsynba_convert_cell_name(raw_cell)]
        np.testing.assert_array_equal(dw_vec, ds_vec)


def test_training_and_inference_cell_lookup_parity_with_mda_mb_468(tmp_path):
    """Previously excluded MDA-MB-468 4x4 records are parsed, loaded by DrugComboDataset, and matched by SynergyPredictor."""
    if not os.path.exists(GEX_CSV):
        pytest.skip("NCI-60_landmark_gex.csv absent")

    gex_dict = load_nci60_gex(GEX_CSV, target_dim=976)

    nsc_a, nsc_b = "698037", "702294"
    smi_a = AUTHORITATIVE_NSC_TO_SMILES[nsc_a][0]
    smi_b = AUTHORITATIVE_NSC_TO_SMILES[nsc_b][0]
    name_a = AUTHORITATIVE_NSC_TO_DRUG_NAME[nsc_a]
    name_b = AUTHORITATIVE_NSC_TO_DRUG_NAME[nsc_b]

    # Build a raw 16-row MDA-MB-468 response grid + a pre-grouped MDA-MB-468 record
    raw_rows = []
    for da in (0.0, 1e-7, 1e-6, 1e-5):
        for db in (0.0, 1e-7, 1e-6, 1e-5):
            raw_rows.append({
                "Sample": f"{name_b}_{name_a}_MDA-MB-468",
                "Drug1_SMILES": smi_b,
                "Drug2_SMILES": smi_a,
                "Drug1_NSC_ID": nsc_b,
                "Drug2_NSC_ID": nsc_a,
                "Drug1_Dose": da,
                "Drug2_Dose": db,
                "Response": 100.0 if (da == 0.0 and db == 0.0) else 72.5,
            })
    raw_df = pd.DataFrame(raw_rows)
    recs = parse_dataframe_to_records(raw_df, known_gex_dict=gex_dict)
    assert len(recs) == 1
    assert recs[0]["cell_line_name"] == "MDA_N"

    # Also verify pre-grouped record parsing with MDA-MB-468 variants
    pregrouped_df = pd.DataFrame([{
        "nsc_a": nsc_b,
        "nsc_b": nsc_a,
        "smiles_a": smi_b,
        "smiles_b": smi_a,
        "cell_line_name": "MDA-MB-468",
        "doses_a": "[0.0, 1e-07, 1e-06, 1e-05]",
        "doses_b": "[0.0, 1e-07, 1e-06, 1e-05]",
        "viability_matrix": str(recs[0]["viability_matrix"]),
    }])
    pg_recs = parse_dataframe_to_records(pregrouped_df, known_gex_dict=gex_dict)
    assert len(pg_recs) == 1 and pg_recs[0]["cell_line_name"] == "MDA_N"

    # Build minimal feature store, scaler, and checkpoint to verify DrugComboDataset <-> SynergyPredictor parity
    split_csv = str(tmp_path / "split.csv")
    pd.DataFrame([{"nsc_a": nsc_b, "nsc_b": nsc_a, "smiles_a": smi_b, "smiles_b": smi_a, "split": 1}]).to_csv(
        split_csv, index=False
    )
    feat_pt = str(tmp_path / "feat.pt")
    feat_store = precompute_molecular_features(split_csv, feat_pt, morgan_bits=1024, morgan_radius=2, n_descriptors=200)

    dti_store = {nsc_a: np.ones(2048, dtype=np.float32), nsc_b: np.full(2048, 0.5, dtype=np.float32)}
    pw_store = {nsc_a: np.linspace(0.0, 1.0, 16, dtype=np.float32), nsc_b: np.linspace(1.0, 2.0, 16, dtype=np.float32)}

    scaler = DescriptorScaler()
    scaler.fit([feat_store[nsc_a]["descriptors"].numpy(), feat_store[nsc_b]["descriptors"].numpy()])
    scaler.fit_pathway_from_store(pw_store, [nsc_a, nsc_b])
    scaler_npz = str(tmp_path / "scaler.npz")
    save_descriptor_scaler(scaler, scaler_npz, [nsc_a, nsc_b])

    ds = DrugComboDataset(
        recs, gex_dict, drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=feat_pt, dti_store=dti_store, pathway_store=pw_store,
    )
    item = ds[0]
    assert item["cell_line"].shape == (976,)

    # Direct DrugComboDataset lookup with unnormalized cell_line_name='MDA-MB-468'
    raw_rec = dict(recs[0], cell_line_name="MDA-MB-468")
    ds_raw = DrugComboDataset(
        [raw_rec], {"MDA_N": gex_dict["MDA_N"]}, drug_feature_store=feat_store, descriptor_scaler=scaler,
        feature_store_path=feat_pt, dti_store=dti_store, pathway_store=pw_store,
    )
    np.testing.assert_array_equal(ds_raw[0]["cell_line"].numpy(), item["cell_line"].numpy())

    # Inference predictor cell lookup parity
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    ckpt_p = str(tmp_path / "test.ckpt")
    torch.save({"state_dict": model.state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)

    predictor = SynergyPredictor(
        checkpoint_path=ckpt_p,
        config=m_cfg,
        scaler_path=scaler_npz,
        train_nsc_ids=[nsc_a, nsc_b],
        dti_store=dti_store,
        pathway_store=pw_store,
        cell_gex_path=GEX_CSV,
    )
    assert predictor.normalize_cell_line_name("MDA-MB-468") == "MDA_N"
    inf_vec = predictor.resolve_cell_line_expression("MDA-MB-468")
    np.testing.assert_array_equal(inf_vec, item["cell_line"].numpy())
    np.testing.assert_array_equal(inf_vec, predictor.resolve_cell_line_expression("MDA_N"))

    d_m = np.array(recs[0]["doses_a"], dtype=np.float32)
    out_468 = predictor.predict(smi_b, smi_a, inf_vec, d_m, d_m, cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="M", nsc_a=nsc_b, nsc_b=nsc_a)
    assert out_468["predicted_viability_matrix"].shape == (4, 4)


def test_updated_splits_recover_mda_mb_468_as_mda_n():
    """Verify active scenario splits include all 251,682 surfaces across 60 cells with 4,238 MDA_N records."""
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    raw_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    if not all(os.path.exists(p) for p in (GEX_CSV, s3_csv, raw_pt, s3_npz)):
        pytest.skip("Real dataset split/feature artifacts absent")

    from dataset import extract_scenario_nscs, load_descriptor_scaler, load_precomputed_drug_features

    s3_df = pd.read_csv(s3_csv)
    assert len(s3_df) == 251682
    assert s3_df["cell_line_name"].nunique() == 60
    mda_n_rows = s3_df[s3_df["cell_line_name"] == "MDA_N"]
    assert len(mda_n_rows) == 4238

    gex_dict = load_nci60_gex(GEX_CSV, target_dim=976)
    expected_mda_n = pd.read_csv(GEX_CSV)["MDA_N"].values.astype(np.float32)

    train_nscs, _, _ = extract_scenario_nscs(s3_df)
    scaler = load_descriptor_scaler(s3_npz, train_nscs)
    feat_store = load_precomputed_drug_features(raw_pt)

    sample_recs = parse_dataframe_to_records(mda_n_rows.head(5), known_gex_dict=gex_dict)
    assert len(sample_recs) == 5
    ds = DrugComboDataset(
        sample_recs, gex_dict, drug_feature_store=feat_store, descriptor_scaler=scaler, feature_store_path=raw_pt
    )
    for i in range(len(ds)):
        vec = ds[i]["cell_line"].numpy()
        assert vec.shape == (976,)
        np.testing.assert_array_equal(vec, expected_mda_n)


def test_ordered_976_gene_manifest_validation_and_rejection(tmp_path):
    """Incompatible 976-gene ordering or wrong gene identifiers are rejected at GEX load and inference."""
    if not os.path.exists(GEX_CSV):
        pytest.skip("NCI-60_landmark_gex.csv absent")

    from gene_schema import (
        EXPECTED_GENE_COUNT,
        EXPECTED_GENE_ORDER_SHA256,
        compute_gene_order_sha256,
        get_authoritative_gene_names,
        validate_gene_expression_order,
    )

    auth_genes = get_authoritative_gene_names()
    assert len(auth_genes) == EXPECTED_GENE_COUNT == 976
    assert compute_gene_order_sha256(auth_genes) == EXPECTED_GENE_ORDER_SHA256

    # 1. Permuted gene order in CSV must fail loudly in load_nci60_gex()
    gex_df = pd.read_csv(GEX_CSV)
    permuted_df = gex_df.copy()
    g_col = permuted_df.columns[0]
    swapped_genes = permuted_df[g_col].tolist()
    swapped_genes[0], swapped_genes[1] = swapped_genes[1], swapped_genes[0]
    permuted_df[g_col] = swapped_genes
    bad_csv = tmp_path / "permuted_gex.csv"
    permuted_df.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Incompatible gene-expression ordering"):
        load_nci60_gex(str(bad_csv), target_dim=976)

    # 2. Duplicate gene identifiers must fail loudly
    dup_genes = list(auth_genes)
    dup_genes[10] = dup_genes[0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_gene_expression_order(dup_genes)

    # 3. SynergyPredictor rejects permuted preprocessing_config gene_names & permuted inference gene_names
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    ckpt_p = str(tmp_path / "gene_check.ckpt")
    torch.save({"state_dict": model.state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)

    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    if os.path.exists(s3_npz) and os.path.exists(s3_csv):
        from dataset import extract_scenario_nscs
        train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(s3_csv))
        pred = SynergyPredictor(
            checkpoint_path=ckpt_p,
            config=m_cfg,
            scaler_path=s3_npz,
            train_nsc_ids=train_nscs,
            dti_path=os.path.join(ROOT_DIR, "data", "drug_target_embeddings_2048.xlsx"),
            pathway_path=os.path.join(ROOT_DIR, "data", "drug_pathway_embeddings.xlsx"),
            cell_gex_path=GEX_CSV,
        )
        vec = pred.resolve_cell_line_expression("MDA-MB-468", cell_line_gene_names=auth_genes)
        assert vec.shape == (976,)

        with pytest.raises(ValueError, match="Incompatible gene-expression ordering"):
            pred.resolve_cell_line_expression("MDA-MB-468", cell_line_gene_names=swapped_genes)

        smi_a = AUTHORITATIVE_NSC_TO_SMILES["698037"][0]
        smi_b = AUTHORITATIVE_NSC_TO_SMILES["702294"][0]
        d_um = np.array([0.0, 0.1, 1.0, 10.0], dtype=np.float32)
        with pytest.raises(ValueError, match="Incompatible gene-expression ordering"):
            pred.predict(
                smi_a, smi_b, vec, d_um, d_um, doses_unit="uM",
                nsc_a="698037", nsc_b="702294", cell_line_gene_names=swapped_genes,
            )


def test_sf539_zero_imputation_and_scenario_invariance(tmp_path):
    """Verify 82 missing SF_539 values are 0.0-imputed, 894 genuine values & 59 cells unchanged, and train/inference/scenarios match."""
    if not os.path.exists(GEX_CSV):
        pytest.skip("NCI-60_landmark_gex.csv absent")

    from gene_schema import EXPECTED_GENE_ORDER_SHA256, compute_gene_order_sha256, get_authoritative_gene_names

    raw_df = pd.read_csv(GEX_CSV)
    cell_cols = list(raw_df.columns[1:])
    assert len(cell_cols) == 60

    # 1. Original CSV contains 82 missing values, all in SF_539
    nan_counts = raw_df[cell_cols].isna().sum()
    assert int(nan_counts.sum()) == 82
    assert nan_counts[nan_counts > 0].to_dict() == {"SF_539": 82}

    raw_sf = raw_df["SF_539"].to_numpy(dtype=np.float32)
    nan_mask = np.isnan(raw_sf)
    assert int(nan_mask.sum()) == 82
    assert int((~nan_mask).sum()) == 894

    # 2. Load via load_nci60_gex -> all 82 replaced with 0.0, 894 non-missing exact, 0 NaN/Inf
    gex_dict = load_nci60_gex(GEX_CSV, target_dim=976)
    sf_loaded = gex_dict["SF_539"]
    assert sf_loaded.shape == (976,) and sf_loaded.dtype == np.float32
    assert np.all(np.isfinite(sf_loaded))
    assert np.all(sf_loaded[nan_mask] == 0.0)
    np.testing.assert_array_equal(sf_loaded[~nan_mask], raw_sf[~nan_mask])
    np.testing.assert_array_equal(gex_dict["SF539"], sf_loaded)

    # 3. All other 59 cell lines unchanged
    for col in cell_cols:
        if col == "SF_539":
            continue
        loaded_vec = gex_dict[col]
        assert np.all(np.isfinite(loaded_vec))
        np.testing.assert_array_equal(loaded_vec, raw_df[col].to_numpy(dtype=np.float32))

    # 4. 976-gene order unchanged
    csv_genes = [str(g).strip() for g in raw_df.iloc[:, 0].tolist()]
    assert csv_genes == get_authoritative_gene_names()
    assert compute_gene_order_sha256(csv_genes) == EXPECTED_GENE_ORDER_SHA256

    # 5. SF_539 expression vector identical across Scenarios 1, 2, 3 and between training & inference
    s1_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario1_combination.csv")
    s2_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario2_cell.csv")
    s3_csv = os.path.join(ROOT_DIR, "data", "splits", "scenario3_drug_60_20_20.csv")
    raw_pt = os.path.join(ROOT_DIR, "data", "features", "ecfp4_1024_raw", "drug_features_ecfp4_1024_raw.pt")
    s3_npz = os.path.join(ROOT_DIR, "checkpoints", "drugcell_crossattention", "descriptor_scaler_s3.npz")
    if all(os.path.exists(p) for p in (s1_csv, s2_csv, s3_csv, raw_pt, s3_npz)):
        from dataset import extract_scenario_nscs, load_descriptor_scaler, load_precomputed_drug_features

        feat_store = load_precomputed_drug_features(raw_pt)
        train_nscs, _, _ = extract_scenario_nscs(pd.read_csv(s3_csv))
        scaler = load_descriptor_scaler(s3_npz, train_nscs)

        scenario_sf_vecs = []
        for sc_csv in (s1_csv, s2_csv, s3_csv):
            sc_df = pd.read_csv(sc_csv)
            sf_row = sc_df[sc_df["cell_line_name"] == "SF539"].head(1)
            assert len(sf_row) == 1
            recs = parse_dataframe_to_records(sf_row, known_gex_dict=gex_dict)
            ds = DrugComboDataset(
                recs, gex_dict, drug_feature_store=feat_store, descriptor_scaler=scaler, feature_store_path=raw_pt
            )
            scenario_sf_vecs.append(ds[0]["cell_line"].numpy())

        for v in scenario_sf_vecs:
            np.testing.assert_array_equal(v, sf_loaded)

        m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
        model = CancerCombo(m_cfg)
        ckpt_p = str(tmp_path / "sf539_parity.ckpt")
        torch.save({"state_dict": model.state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)
        pred = SynergyPredictor(
            checkpoint_path=ckpt_p,
            config=m_cfg,
            scaler_path=s3_npz,
            train_nsc_ids=train_nscs,
            dti_path=os.path.join(ROOT_DIR, "data", "drug_target_embeddings_2048.xlsx"),
            pathway_path=os.path.join(ROOT_DIR, "data", "drug_pathway_embeddings.xlsx"),
            cell_gex_path=GEX_CSV,
        )
        np.testing.assert_array_equal(pred.resolve_cell_line_expression("SF-539"), sf_loaded)
        np.testing.assert_array_equal(pred.resolve_cell_line_expression("SF_539"), sf_loaded)
