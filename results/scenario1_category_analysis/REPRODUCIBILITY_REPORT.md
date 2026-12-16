# Reproducibility Report — Scenario 1 Six-Category TEST Evaluation

**Date:** 2026-12-16  
**Repository:** `cancercomb` (`doseweave_bio/cancercombo_candidate_c1/`)  
**Execution Status:** Complete (`0` errors, strict checkpoint provenance verification passed without `--allow_legacy_checkpoint`, `0` retraining required)

---

## 1. Environment & Runtime Provenance

| Component | Value |
|---|---|
| Operating System | Windows (`win32`) |
| Python Version | `3.14.7` (isolated `.venv`) |
| PyTorch Version | `2.14.0+cpu` (`torch.cuda.is_available() == False`; evaluated on CPU via `resolve_device`) |
| RDKit Version | `2025.09.4` (enforced by `descriptor_schema.py`) |
| Git Base Commit (`HEAD`) | `e30d4fde5ad3bbfa520190145a4e04e94e161bd3` |
| Code Revision Hash (`evaluate.compute_code_revision_hash`) | `108798a302476f76c1a04fa6b3c0a6343f35bd0ecc738d65d049f251ffee58bc` *(matches checkpoint `code_revision`)* |

---

## 2. Cryptographic Artifact Hashes

| Artifact | Path | SHA256 Digest | Verification |
|---|---|---|---|
| **Scenario 1 Checkpoint** (`scenario: 1`, `epoch: 140`, `seed: 42`, `best_val_rmse: 7.877897`) | `checkpoints/ablation_mean_pooling/scenario3/cancercombo_best.ckpt` | `4d22d1aac19b0f79730379a33c43add77f47bc0d3282f244dc16373c35a93107` | Original checkpoint preserved untouched |
| **Recovered Molecular Feature Store** | `checkpoints/ablation_mean_pooling/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` | `bf0e78af7ac805b3ad60893c3098bb4d8018e758cb3c387898a621373fd76645` | Exact byte match to `ckpt["molecular_feature_store_hash"]` (recovered from `cancercombo_candidate_c1.zip`; also extracted `.pkl`: `8addcf23118288ebe879171c3b0284c7f171f0e2a9e953a1b71193184b21a7a0`) |
| **Repo RDKit 2025.09.4 Feature Store** | `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` | `1d96b34bda72fc9fe94bf781c7f3848990457a1490cebde38beec8b689540636` | Preserved untouched for live `RDKit 2025.09.4` consistency |
| **Paired Scenario 1 Scaler** | `checkpoints/ablation_mean_pooling/scenario3/descriptor_scaler_s1.npz` | `dcc7ebfdac083b3c5126eaf17a5262149aa84d54f0c26935db5420b25255b87d` | Exact byte match to `ckpt["descriptor_scaler_hash"]` and bit-exact refit parity with recovered `.pt` |
| **Scenario 1 Split CSV** (`251,682` rows; `50,545` test rows) | `data/splits/scenario1_combination.csv` | Raw CRLF: `1b53002a962a30a8bfbd0355743be26ca9bfc42a2861c298411ed42b9c52d623`<br>Normalized LF: `0139140bdd90da5f375b9e620a4f64992134e55ace9c4bd817ff3ed392487aee` | Normalized LF matches `ckpt["split_sha256"]` bit-for-bit |
| **Cell-Line GEX Matrix** | `data/features/NCI-60_landmark_gex.csv` | `cbf6dedf1eb674f9408735d0a52653a1bf23ec63a3b34279fce2295ce803d280` | Exact match to `ckpt["gex_feature_store_hash"]` |
| **ConPLex DTI Embeddings** | `data/drug_target_embeddings_2048.xlsx` | `15ec52aff5e9d10ff71c20644b17fa5587b161f189b9e266bfbe9bc2ca4b3f11` | Exact match to `ckpt["dti_feature_store_hash"]` |
| **Reactome Pathway Embeddings** | `data/drug_pathway_embeddings.xlsx` | `c9d71de9cb9b5748f43eda63902705aa20bf1fa3816d7022bbbf761b9745d972` | Exact match to `ckpt["pathway_feature_store_hash"]` |
| **Model Config Hash** | `corrective_validation/original_smoke/config.yaml` | `bf49a34fb3c8682914b13f499cf4b500e901481bc90e2431dced96596b70a38b` | Exact match to `ckpt["config_hash"]` |
| **Train NSC Hash (Scaler / Comma)** | `95` sorted NSCs (`split == 1`) | `9132759993a9a354d41c586c7df1f1001c506640c57dce5d84132637a3ed9e12` | Cross-verified via `verify_train_nsc_hash_consistency` |
| **Train NSC Hash (Checkpoint / Newline)** | `95` sorted NSCs (`split == 1`) | `63f604fec761de75470874cb71e8483da6e26ff704d6215f407461e91de9d47a` | Exact match to `ckpt["train_nsc_hash"]` |

---

## 3. Root-Cause Findings & Recovered Artifact Evidence

1. **Original Molecular Feature Store Recovery (`Case A`):**
   - Recovered `drug_features_ecfp4_1024_raw.pt` (SHA256 `bf0e78af...`) from `C:\Users\jishn\Downloads\cancercombo_candidate_c1.zip` into `checkpoints/ablation_mean_pooling/ecfp4_1024_raw/` (preserving `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` at `1d96b34b...` untouched).
   - Comparison across all `380` keys (`95` unique normalized NSCs and SMILES/NSC aliases) between `bf0e78af...` and `1d96b34b...`:
     - `0` Morgan fingerprint bit mismatches (`1024` bits, `radius=2`).
     - `199 / 200` RDKit descriptor coordinates bit-for-bit equal (`112` NaN values in both; identical `descriptor_sha256` `572e205b...` and `standardisation` policy `ecfp4_implicit_h_lfc_uncharger_v2`).
     - Only coordinate `28` (`BertzCT`) differs (`bf0e78af...` records `1201.029419` for NSC `740` and `304.518005` for NSC `750`, matching RDKit `2026.03.6` `BertzCT` values while keeping `2025.09.4` `NumHAcceptors`, though metadata records `rdkit_version: 2025.09.4`).
   - Re-fitting `DescriptorScaler` against `bf0e78af...` on the `95` Scenario 1 training NSCs yields exact array equality (`np.array_equal(...) == True`) with `checkpoints/ablation_mean_pooling/scenario3/descriptor_scaler_s1.npz` (`BertzCT` `median=759.04364`, `mean=926.66925`, `std=671.76172`).

2. **Split Line-Ending Normalization (`CRLF` vs `LF`):**
   - Git LFS `data/splits/scenario1_combination.csv` stores CRLF (`\r\n`, `1b53002a...`) line endings (`-text` in `.gitattributes`), whereas the DGX training copy used LF (`\n`, `0139140b...`).
   - `raw.replace(b"\r\n", b"\n")` reproduces `0139140bdd90da5f375b9e620a4f64992134e55ace9c4bd817ff3ed392487aee` bit-for-bit without altering any data row.

---

## 4. Model & Preprocessing Configuration

- **Architecture ID:** `CancerCombo:d256_h4_ff512_tok300_pw16_head256_mean_pooling`
- **ModelConfig:** `d_model=256`, `n_heads=4`, `d_ff=512`, `dropout=0.2`, `morgan_in_dim=1024`, `morgan_radius=2`, `descriptor_in_dim=200`, `cell_in_dim=976`, `e_min=0.0`, `e_max=1.0`, `c_min=1e-6`, `c_max=1e3`, `h_min=0.1`, `h_max=10.0`, `alpha_min=1e-4`, `alpha_max=100.0`, `n_cell_tokens=300`, `prediction_head_emb_size=256`, `dti_in_dim=2048`, `pathway_in_dim=16`, `pooling_mode='mean'`
- **Preprocessing Policy:** `ecfp4_implicit_h_lfc_uncharger_v2`, schema `morgan1024_r2_desc200_572e205ba9e6`, Pathway z-score standardization (`num_train_drugs=95`, `raw_pc1_variance_ratio=0.9951`, clipped `[-5.0, 5.0]`), dose units scaled from `M` to `uM`.

---

## 5. Evaluation Command & Integrity Audit

```bash
python -m analysis.category_evaluation \
  --checkpoint checkpoints/ablation_mean_pooling/scenario3/cancercombo_best.ckpt \
  --config corrective_validation/original_smoke/config.yaml \
  --scenario 1 \
  --split_type test \
  --output_dir results/scenario1_category_analysis
```

- **Evaluated partition:** `split == 3` (held-out TEST set only, `50,545` surfaces / `808,720` viability points).
- **Duplicate `(unordered_pair, cell_line)` entries in TEST:** `0`.
- **Unclassified drug combinations:** `0` (`95/95` dataset NSCs verified).
- **Target viability range:** `[0.0200, 172.8600]`, `mean=85.6889`, `std=25.2497`.
- **Predicted viability range:** `[0.5353, 100.0000]`, `mean=85.4769`, `std=24.2327`.

---

## 6. Evaluation Metrics (Scenario 1 Held-Out TEST Split, `n = 50,545` Surfaces)

### 6.1 Overall TEST Performance

| Metric | Value |
|---|---:|
| Surfaces Evaluated | `50,545` (`808,720` grid points) |
| MSE | `61.303059` |
| RMSE | `7.829627` |
| MAE | `4.661622` |
| R² | `0.903846` |
| Pearson r | `0.950787` |
| Spearman ρ | `0.784653` |
| Global Top-K Precision (`k=10%`) | `0.888456` |
| Global Top-K Recall (`k=10%`) | `0.888368` |
| Global Top-K Hit Rate | `1.000000` |
| Surface RMSE Mean / Median | `6.553236` / `5.496302` |
| Surface MAE Mean / Median | `4.661622` / `4.037498` |

### 6.2 Six-Category TEST Breakdown

*(Source: `results/scenario1_category_analysis/category_metrics.csv` & `category_counts.csv`)*

| Category | Status | Surfaces | Pairs | Cells | MSE | RMSE | MAE | R² | Pearson r | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chemotherapy–Chemotherapy** | `ok` | `16,877` | `291` | `60` | `70.5064` | `8.3968` | `4.8738` | `0.9075` | `0.9529` | `0.8478` |
| **Chemotherapy–Targeted** | `ok` | `11,468` | `196` | `60` | `61.5426` | `7.8449` | `4.8137` | `0.9055` | `0.9517` | `0.7876` |
| **Chemotherapy–Other** | `ok` | `13,157` | `224` | `60` | `59.0092` | `7.6817` | `4.4776` | `0.9011` | `0.9493` | `0.7546` |
| **Targeted–Targeted** | `ok` | `2,118` | `36` | `60` | `65.0753` | `8.0669` | `4.9244` | `0.8910` | `0.9441` | `0.7417` |
| **Targeted–Other** | `ok` | `4,918` | `84` | `60` | `45.1556` | `6.7198` | `4.3126` | `0.8601` | `0.9276` | `0.6476` |
| **Other–Other** | `ok` | `2,007` | `34` | `60` | `33.1669` | `5.7591` | `3.7919` | `0.8087` | `0.8994` | `0.5893` |
| **Unclassified** | `empty` | `0` | `0` | `0` | `NaN` | `NaN` | `NaN` | `NaN` | `NaN` | `NaN` |

---

## 7. Verification Tests & Source Modifications

### 7.1 Files Added or Modified
- Added recovered artifact directory `checkpoints/ablation_mean_pooling/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}` (`bf0e78af...` / `8addcf23...`).
- [evaluate.py](file:///C:/Users/jishn/Downloads/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1/evaluate.py): Added `compute_lf_sha256`, `resolve_feature_store_path`, `verify_train_nsc_hash_consistency`, strict raw+LF `split_sha256` matching in `validate_checkpoint_compatibility`, and optional `--feature_store` CLI flag.
- [analysis/category_evaluation.py](file:///C:/Users/jishn/Downloads/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1/analysis/category_evaluation.py): Integrated `resolve_feature_store_path`, `verify_train_nsc_hash_consistency`, `--feature_store`, and returned provenance metadata dict.
- [export_scenario_predictions.py](file:///C:/Users/jishn/Downloads/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1/export_scenario_predictions.py): Integrated `resolve_feature_store_path` and `verify_train_nsc_hash_consistency`.
- [split_dataset.py](file:///C:/Users/jishn/Downloads/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1/split_dataset.py): Enforced `lineterminator="\n"` on split CSV writes.
- [tests/test_checkpoint_integrity.py](file:///C:/Users/jishn/Downloads/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1/tests/test_checkpoint_integrity.py): Added `test_split_crlf_lf_provenance_and_nsc_hash_consistency`.

### 7.2 Automated Test Results
- Focused suite (`tests/test_checkpoint_integrity.py`, `tests/test_drug_category_analysis.py`): **`11 passed in 9.07s`**
- Full repository suite (`.\.venv\Scripts\python.exe -B -m pytest -v -p no:cacheprovider tests`): **`70 passed, 5 skipped in 23.49s`** (`0` failures; the 5 skipped tests look for `checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz` which was previously relocated in commit `e30d4fd`).

---

## 8. Remaining Scientific & Operational Limitations

1. **Feature Store Registry Split (`bf0e78af...` vs `1d96b34b...`):** The recovered `ablation_mean_pooling` training feature store (`bf0e78af...`, paired with the checkpoint and its `.npz` scalers) differs from `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` (`1d96b34b...`) at coordinate `28` (`BertzCT`) only. Live `SynergyPredictor` SMILES calls under pinned `RDKit 2025.09.4` compute `1d96b34b...` `BertzCT` (`mean = 893.27`), whereas `descriptor_scaler_s1.npz` expects `BertzCT` `mean = 926.67`; online prediction on `bf0e78af...`-trained checkpoints should pass `bf0e78af...`-aligned descriptors or retrain a checkpoint natively on `1d96b34b...` (`RDKit 2025.09.4`).
2. **Scenario 1 Generalization Scope:** Scenario 1 splits drug combinations (`60/20/20`), so all `95` individual drugs appear in Training (`split == 1`) with novel pair compositions held out in TEST (`split == 3`). Evaluating unseen-drug generalization requires running Scenario 3 against its matched checkpoint (`checkpoints/ablation_mean_pooling/scenario1/cancercombo_best.ckpt`, `epoch=16`).
3. **Directory vs. Metadata Naming:** `checkpoints/ablation_mean_pooling/scenario3/` holds Scenario 1 (`cancercombo_best.ckpt` + `descriptor_scaler_s1.npz`) while `checkpoints/ablation_mean_pooling/scenario1/` holds Scenario 3 (`scenario=3` + `descriptor_scaler_s3.npz`); always verify `--scenario` against checkpoint metadata rather than folder names.
4. **Upper-Bound Ceiling on Target Viability:** Under `e_min=0.0`, `e_max=1.0`, `e0=100.0`, predictions are strictly bounded in `(0, 100.0]`, whereas raw experimental TEST targets reach `172.8600`.
5. **CPU Execution:** Executed on Windows CPU (`torch 2.14.0+cpu`); no NVIDIA GPU was attached to this host.
