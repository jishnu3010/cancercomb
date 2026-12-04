# Changelog — CancerCombo Candidate C1 Refactoring (Phases 0–5)

## Phase 0 — Read-Only Baseline Audit
- Inspected full directory structure, model parameters (`14,010,520`), config files, call graphs, molecular preprocessing, scalers, split integrity, and baseline tests (`162 passed, 1 failed` due to hardcoded external OneDrive path in `test_morgan_fingerprint_exception_handling.py::test_6_implementation_parity`).
- Verified Scenario 3 target statistics (`data/splits/scenario3_drug_60_20_20.csv`): `1,238,782 / 4,482,592` (`27.6354%`) target wells exceed `100.0` (max `179.25`), output-ceiling RMSE floor `3.192233` (Test `3.211843`) and MAE floor `1.139988` (Test `1.155137`).
- Verified `0` duplicate `(unordered drug pair, cell line)` matrices across `data/splits/scenario{1,2,3}*.csv` and `100%` (`4,559,264 / 4,559,264`) source archive rows ordered `Drug1 <= Drug2` alphabetically by drug name.
- Measured raw training pathway PC1 variance ratio on Scenario 3 (`57` drugs): `0.994048` (`99.4048%` > `95%`).
- Delivered `BASELINE_AUDIT.md` in project root.

## Phase 1 — Correct Hill Efficacy Bounds & Checkpoint Compatibility
- Updated `config.yaml` (`e_min: 0.0`, `e_max: 1.0`, keeping `e0: 100.0`) and `config.py` (`_require_efficacy_bound`, removing silent `.get(..., 0.0/1.0)` defaults and enforcing finite `0.0 <= e_min < e_max`).
- Added `get_feature_schema_version` in `descriptor_schema.py` and persisted `e_min`, `e_max`, `preprocessing_policy_version`, and `feature_schema_version` in checkpoints and `preprocessing_config.json` (`train.py`, `dataset.py`, `evaluate.py`).
- Added strict checkpoint compatibility validation (`validate_checkpoint_compatibility`, `load_checkpoint_strictly`) invoked during `train.py --resume`, `evaluate.py`, `export_scenario_predictions.py`, and `SynergyPredictor.__init__`.
- Updated tests and documentation to remove references to `e_max = 2.0`.

## Phase 2 — Inactive Component Removal, Native Training Engine, & Predictor Ordering
- Removed inactive MolFormer, drug-drug attention, symmetric fusion, unused encoder, `DoseResponsePredictor` bias heads, auxiliary loss (`aux_lambda`), Hill `sigma`/`add_noise`, non-pathway cell branch, modality toggles (`use_dti`/`use_pathway`), mock helpers, debug hooks, and Lightning `trainer.py` branch (detailed in `DELETION_REPORT.md`).
- Updated `load_nci60_gex` in `dataset.py` to raise `FileNotFoundError`/`ValueError` rather than silently returning `{}`.
- Updated `predictor.py` (`SynergyPredictor`) and `main.py` to require explicit `doses_unit` (`"uM"` or `"M"`, no default) with single-pass Molar conversion.
- Added `AUTHORITATIVE_NSC_TO_DRUG_NAME` (all `101` NSCs) in `nsc_mapping.py` and `resolve_drug_name` / `order_pair_like_training` in `predictor.py`, enforcing `Drug1 <= Drug2` during forward inference and transposing returned viability matrices and Drug 1/2 Hill parameters back to caller order when swapped.

## Phase 3 — Molecular Preprocessing Standardization, ECFP4, & Pathway Scaling
- Updated molecular configuration to ECFP4 `morgan_radius: 2` (`config.yaml`, `config.py`, `preprocessor.py`, `precompute_molecular_features.py`, `dataset.py`, `evaluate.py`, `predictor.py`) with `RAW_FEATURE_STORE_PATH = "data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt"`.
- Implemented uniform `standardize_smiles_string` policy (`STANDARDISATION_POLICY_VERSION = "ecfp4_implicit_h_lfc_uncharger_v2"`): leaves molecules containing 17 protected metals/metalloids (`Pt, As, Fe, Cu, Zn, Au, Bi, Ga, Ru, Sn, Sb, Ge, Ti, V, Co, Ni, Pd`) untouched, applies `LargestFragmentChooser(preferOrganic=True)` + `Uncharger` to all others, removed `Chem.AddHs()` (`add_hs = False`), and preserved the exact `200`-D ordered RDKit descriptor vector.
- Changed RDKit version mismatch handling in `descriptor_schema.py` to emit `RuntimeWarning` while still enforcing exact `descriptor_names` and `descriptor_sha256`.
- Added duplicate combined `(Morgan + 200-D descriptor)` vector collision check (`ValueError`) and `generate_standardization_audit_csv` in `precompute_molecular_features.py`.
- Added TRAIN-only `fit_pathway` / `fit_pathway_from_store` / `transform_pathway` (z-score standardization clipped to `[-5.0, 5.0]`, zero-fill for missing `mask == 0.0`, PC1 > `0.95` warning) to `DescriptorScaler`, persistence (`.npz`, `.pkl`, `preprocessing_config.json`), `DrugComboDataset`, `SynergyPredictor`, `fit_descriptor_scaler.py`, and `train.py`.
- Regenerated feature store (`data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` & `.pkl`), standardization audit (`molecular_standardization_audit.csv`: `101` drugs, `4` protected metals, `23` changed, `0` collisions), and Scenario 1–3 scalers (`checkpoints/drugcell_crossattention/descriptor_scaler_s{1,2,3}.npz`).

## Phase 4 — Consolidated Test Suite (`tests/`)
- Consolidated root `test_*.py` scripts into 5 focused modules under `tests/` (`test_preprocessing_and_features.py`, `test_scalers_and_masking.py`, `test_hill_and_model_contracts.py`, `test_predictor_and_metrics.py`, `test_splits_and_smoke.py`) + `tests/conftest.py`.
- Investigated and documented the baseline failing test (`test_6_implementation_parity`).
- Verified all `22` consolidated tests in `tests/` pass (`0` failures).

## Phase 5 — Final Verification & Documentation Update
- Updated `README.md`, `docs/README.md`, `docs/PREPROCESSING.md`, `docs/EVALUATION_AND_PREDICTION.md`, and runbook documentation.
- Verified complete package + Scenario 3 split integrity (note: the legacy deployment file-manifest script and SHA256 file list were subsequently retired).

## Post-Refactor Comprehensive Engineering Audit & Verification (Stage A / Stage B)
- **Stage A Read-Only Audit:** Produced [`ENGINEERING_AUDIT_BASELINE.md`](ENGINEERING_AUDIT_BASELINE.md), [`MOLECULAR_PREPROCESSING_AUDIT.csv`](MOLECULAR_PREPROCESSING_AUDIT.csv) (all `101` unique NSC drugs), [`MOLECULAR_PREPROCESSING_REPORT.md`](MOLECULAR_PREPROCESSING_REPORT.md), [`TRAINING_INFERENCE_CONSISTENCY_REPORT.md`](TRAINING_INFERENCE_CONSISTENCY_REPORT.md), [`CELLLINE_ENCODER_VERIFICATION.md`](CELLLINE_ENCODER_VERIFICATION.md), and [`MODALITY_MASKING_TEST_REPORT.md`](MODALITY_MASKING_TEST_REPORT.md).
- **`preprocessor.py`:** Added explicit warning/error logging to `standardize_smiles()` and `get_physical_descriptors()`, made `get_morgan_fingerprint(None)` fail loudly (`ValueError`), keyed `self._cache` by `(morgan_nbits, morgan_radius, n_descriptors, canonical_smiles)`, and fixed stale `explicit H addition` docstring.
- **`dataset.py` & `export_scenario_predictions.py`:** Added `fingerprint_settings` (`include_chirality=False`, `use_bond_types=True`, `use_features=False`) validation in `load_precomputed_drug_features()`, added `weights_only=False` in `load_pathway_embeddings()`, and passed `config=m_config` to `load_precomputed_drug_features()` in `export_scenario_predictions.py`.
- **`predictor.py`:** Fixed `predict_batch()` handling when all batch items require alphabetical pair swapping (`all_swapped`) over asymmetric `(M, N)` dose grids, and added explicit rejection of boolean `cell_line_gene_expr` inputs.
- **Cell-Line Encoder Documentation (`blocks/cell_encoder.py`, `cancercombo.py`, `docs/ARCHITECTURE.md`, `docs/KNOWN_LIMITATIONS.md`, `README.md`):** Corrected the description of the `300` outputs to `"300 learned cell-line latent tokens derived from gene-expression input"` and aligned `docs/ARCHITECTURE.md` with the exact active `14,010,520`-parameter model.
- **Expanded Verification Suite (`tests/`):** Added `test_in_repo_implementation_parity_and_dataset_vs_predictor_6_modalities`, `test_missing_modality_masking_all_four_combos_and_mixed_batch`, `test_cell_line_encoder_output_shape_gene_order_and_gradients`, `fingerprint_settings` validation, and asymmetric `predict_batch()` tests; recorded final results in [`TEST_RESULTS.md`](TEST_RESULTS.md) and [`FINAL_ENGINEERING_VERIFICATION.md`](FINAL_ENGINEERING_VERIFICATION.md).

## Post-Audit Maintenance Corrections (Cell GEX, Compact Heads, Training Protocol, & Pathway Scaler Safety)
- **NCI-60 Missing GEX Imputation (`dataset.py`):** Replaced cross-panel median imputation for the `82` missing `SF_539` values with constant `0.0` imputation matching DeepSynBa (`torch.nan_to_num`).
- **`DescriptorEncoder` (`blocks/descriptor_encoder.py`):** Removed redundant input `nn.LayerNorm(200)` (`-400` params: `14,010,520 → 14,010,120`).
- **Cell-Line Expression Encoder Terminology (`blocks/cell_encoder.py`, `cancercombo.py`, `config.py`):** Renamed `pathway_map`/`pathway_projection`/`pathway_embeddings`/`pathway_scores`/`n_pathways` to `expression_to_token_scores`/`token_score_projection`/`cell_token_embeddings`/`cell_token_scores`/`n_cell_tokens`.
- **Compact Progressive Prediction Heads (`blocks/prediction_heads.py`, `config.yaml`, `config.py`, `evaluate.py`):** Replaced `512 → 1024 → 512 → 256 → 1` (`9,482,248` head params) with `512 → 256 → 128 → 64 → 1` (`prediction_head_emb_size: 256`, `1,387,528` head params; **`5,915,400`** total parameters) and added explicit checkpoint head-capacity validation in `load_checkpoint_strictly`.
- **Training Protocol (`train.py`, `losses.py`, `helpers.py`, `config.yaml`):** Switched `ReduceLROnPlateau` and best-checkpoint selection from combined `val_loss` to `val_rmse`, added `EarlyStopping` (`patience=40`, `min_delta=1e-4`, `max_epochs=500`), isolated `DataLoader` and `CancerComboLoss` RNG streams, and disabled `cudnn.benchmark`.
- **Pathway Scaler Safety (`dataset.py`, `predictor.py`):** Removed silent raw-vector fallback in `DescriptorScaler.transform_pathway()` and callers (`DrugComboDataset`, `SynergyPredictor`) via `validate_pathway_scaler()`, and added all-zero vector rejection in `load_pathway_embeddings()`.

## Drug–Cell Cross-Attention Corrections (`blocks/drug_cell_attention.py`, `cancercombo.py`)
- **Pre-LN Residual & LayerNorm Placement (`blocks/drug_cell_attention.py`):** Replaced `self.norm(q + attn_out)` + `self.ffn(x) + x` (where `LayerNorm` was inside `self.ffn`) with standard Pre-LN `x = self.norm1(q + attn_out)` and `out = x + self.ffn(self.norm2(x))`, removing `LayerNorm` from `self.ffn` (`256 → 512 → 256` `Linear → ReLU → Dropout → Linear`). Module parameter count remains unchanged at `527,104` (`5,915,400` total model parameters).
- **Wired `d_ff` Configuration (`blocks/drug_cell_attention.py`, `cancercombo.py`):** Added `d_ff: int = 512` (validated `d_ff > 0`) to `DrugCellCrossAttention.__init__` and passed `config.d_ff` from `CancerCombo.__init__`.
- **Shared Cell K/V Projections (`blocks/drug_cell_attention.py`, `cancercombo.py`):** Added `project_cell_kv()`, `_attend_with_kv()`, and `forward_pair(Z_A, Z_B, cell_emb)` so `k_proj(cell_emb)` and `v_proj(cell_emb)` execute once per drug pair while preserving separate `Q_A`/`Q_B` queries and independent `cond_a`/`cond_b` outputs (reducing per-pair module MACs from `79,736,832` to `40,415,232`, a `49.31%` reduction).
- **Focused Verification (`tests/test_drug_cell_attention.py`) & Docs (`docs/ARCHITECTURE.md`):** Added unit tests for shapes, finiteness, gradients, K/V-sharing equivalence, dropout/eval behavior, `d_ff` propagation, and `4×4` forward pass; updated `docs/ARCHITECTURE.md`.
