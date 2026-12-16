# DoseWeave (CancerCombo) — Complete Codebase Audit

**Audited Repository:** `doseweave_bio/cancercombo_candidate_c1/`  
**Parent Context Directory:** `doseweave_bio/`  
**Audit Date:** 2026-12-16  
**Active Dataset Cohort:** 95 normalized NSC drugs, 60 NCI-60 cell lines, 251,682 dose-response `4×4` matrices (`data/splits/*.csv`)  
**Git HEAD:** `514f5ff` (*Update README.md with 95-drug stats and complete DGX commands*)

---

## 1. Executive Summary & Git State

- `doseweave_bio/` is a plain parent folder containing `BASELINE_AUDIT.md`, `audit_reports/` (8 historical audit/report markdown files), and the active Git repository `cancercombo_candidate_c1/`.
- `cancercombo_candidate_c1/` tracks core Python modules, model blocks (`blocks/`), unit/integration tests (`tests/`), frozen data tables (`data/`), Git LFS split CSVs (`data/splits/*.csv`), precomputed ECFP4/descriptor stores (`data/features/ecfp4_1024_raw/`), and historical diagnostics.
- The working tree relative to `HEAD` (`514f5ff`) contains active uncommitted Ablation 8 & corrective-audit work across 17 tracked files (`blocks/multimodal_drug_encoder.py`, `config.py`, `config.yaml`, `dataset.py`, `descriptor_schema.py`, `evaluate.py`, `export_scenario_predictions.py`, `main.py`, `predictor.py`, `train.py`, `.gitignore`, and 6 test files) plus untracked files (`run_pooling_study.py`, `verify_pooling_parity.py`, `tests/test_corrective_inputs.py`, `tests/test_stream_mean_pooling.py`, `ablation_*.md`, `corrective_validation/`, `pooling_validation/`).
- **Important finding on dataset/docs synchronization:** The active splits (`data/splits/*.csv`), `molecular_standardization_audit.csv`, and `README.md` reflect the **95-drug cohort** (`251,682` matrices), whereas `docs/*`, `diagnostics/missing_biological_embeddings/*`, `MOLECULAR_PREPROCESSING_AUDIT.csv`, and `verify_scenario3_split_comprehensive.py` still reflect the earlier **101-drug cohort** (`280,162` or `284,954` matrices).
- **Important finding on runtime environment:** `requirements.txt` and `descriptor_schema.py` enforce `rdkit==2025.09.4`. On the audited Windows host (`C:\Python314\python.exe`), `rdkit 2026.03.6` and CPU-only `torch 2.14.0+cpu` are installed globally, causing 24 RDKit-version-guarded tests to fail unless run in a pinned `rdkit==2025.09.4` environment. No full Scenario 1/2/3 trained model checkpoints exist in `checkpoints/drugcell_crossattention/` (only Scenario 1–3 scalers and `preprocessing_config.json` are present; a 1-epoch Scenario 1 smoke checkpoint exists at `corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt`).

---

## 2. Existing Project Structure

### 2.1 Parent Directory (`doseweave_bio/`)

```text
doseweave_bio/
├── BASELINE_AUDIT.md                     # Historical Phase 0 read-only audit (101-drug pre-refactor baseline)
├── audit_reports/                        # 8 historical audit & correction reports (retained for provenance)
│   ├── architecture_and_pathway_audit.md
│   ├── documentation_cleanup_and_dgx_runbook_report.md
│   ├── drug_cell_cross_attention_audit.md
│   ├── drug_cell_cross_attention_corrections.md
│   ├── final_documentation_cleanup_report.md
│   ├── final_documentation_integrity_audit.md
│   ├── molecular_standardization_audit_report.md
│   └── pathway_architecture_corrections.md
└── cancercombo_candidate_c1/             # Active Git repository
```

### 2.2 Active Repository (`cancercombo_candidate_c1/`)

```text
cancercombo_candidate_c1/
├── .git/                                 # Git metadata + LFS storage
├── .gitattributes                        # Git LFS rules for data/splits/*.csv
├── .gitignore                            # Ignores caches, logs, checkpoints/, venv, *.md (with report exceptions)
├── README.md                             # Existing concise DGX README (95-drug stats)
├── CHANGELOG.md                          # Chronological refactoring changelog (untracked due to *.md ignore)
├── requirements.txt                      # Python dependencies (pins rdkit==2025.09.4)
├── config.yaml                           # Active model & training YAML config (pooling_mode: attention)
├── config.py                             # Config dataclasses, load_config(), scenario path helpers
│
├── cancercombo.py                        # Top-level CancerCombo nn.Module (5,915,400 params in attention mode)
├── blocks/                               # Neural network submodules
│   ├── cell_encoder.py                   # CellLineEncoder (976 -> 300 x 256 latent cell tokens)
│   ├── descriptor_encoder.py             # DescriptorEncoder (200 -> 256 -> 256)
│   ├── drug_cell_attention.py            # Pre-LN 4-head DrugCellCrossAttention (shared K/V)
│   ├── hill_equation.py                  # Differentiable BivariateHillSolver (e0 = 100.0)
│   ├── morgan_encoder.py                 # MorganEncoder (1024 -> 256 -> 256)
│   ├── multimodal_drug_encoder.py        # MultimodalDrugEncoder, Chemistry/Biology pooling, StreamMeanPooling, GatedFusion
│   └── prediction_heads.py               # CancerComboPredictionHeads (8 progressive MLPs -> Hill params)
│
├── dataset.py                            # DrugComboDataset, DescriptorScaler, GEX/DTI/Pathway loaders
├── preprocessor.py                       # MolecularPreprocessor (SMILES standardization, ECFP4, 200-D RDKit)
├── descriptor_schema.py                  # Pinned RDKit 2025.09.4 & 200-D descriptor SHA256 guard
├── gene_schema.py                        # Authoritative 976-gene NCI-60 order & SHA256 guard
├── nsc_mapping.py                        # AUTHORITATIVE_NSC_TO_SMILES & AUTHORITATIVE_NSC_TO_DRUG_NAME (101 NSCs)
├── precompute_molecular_features.py      # Feature store builder + TRAIN-only scaler helper
├── fit_descriptor_scaler.py              # CLI to fit scenario DescriptorScaler on split == 1 only
├── split_dataset.py                      # Deterministic Scenario 1/2/3 split generator
│
├── train.py                              # Native PyTorch training loop + AdamW/ReduceLROnPlateau/EarlyStopping
├── evaluate.py                           # ModelEvaluator, checkpoint provenance validation, CLI evaluation
├── predictor.py                          # SynergyPredictor (online single/batch inference + pair ordering)
├── export_scenario_predictions.py        # Batch prediction + Hill parameter export to CSV/XLSX
├── main.py                               # Unified CLI wrapper (train / evaluate / predict)
├── losses.py                             # CancerComboLoss (MSE + MarginRankingLoss)
├── metrics.py                            # Pooled, per-surface, Top-K, and grouped evaluation metrics
├── helpers.py                            # Determinism, seeding, thread enforcement
├── logger.py                             # Console/file logging setup
│
├── run_pooling_study.py                  # Paired attention vs. mean pooling experiment runner
├── verify_pooling_parity.py              # 95-drug feature & 32-surface online/cached parity verifier
├── verify_scenario3_split_comprehensive.py # Legacy 101-drug Scenario 3 split verifier (outdated counts/SHA)
│
├── data/
│   ├── DrugCombination_with_NSC_ID.zip   # Raw NCI-ALMANAC drug combination screen (50.67 MB)
│   ├── drug_target_embeddings_2048.xlsx  # Frozen 2048-D DTI embeddings
│   ├── drug_pathway_embeddings.xlsx      # Frozen 16-D Reactome pathway embeddings
│   ├── features/
│   │   ├── NCI-60_landmark_gex.csv       # 976 x 60 NCI-60 gene expression matrix
│   │   ├── nci60_landmark_genes_976.txt  # Authoritative 976-gene manifest (gitignored)
│   │   └── ecfp4_1024_raw/               # Precomputed 95-drug ECFP4 + 200-D descriptor store (.pt, .pkl)
│   └── splits/                           # Git LFS Scenario 1, 2, 3 split CSVs (251,682 rows each)
│
├── checkpoints/drugcell_crossattention/  # Scenario 1-3 scalers + preprocessing_config.json (no .ckpt on disk)
├── docs/                                 # 8 detailed docs (contain older 101-drug figures; need sync/cleanup)
├── diagnostics/missing_biological_embeddings/ # Legacy 101-drug missing-modality audit CSVs & report
├── corrective_validation/                # RDKit corrective replay evidence, logs, original_smoke checkpoint
├── pooling_validation/                   # Prepared config.yaml & parameters.json for attention vs. mean arms
├── tests/                                # 11 pytest modules (64 tests total) + conftest.py
├── ablation_*.md                         # 3 tracked ablation/corrective audit reports
├── MOLECULAR_PREPROCESSING_AUDIT.csv     # Legacy 101-drug preprocessing audit table
├── molecular_standardization_audit.csv   # Active 95-drug standardization audit table
├── cancercombo.log                       # Local runtime log (~320 KB, gitignored)
├── __pycache__/ & blocks/__pycache__/ & tests/__pycache__/ # Python bytecode caches
└── .pytest_cache/                        # Pytest cache
```

---

## 3. Active Modules & Responsibilities (41 Python Files)

### 3.1 Core Model & Neural Blocks (8 files)
- `cancercombo.py`: Defines `CancerCombo(config)` assembling `MultimodalDrugEncoder`, `CellLineEncoder`, `DrugCellCrossAttention`, pair concatenation `[cond_a; cond_b]`, `CancerComboPredictionHeads`, and `BivariateHillSolver(e0=100.0)`.
- `blocks/morgan_encoder.py`: `MorganEncoder` (`1024 -> 256 -> 256` MLP).
- `blocks/descriptor_encoder.py`: `DescriptorEncoder` (`200 -> 256 -> 256` MLP, no input LayerNorm).
- `blocks/multimodal_drug_encoder.py`: `DTIEncoder`, `PathwayEncoder`, `ChemistryAttentionPooling`, `BiologyAttentionPooling`, `StreamMeanPooling`, `ChemistryAnchoredGatedFusion`, and `MultimodalDrugEncoder` (with training-time modality dropout).
- `blocks/cell_encoder.py`: `CellLineEncoder` projecting `976`-D GEX into `300` learned `(B, 300, 256)` cell-line tokens.
- `blocks/drug_cell_attention.py`: `DrugCellCrossAttention` implementing 4-head Pre-LN cross-attention with shared `K`/`V` projections (`forward_pair`).
- `blocks/prediction_heads.py`: `DeepSynBaPredictionHead` & `CancerComboPredictionHeads` (8 independent `512 -> 256 -> 128 -> 64 -> 1` MLPs predicting bounded Hill parameters `e1, e2, e3, log_c1, log_c2, h1, h2, alpha`).
- `blocks/hill_equation.py`: `BivariateHillSolver` evaluating the 2D log-sum-exp Hill surface `(B, M, N)` in `(0, 100]` with exact `Y(0, 0) = 100.0`.

### 3.2 Data, Schema & Preprocessing (7 files)
- `config.py`: `ModelConfig` and `TrainingConfig` dataclasses, `load_config()`, `RAW_FEATURE_STORE_PATH`, `SCENARIO_CONFIG`, `get_scenario_split_path()`, `get_scenario_scaler_path()`.
- `descriptor_schema.py`: Enforces `EXPECTED_RDKIT_VERSION == "2025.09.4"` and `EXPECTED_DESCRIPTOR_SHA256` (`572e205b...`) for the 200-D RDKit descriptor schema.
- `gene_schema.py`: Enforces the 976-gene NCI-60 order (`EXPECTED_GENE_ORDER_SHA256 == 86760020...`).
- `nsc_mapping.py`: Stores `AUTHORITATIVE_NSC_TO_SMILES` (`101` NSCs) and `AUTHORITATIVE_NSC_TO_DRUG_NAME` (`101` NSCs). All `95` active split NSCs are present; `6` excluded NSCs (`762, 45388, 77213, 85998, 92859, 761431`) remain for historical/source-archive compatibility.
- `preprocessor.py`: `MolecularPreprocessor` (`standardize_smiles_string`, `ecfp4_implicit_h_lfc_uncharger_v2` policy, 1024-bit ECFP4, 200-D descriptors).
- `precompute_molecular_features.py`: Generates `drug_features_ecfp4_1024_raw.{pt,pkl}`, checks for descriptor/Morgan collisions, writes `molecular_standardization_audit.csv`, and provides `fit_scenario_scaler()`.
- `fit_descriptor_scaler.py`: Standalone CLI to fit `DescriptorScaler` strictly on `split == 1` drugs and save `descriptor_scaler_s{N}.npz`, `descriptor_scaler.pkl`, and `preprocessing_config.json`.
- `split_dataset.py`: Generates deterministic `scenario1_combination.csv`, `scenario2_cell.csv`, and `scenario3_drug_60_20_20.csv` splits (`seed=42`).
- `dataset.py`: `DescriptorScaler`, `DrugComboDataset`, `load_nci60_gex`, `load_dti_embeddings`, `load_pathway_embeddings`, `load_precomputed_drug_features`, `parse_dataframe_to_records`, `extract_scenario_nscs`, `normalize_clean_nsc`, `resolve_cell_line`.

### 3.3 Training, Evaluation, Prediction & Utilities (9 files)
- `train.py`: Native training loop (`run_training`), train-only scaler fitting/verification, `AdamW`, `ReduceLROnPlateau(val_rmse)`, `EarlyStopping(patience=40)`, best checkpoint saving (`cancercombo_best.ckpt` + provenance metadata).
- `evaluate.py`: `ModelEvaluator`, `load_checkpoint_strictly`, `validate_checkpoint_compatibility`, `build_artifact_context`, `build_checkpoint_metadata`, `run_evaluation`.
- `predictor.py`: `SynergyPredictor` (`predict`, `predict_batch`), `known_cell_expression`, `order_pair_like_training`, `validate_nsc_smiles_consistency`, strict expression convention/gene-order/scaler checks.
- `export_scenario_predictions.py`: `export_predictions()` exporting `Drug1_NSC`, `Drug2_NSC`, SMILES, `Cell_Line`, mean viability, RMSE, 8 Hill parameters (+ IC50 in µM), and flattened `4×4` pred/true grids to `.csv` and `.xlsx`.
- `main.py`: Unified CLI entrypoint (`--mode train|evaluate|predict`).
- `losses.py`: `CancerComboLoss` (MSE + dense masked `MarginRankingLoss`).
- `metrics.py`: `calculate_metrics`, `calculate_per_surface_metrics`, `calculate_per_surface_topk_metrics`, `calculate_grouped_metrics`, `verify_records_alignment`.
- `helpers.py`: `set_seed`, `enforce_single_thread`, `get_device`, determinism helpers.
- `logger.py`: `setup_logger`.

### 3.4 Experiment & Verification Scripts (3 files)
- `run_pooling_study.py`: Paired attention vs. mean pooling experiment runner (calls `train.py`, `evaluate.py`, `export_scenario_predictions.py`).
- `verify_pooling_parity.py`: Revalidates 95-drug molecular feature store parity and 32-surface cached-vs-online prediction parity.
- `verify_scenario3_split_comprehensive.py`: **Obsolete/broken for 95-drug splits** — hardcodes old 101-drug SHA256 (`d34dd185...`) and `280,162` (`60/20/21`) assertions.

### 3.5 Automated Tests (12 files in `tests/`)
- `tests/conftest.py`
- `tests/test_cell_line_normalization.py` (7 tests)
- `tests/test_checkpoint_integrity.py` (3 tests)
- `tests/test_corrective_inputs.py` (6 tests)
- `tests/test_drug_cell_attention.py` (7 tests)
- `tests/test_hill_and_model_contracts.py` (8 tests)
- `tests/test_predictor_and_metrics.py` (3 tests)
- `tests/test_preprocessing_and_features.py` (10 tests)
- `tests/test_scalers_and_masking.py` (10 tests)
- `tests/test_splits_and_smoke.py` (3 tests)
- `tests/test_stream_mean_pooling.py` (3 tests)
- `tests/test_training_protocol.py` (4 tests)
*(Total: 64 tests collected.)*

---

## 4. Proposed Removal List (Safe Cleanup Candidates)

All items below were verified via repository-wide import/reference scans and SHA256 comparison:

| Path | Kind | Size | Verification & Rationale |
|---|---|---:|---|
| `__pycache__/`, `blocks/__pycache__/`, `tests/__pycache__/` | Cache dirs (73 `.pyc` files) | 2,054.99 KB | Auto-generated Python bytecode; already in `.gitignore`. |
| `.pytest_cache/` | Cache dir (5 files) | 9.27 KB | Auto-generated pytest cache; already in `.gitignore`. |
| `cancercombo.log` | Temp log file | 319.79 KB | Local test/debug log from 2026-11-28; gitignored via `*.log`. |
| `corrective_validation/initial_suite.log` | Temp log file | 2.50 KB | Intermediate failed pytest run log; unreferenced; superseded by `corrective_validation/suite.log`. |
| `corrective_validation/collection_retry.log` | Temp log file | 1.29 KB | Intermediate pytest collection error log (`tests.txt`); unreferenced; superseded by `corrective_validation/suite.log`. |
| `corrective_validation/after/` (`descriptors.csv`, `summary.json`) | Duplicate dir (2 files) | 34.44 KB | Byte-for-byte SHA256 duplicate of `corrective_validation/final/{descriptors.csv,summary.json}`; 0 references in repo or audit reports. |

**Total Safe Cleanup Size:** `2,480,431` bytes (`2,422.30 KB` / `~2.37 MB`).

---

## 5. Duplicate & Obsolete Components Retained for Scientific Safety

To uphold reproducibility and avoid removing historical audit evidence without explicit verification:
1. **`verify_scenario3_split_comprehensive.py`** (tracked in Git): Outdated for the 95-drug splits (checks 101-drug `280,162` rows), referenced in `docs/DGX_TRAINING_RUNBOOK.md`. **Retained** (documented as legacy 101-drug verifier; do not delete tracked code silently).
2. **`MOLECULAR_PREPROCESSING_AUDIT.csv`** (tracked in Git): Legacy 101-drug audit CSV referenced in `CHANGELOG.md`; superseded by `molecular_standardization_audit.csv` (95 drugs). **Retained** for historical traceability.
3. **`diagnostics/missing_biological_embeddings/`** (tracked in Git): Audits the 101-drug cohort (`6` missing-modality drugs excluded from active 95-drug splits). **Retained** because it documents *why* those 6 drugs were excluded.
4. **`docs/` (8 Markdown files)** & **`doseweave_bio/{BASELINE_AUDIT.md,audit_reports/}`**: Historical documentation and reports. **Retained**; `README.md` will be rewritten as the single authoritative, fully synchronized entry-point guide.
5. **`corrective_validation/{before,version_only,final,original_smoke,scenario1_smoke_checkpoint,named_cell.txt,suite.log}`**: All linked directly from `ablation_8_corrective_audit_report.md`; `original_smoke/checkpoints/cancercombo_best.ckpt` (~64.86 MB) is the **only trained checkpoint on disk**. **Must be retained.**
6. **`pooling_validation/`**: Holds prepared `config.yaml` and `parameters.json` snapshots for attention vs. mean ablation. **Must be retained.**
7. **All `data/`, `data/splits/*.csv`, `data/features/`, `checkpoints/drugcell_crossattention/*`, `tests/*.py`, and active `.py` modules**: **Must be retained.**

---

## 6. Dependencies & Usage (`requirements.txt`)

| Package in `requirements.txt` | Used in Active Code? | Files Using It | Notes |
|---|---|---|---|
| `torch` | Yes | 30 files | Core deep learning framework |
| `rdkit==2025.09.4` | Yes | 12 files | Strictly version-pinned by `descriptor_schema.py` |
| `numpy` | Yes | 23 files | Tensor/array math & metrics |
| `pandas` | Yes | 12 files | CSV/Excel data ingestion & exports |
| `scipy` | Yes | 2 files (`metrics.py`, tests) | `pearsonr`, `spearmanr` |
| `openpyxl` | Yes | 1 file (`export_scenario_predictions.py`) | Excel `.xlsx` export (also used by `pandas.read_excel` for `.xlsx` DTI/Pathway stores) |
| `pyyaml` | Yes | 16 files | YAML configuration loading/writing |
| `tqdm` | Yes | 1 file (`train.py`) | Training/validation progress bars |
| `pytest` | Yes | 10 test files | Test runner |
| `scikit-learn` | **No** | 0 files | Unused in current codebase |
| `h5py` | **No** | 0 files | Unused in current codebase |
| `joblib` | **No** | 0 files | Unused (`pickle` / `numpy.savez` used instead) |
| `wandb` | **No** | 0 files | Unused (no `wandb` calls in `train.py` or other modules) |
| `matplotlib` *(missing from `requirements.txt`)* | Required in Phase 4 | Will be used in `analysis/category_visualization.py` | Needed for `category_comparison.png`; add to `requirements.txt` |

*(Note: Unused dependencies in `requirements.txt` are documented here; we should keep `requirements.txt` safe and add `matplotlib` for the new visualization module without breaking existing cluster installs.)*

---

## 7. Proposed Final Directory Structure

```text
cancercombo_candidate_c1/
├── README.md                             # Comprehensive end-to-end documentation & commands
├── CODEBASE_AUDIT.md                     # This Phase 1 audit report
├── CLEANUP_REPORT.md                     # Phase 2 cleanup report
├── CHANGELOG.md                          # Refactoring changelog
├── ablation_*.md                         # Ablation 8 & corrective audit reports
├── config.yaml / config.py               # Configuration
├── requirements.txt                      # Pinned dependencies (+ matplotlib)
├── cancercombo.py & blocks/              # Unchanged core model & neural blocks
├── dataset.py, preprocessor.py, ...      # Unchanged preprocessing, splits, training, eval, export
├── drug_classification/                  # NEW (Phase 3): verified 95-NSC mapping & pair categorization
│   ├── __init__.py
│   ├── drug_class_mapping.csv            # Verified NSC -> drug_name, drug_class, source, verification_status
│   ├── classify_drugs.py                 # Loader/validator against dataset NSCs
│   └── pair_category.py                  # Order-independent 6-category pair classifier
├── analysis/                             # NEW (Phase 4): category-wise evaluation & plotting
│   ├── __init__.py
│   ├── category_evaluation.py            # Reuses metrics.py & ModelEvaluator/SynergyPredictor/exports
│   └── category_visualization.py         # Generates category_comparison.png
├── results/
│   └── drug_category_analysis/           # NEW (Phase 4): category_metrics.csv, category_counts.csv,
│                                         #   category_predictions.csv, category_comparison.png
├── checkpoints/drugcell_crossattention/  # Scenario scalers & trained checkpoints
├── corrective_validation/                # Retained parity replay & smoke checkpoint (deduplicated)
├── pooling_validation/                   # Retained pooling config snapshots
├── data/                                 # Frozen datasets, embeddings, features, LFS splits
├── diagnostics/                          # Retained missing-modality diagnostics
├── docs/                                 # Retained historical docs
└── tests/                                # Existing 11 test modules + new category/eval tests
```
