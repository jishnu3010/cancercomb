# DoseWeave (CancerCombo) — Biophysically Constrained Multimodal Synergy Surface Prediction

**Active Package:** `cancercombo_candidate_c1` (`5,915,400` trainable parameters in default `attention` pooling mode; `5,783,304` in `mean` pooling ablation mode)

---

## 1. Project Overview

DoseWeave (`CancerCombo`) is a biophysically constrained multimodal deep learning framework for predicting full `4×4` drug-combination dose-response viability surfaces `(B, 4, 4)` in `(0, 100]`. It integrates four drug modalities (ECFP4 Morgan fingerprints, 200-D RDKit physicochemical descriptors, 2048-D drug-target interaction embeddings, and 16-D Reactome pathway embeddings) with 976-D NCI-60 cell-line landmark transcriptomics, conditions each drug on cell-line context via shared-key/value cross-attention, predicts eight bounded Hill parameters, and evaluates the surface through a differentiable bivariate Hill equation solver.

In addition to standard Scenario 1–3 evaluation, the repository includes a verified 95-NSC pharmacological drug-classification pipeline (`drug_classification/`) and a six-category evaluation and visualization suite (`analysis/`).

---

## 2. Research Objective

DoseWeave targets accurate, biophysically grounded dose-response surface prediction across the three DeepSynBa evaluation scenarios (`data/splits/`, `seed = 42`) and across six pharmacological drug-combination categories:
- **Scenario 1 (`scenario1_combination.csv`):** Unseen drug combinations (`60% / 20% / 20%` pair split: `150,893 / 50,244 / 50,545` matrices across `2,597 / 866 / 865` pairs and `60` cell lines).
- **Scenario 2 (`scenario2_cell.csv`):** Unseen cell lines (`36 / 12 / 12` disjoint cell-line split: `152,377 / 50,444 / 48,861` matrices).
- **Scenario 3 (`scenario3_drug_60_20_20.csv` — Primary Unseen-Drug Benchmark):** `95` normalized NSCs partitioned `60 / 20 / 20` (`T=57` Train, `V=19` Val, `S=19` Test; `91,194 / 67,966 / 92,522` matrices). Every validation combination (`T×V ∪ V×V`) contains at least one drug absent from `T`, and every test combination (`T×S ∪ V×S ∪ S×S`) contains at least one drug absent from `T ∪ V`.
- **Six-Category Stratification:** Evaluates trained checkpoints uniformly across `Chemotherapy–Chemotherapy`, `Chemotherapy–Targeted`, `Chemotherapy–Other`, `Targeted–Targeted`, `Targeted–Other`, and `Other–Other` combinations without retraining separate models.

---

## 3. Model Architecture

Defined in `cancercombo.py` (`CancerCombo`) and configured via `config.yaml` / `config.py`:

1. **Shared Multimodal Drug Encoder (`blocks/multimodal_drug_encoder.py`):**
   - Processes Drug A and Drug B identically through one shared `MultimodalDrugEncoder`.
   - **Chemistry Stream:** `MorganEncoder` (`1024 -> 256 -> 256`, `blocks/morgan_encoder.py`) and `DescriptorEncoder` (`200 -> 256 -> 256`, `blocks/descriptor_encoder.py`), pooled by `ChemistryAttentionPooling` (or `StreamMeanPooling` when `pooling_mode: mean`) into `C` `(B, 256)`.
   - **Biology Stream:** `DTIEncoder` (`2048 -> 1024 -> 512 -> 256`) and `PathwayEncoder` (`16 -> 256`), subjected to training-time modality dropout (`dti_modality_dropout: 0.20`, `pathway_modality_dropout: 0.20`, `both_biology_dropout: 0.10`) and masked pooling via `BiologyAttentionPooling` (or `StreamMeanPooling`) using `(m_DTI, m_Pathway)` into `H` `(B, 256)`.
   - **Chemistry-Anchored Gated Fusion:** `Z = C + g * W_B(H)` `(B, 256)`, collapsing cleanly to `Z = C` if both biological modalities are absent/dropped.
2. **Cell-Line Expression Encoder (`blocks/cell_encoder.py`):**
   - `CellLineEncoder` maps `976`-D ordered NCI-60 landmark gene expression to `300` learned cell-line latent tokens `(B, 300, 256)`.
3. **Drug–Cell Cross-Attention (`blocks/drug_cell_attention.py`):**
   - `DrugCellCrossAttention`: `4`-head Pre-LN cross-attention (`d_model=256`, `head_dim=64`, `d_ff=512`, `dropout=0.2`). `forward_pair(Z_A, Z_B, cell_emb)` computes `K, V` projections from `cell_emb` once and attends separately with `Z_A` and `Z_B` queries to emit `cond_a, cond_b` `(B, 256)`.
4. **Pair Concatenation & Progressive Hill Heads (`blocks/prediction_heads.py`):**
   - Concatenates `[cond_a; cond_b]` `(B, 512)` into `8` independent progressive MLPs (`512 -> 256 -> 128 -> 64 -> 1`, `prediction_head_emb_size: 256`) predicting bounded Hill parameters:
     - `e1, e2, e3` in `(0.0, 1.0)` (`e_min=0.0, e_max=1.0`)
     - `log_c1, log_c2` in `(ln(1e-6), ln(1e3))` (in µM log-space)
     - `h1, h2` in `(0.1, 10.0)`
     - `alpha` in `(1e-4, 100.0)` (bias-initialized near `1.0`)
5. **Differentiable Bivariate Hill Solver (`blocks/hill_equation.py`):**
   - `BivariateHillSolver(e0=100.0)` evaluates the log-sum-exp stabilized 2D Hill surface `(B, 4, 4)` in `(0, 100]` with exact zero-dose viability `Y(0, 0) = 100.0`.
6. **Training Objective (`losses.py`):**
   - `CancerComboLoss`: `MSE(Y_pred, Y_true) + 1.0 * MarginRankingLoss` over `256` sampled coordinate pairs in training (exhaustive pairs in evaluation).

---

## 4. Architecture Diagram

```text
Drug A (Morgan 1024-D, RDKit 200-D, DTI 2048-D, Pathway 16-D, m_DTI, m_Pathway)
  └─► Shared MultimodalDrugEncoder ──────────────────────────────────► Z_A (B, 256) ─┐
                                                                                      ├─► DrugCellCrossAttention (4 heads, shared K/V)
Drug B (Morgan 1024-D, RDKit 200-D, DTI 2048-D, Pathway 16-D, m_DTI, m_Pathway)       │      │
  └─► Shared MultimodalDrugEncoder ──────────────────────────────────► Z_B (B, 256) ─┤      ├─► cond_a (B, 256), cond_b (B, 256)
                                                                                      │      │
Cell Line GEX (976-D ordered NCI-60 genes)                                            │      ▼
  └─► CellLineEncoder ─► 300 learned latent cell tokens (B, 300, 256) ────────────────┘  [cond_a ; cond_b] (B, 512)
                                                                                             │
                                                                                             ▼
                                                                             8 Progressive MLPs (512 -> 256 -> 128 -> 64 -> 1)
                                                                               └─► (e1, e2, e3, log_c1, log_c2, h1, h2, alpha)
                                                                                             │
                                                                                             ▼
                                                                             BivariateHillSolver(e0=100.0) + (doses_a, doses_b)
                                                                                             │
                                                                                             ▼
                                                                               Viability Surface Y_pred (B, 4, 4) in (0, 100]
```

---

## 5. Project Directory Structure

```text
cancercombo_candidate_c1/
├── README.md                             # Authoritative end-to-end documentation (this file)
├── CODEBASE_AUDIT.md                     # Phase 1 codebase audit
├── CLEANUP_REPORT.md                     # Phase 2 cleanup report
├── CHANGELOG.md                          # Refactoring changelog
├── requirements.txt                      # Pinned Python dependencies (rdkit==2025.09.4)
├── config.yaml                           # Model & training configuration
├── config.py                             # Config dataclasses & scenario path resolution
│
├── cancercombo.py                        # Top-level CancerCombo model (5,915,400 params)
├── blocks/                               # Modular neural network blocks
│   ├── cell_encoder.py
│   ├── descriptor_encoder.py
│   ├── drug_cell_attention.py
│   ├── hill_equation.py
│   ├── morgan_encoder.py
│   ├── multimodal_drug_encoder.py
│   └── prediction_heads.py
│
├── dataset.py                            # DrugComboDataset, DescriptorScaler, data loaders
├── preprocessor.py                       # MolecularPreprocessor (ecfp4_implicit_h_lfc_uncharger_v2)
├── descriptor_schema.py                  # Pinned RDKit 2025.09.4 & 200-D descriptor SHA256 guard
├── gene_schema.py                        # Ordered 976-gene NCI-60 SHA256 guard
├── nsc_mapping.py                        # Authoritative NSC-to-SMILES & NSC-to-drug-name dicts
├── split_dataset.py                      # Deterministic Scenario 1, 2, 3 split generator
├── precompute_molecular_features.py      # Generic 1024-bit ECFP4 + 200-D descriptor builder
├── fit_descriptor_scaler.py              # TRAIN-only (split == 1) scaler CLI
│
├── train.py                              # Native PyTorch training loop
├── evaluate.py                           # Held-out evaluation & checkpoint provenance verification
├── predictor.py                          # Online single/batch SynergyPredictor
├── export_scenario_predictions.py        # Export predictions & Hill params to CSV/XLSX
├── main.py                               # Unified CLI wrapper (train / evaluate / predict)
├── losses.py                             # CancerComboLoss
├── metrics.py                            # Pooled, per-surface, Top-K, grouped metrics
├── helpers.py                            # Reproducibility seeds & thread control
├── logger.py                             # Logging setup
│
├── run_pooling_study.py                  # Paired attention vs. mean pooling experiment runner
├── verify_pooling_parity.py              # 95-drug feature & 32-surface parity verifier
├── verify_scenario3_split_comprehensive.py # Legacy 101-drug split verifier (historical)
│
├── drug_classification/                  # Verified 95-NSC drug class & 6-category pair mapping
│   ├── __init__.py
│   ├── drug_class_mapping.csv            # nsc_id,drug_name,drug_class,source,verification_status
│   ├── classify_drugs.py
│   └── pair_category.py
│
├── analysis/                             # Six-category evaluation & comparison plots
│   ├── __init__.py
│   ├── category_evaluation.py
│   └── category_visualization.py
│
├── results/
│   └── drug_category_analysis/           # Generated category_metrics.csv, category_counts.csv,
│                                         # category_predictions.csv, category_comparison.png
├── checkpoints/drugcell_crossattention/  # Scenario scalers (descriptor_scaler_s{1,2,3}.npz) & ckpts
├── corrective_validation/                # RDKit 2025.09.4 parity replay & original_smoke ckpt
├── pooling_validation/                   # Prepared attention/mean YAML snapshots
├── data/                                 # Raw ZIP, DTI/Pathway XLSX, GEX CSV, ECFP4 store, LFS splits
├── diagnostics/                          # Historical 101-drug missing-modality audit CSVs
├── docs/                                 # Historical architecture/preprocessing docs
└── tests/                                # 12 pytest test modules (71 tests total)
```

---

## 6. Dataset Description

All frozen inputs live under `data/` (relative to `cancercombo_candidate_c1/`):

| Artifact | Contents & Provenance | Observed Counts / Dimensions |
|---|---|---|
| `data/DrugCombination_with_NSC_ID.zip` | Raw NCI-ALMANAC drug-combination screen (`DrugCombination_with_NSC_ID.csv`) | Source archive (`50.67 MB`); contains dose-response screens with NSC IDs, SMILES, cell suffixes, doses, viability |
| `data/splits/scenario1_combination.csv` | Git LFS deterministic combination-wise split (`seed=42`) | `251,682` matrices (`150,893` train / `50,244` val / `50,545` test), `95` NSCs, `4,328` pairs, `60` cells |
| `data/splits/scenario2_cell.csv` | Git LFS deterministic cell-wise split (`seed=42`) | `251,682` matrices (`152,377` train / `50,444` val / `48,861` test), `36 / 12 / 12` disjoint cells |
| `data/splits/scenario3_drug_60_20_20.csv` | Git LFS deterministic drug-wise split (`seed=42`) | `251,682` matrices (`91,194` train / `67,966` val / `92,522` test), `T=57 / V=19 / S=19` NSCs |
| `data/drug_target_embeddings_2048.xlsx` | Externally supplied 2048-D ConPLex DTI embeddings | `104` rows × `2,050` columns; covers `95 / 95` active split NSCs |
| `data/drug_pathway_embeddings.xlsx` | Externally supplied 16-D Reactome pathway embeddings | `100` rows × `18` columns; covers `95 / 95` active split NSCs |
| `data/features/NCI-60_landmark_gex.csv` | Externally supplied 976-D NCI-60 landmark gene expression | `976` ordered genes × `60` cell-line columns (`MDA-MB-468 -> MDA_N` alias; `SF_539` `NaN`s -> `0.0`) |
| `data/features/nci60_landmark_genes_976.txt` | Authoritative 976-gene order manifest (gitignored) | `976` gene symbols (`SHA256 = 86760020d1524a91f6f896b248539179018a37407e7079dc497860af342ac33a`) |
| `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}` | Precomputed unscaled molecular feature store | `95` active drugs: `1024`-bit ECFP4 (`radius=2`) + raw `200`-D RDKit descriptors |

---

## 7. Drug Classification Methodology

Implemented in `drug_classification/classify_drugs.py` and `drug_classification/drug_class_mapping.csv`:
- **Verified 95-NSC Inventory:** Every normalized NSC ID in the active `data/splits/*.csv` files (`95` drugs total) is mapped with exact columns `nsc_id,drug_name,drug_class,source,verification_status`.
- **Three Pharmacological Classes:**
  1. **`Chemotherapy` (56 drugs):** Conventional cytotoxic agents — alkylating agents, platinum complexes, antimetabolites (antifolates, purine/pyrimidine nucleoside analogs, hypomethylating nucleoside analogs), anthracyclines, topoisomerase I/II inhibitors, vinca alkaloids, taxanes, epothilones, cytotoxic antitumor antibiotics, hydroxyurea, mitotane, and estramustine.
  2. **`Targeted` (19 drugs):** Molecularly targeted small-molecule inhibitors — tyrosine kinase inhibitors (EGFR, BCR-ABL, VEGFR/PDGFR, ALK/MET/ROS1, JAK1/2), mTOR inhibitors (sirolimus, everolimus), proteasome inhibitor (bortezomib), HDAC inhibitors (vorinostat, romidepsin), and Hedgehog/SMO inhibitor (vismodegib).
  3. **`Other` (20 drugs):** Hormonal/endocrine therapies (SERMs, SERDs, aromatase inhibitors, progestin, CYP17A1 inhibitor), immunomodulators (IMiDs thalidomide/lenalidomide, TLR7/8 agonist imiquimod), differentiation retinoid (tretinoin), photodynamic/PUVA photosensitizers, cytoprotective/supportive agents, bisphosphonate (zoledronic acid), COX-2 NSAID (celecoxib), and repurposed aminoacridine (quinacrine).
- **Strict Non-Fallback Safety:** Unknown NSC IDs, missing `drug_class` values, or rows where `verification_status != "verified"` return `"Unverified"` and are **never** silently assigned to `"Other"`. Duplicate normalized NSC IDs or invalid class labels raise `ValueError`.
- **Reference Sources:** Every entry cites its pharmacological verification source (`NCI Drug Dictionary`, `NCI SEER*Rx`, `FDA Label`, `DrugBank`, `PubChem`).

---

## 8. Six Drug-Combination Categories

Implemented in `drug_classification/pair_category.py` (`classify_drug_pair`, `classify_drug_pair_from_classes`):
- Pair categorization is **strictly order-independent** (`Chemotherapy + Targeted` and `Targeted + Chemotherapy` both yield `Chemotherapy–Targeted`).
- Any pair containing an unknown or unverified drug produces **`Unclassified`**.
- **Active Dataset Counts (`251,682` total surfaces; `0` Unclassified):**

| # | Category | Total Surfaces (All Splits) | Scenario 1 Test | Scenario 2 Test | Scenario 3 Test |
|---|---|---:|---:|---:|---:|
| 1 | `Chemotherapy–Chemotherapy` | 85,004 | 16,877 | 16,448 | 33,817 |
| 2 | `Chemotherapy–Targeted` | 60,392 | 11,468 | 11,722 | 18,401 |
| 3 | `Chemotherapy–Other` | 63,271 | 13,157 | 12,295 | 26,169 |
| 4 | `Targeted–Targeted` | 10,033 | 2,118 | 1,959 | 2,074 |
| 5 | `Targeted–Other` | 22,093 | 4,918 | 4,300 | 7,258 |
| 6 | `Other–Other` | 10,889 | 2,007 | 2,137 | 4,803 |
| — | `Unclassified` | 0 | 0 | 0 | 0 |
| **Total** | **All Categories** | **251,682** | **50,545** | **48,861** | **92,522** |

---

## 9. Prerequisites

- **OS:** Linux (NVIDIA DGX recommended for full training) or Windows 10/11 (PowerShell 5.1+ for development, verification, and CPU evaluation).
- **Python:** Python `3.10+` (verified on CPython `3.14.7` on Windows; DGX tested with Python `3.10–3.13`).
- **Git & Git LFS:** Required to pull `data/splits/*.csv` (`123.7 MB` each).
- **Hardware:**
  - Full 500-epoch training (`train.py`, `run_pooling_study.py`): NVIDIA GPU with CUDA (`>= 16 GB` VRAM recommended, `>= 50 GB` free disk).
  - Data verification, feature/scaler generation, unit tests, visualization, and small/smoke evaluation: CPU sufficient.
- **Exact RDKit Pin:** `rdkit==2025.09.4` is **strictly enforced** at runtime by `descriptor_schema.py` to prevent descriptor drift (`BertzCT` / `NumHAcceptors`).

---

## 10. Python Environment Setup

All commands below assume your working directory is `doseweave_bio/cancercombo_candidate_c1/`.

### Linux / DGX (Bash)

```bash
cd /path/to/doseweave_bio/cancercombo_candidate_c1
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```
- **Purpose:** Pull Git LFS split CSVs and create an isolated virtual environment.
- **Inputs:** `.gitattributes`, `data/splits/*.csv` LFS pointers.
- **Outputs:** Activated `.venv/` environment and materialized `data/splits/*.csv` files.
- **Compute:** CPU.

### Windows PowerShell

```powershell
Set-Location C:\path\to\doseweave_bio\cancercombo_candidate_c1
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
- *(If reusing preinstalled system packages on Windows as in the corrective validation environment, `python -m venv --system-site-packages .venv` may be used before installing pinned `rdkit==2025.09.4`.)*

---

## 11. GPU and CUDA Verification

### Linux / DGX (Bash)

```bash
nvidia-smi
python -c "import torch; print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available(), 'device_count:', torch.cuda.device_count(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### Windows PowerShell

```powershell
python -c "import torch; print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available(), 'device_count:', torch.cuda.device_count())"
```
- **Purpose:** Verify PyTorch version and whether CUDA GPU acceleration is available before launching training.
- **Dependencies:** `torch`.

---

## 12. Dependency Installation

### Linux / DGX (Bash — CUDA PyTorch first, then requirements)

```bash
# Install PyTorch matching your DGX CUDA driver from https://pytorch.org/get-started/locally/
# Example (adjust cu124 to match your cluster CUDA driver):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import rdkit, torch, matplotlib; assert rdkit.__version__ == '2025.09.4'; print('OK:', rdkit.__version__, torch.__version__, matplotlib.__version__)"
```

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import rdkit, torch, matplotlib; assert rdkit.__version__ == '2025.09.4'; print('OK:', rdkit.__version__, torch.__version__, matplotlib.__version__)"
```
- **Inputs:** `requirements.txt` (`torch`, `rdkit==2025.09.4`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `h5py`, `joblib`, `openpyxl`, `wandb`, `pyyaml`, `tqdm`, `pytest`, `matplotlib`).
- **Compute:** CPU.

---

## 13. Dataset Preparation

Verify that all required raw/external data files are present under `data/` (working directory: `cancercombo_candidate_c1/`):
- `data/DrugCombination_with_NSC_ID.zip`
- `data/drug_target_embeddings_2048.xlsx`
- `data/drug_pathway_embeddings.xlsx`
- `data/features/NCI-60_landmark_gex.csv`
- `data/features/nci60_landmark_genes_976.txt`
- `data/splits/scenario1_combination.csv`, `data/splits/scenario2_cell.csv`, `data/splits/scenario3_drug_60_20_20.csv`

*(DTI, Pathway, and GEX files are externally supplied frozen inputs and do not have in-repo generation scripts.)*

---

## 14. Dataset Verification

### Linux / DGX (Bash) & Windows PowerShell

```bash
python -c "
import pandas as pd
from gene_schema import validate_gene_order
from dataset import load_nci60_gex, load_dti_embeddings, load_pathway_embeddings
gex = load_nci60_gex('data/features/NCI-60_landmark_gex.csv')
dti = load_dti_embeddings('data/drug_target_embeddings_2048.xlsx')
pw = load_pathway_embeddings('data/drug_pathway_embeddings.xlsx')
for name in ('scenario1_combination.csv', 'scenario2_cell.csv', 'scenario3_drug_60_20_20.csv'):
    df = pd.read_csv(f'data/splits/{name}', usecols=['nsc_a', 'nsc_b', 'cell_line_name', 'split'])
    nscs = set(df['nsc_a'].astype(str)) | set(df['nsc_b'].astype(str))
    print(name, 'rows=', len(df), 'nscs=', len(nscs), 'cells=', df['cell_line_name'].nunique())
print('GEX cells:', len(gex), 'DTI keys:', len(dti), 'Pathway keys:', len(pw))
"
```
- **Purpose:** Verify split integrity, 95 NSC count, 60 cell lines, 976-gene order SHA256, and DTI/Pathway stores.
- **Inputs:** `data/features/NCI-60_landmark_gex.csv`, `data/features/nci60_landmark_genes_976.txt`, `data/drug_target_embeddings_2048.xlsx`, `data/drug_pathway_embeddings.xlsx`, `data/splits/*.csv`.
- **Compute:** CPU. Dependencies: `pandas`, `torch`, `openpyxl`.

---

## 15. Scenario 1, 2 and 3 Split Generation

Pre-generated deterministic splits (`seed = 42`) are already stored via Git LFS in `data/splits/`. To regenerate them into an isolated output directory (e.g., `data/splits_regenerated/`) without overwriting LFS files:

```bash
python split_dataset.py --input_csv data/DrugCombination_with_NSC_ID.zip --output_dir data/splits_regenerated --seed 42
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **What it does:** Parses `DrugCombination_with_NSC_ID.zip`, resolves `MDA-MB-468 -> MDA_N`, and writes deterministic Scenario 1, 2, and 3 splits. *(Note: the committed 95-drug LFS splits in `data/splits/` exclude the 6 drugs missing DTI or pathway embeddings.)*
- **Key `argparse` options (`split_dataset.py`):** `--input_csv`, `--output_dir`, `--seed` (default `42`), `--drug1_col`, `--drug2_col`, `--cell_col`.
- **Inputs:** `data/DrugCombination_with_NSC_ID.zip`, `data/features/NCI-60_landmark_gex.csv`.
- **Expected outputs:** `scenario1_combination.csv`, `scenario2_cell.csv`, `scenario3_drug_60_20_20.csv` in `--output_dir`.
- **Compute:** CPU. Dependencies: `pandas`, `numpy`.

---

## 16. Molecular Feature Generation

The precomputed 95-drug store already exists at `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}`. To regenerate it from the source archive:

```bash
python precompute_molecular_features.py \
    --mode features \
    --input_csv data/DrugCombination_with_NSC_ID.zip \
    --output_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt \
    --morgan_bits 1024 \
    --morgan_radius 2 \
    --n_descriptors 200 \
    --audit_csv molecular_standardization_audit.csv
```

Windows PowerShell single-line equivalent:
```powershell
python precompute_molecular_features.py --mode features --input_csv data/DrugCombination_with_NSC_ID.zip --output_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --morgan_bits 1024 --morgan_radius 2 --n_descriptors 200 --audit_csv molecular_standardization_audit.csv
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **What it does:** Standardizes SMILES (`ecfp4_implicit_h_lfc_uncharger_v2`), computes `1024`-bit ECFP4 fingerprints (`radius=2`, implicit H) and raw `200`-D RDKit descriptors, verifies zero collisions, and logs standardization results.
- **Key `argparse` options:** `--mode {features,fit_scaler,all}`, `--input_csv`, `--output_file`, `--morgan_bits`, `--morgan_radius`, `--n_descriptors`, `--audit_csv`.
- **Inputs:** `data/DrugCombination_with_NSC_ID.zip`.
- **Expected outputs:** `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}`, `molecular_standardization_audit.csv`.
- **Compute:** CPU. Dependencies: `rdkit==2025.09.4`, `torch`, `pandas`, `numpy`.

---

## 17. Descriptor Scaler Generation

Fit TRAIN-only (`split == 1`) `DescriptorScaler` artifacts (200-D descriptors + 16-D pathway embeddings) for Scenarios 1, 2, and 3:

```bash
python fit_descriptor_scaler.py --scenario 1 --split_csv data/splits/scenario1_combination.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 2 --split_csv data/splits/scenario2_cell.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 3 --split_csv data/splits/scenario3_drug_60_20_20.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **What it does:** Fits median imputation and z-score statistics strictly on `split == 1` NSCs, preventing validation/test leakage.
- **Key `argparse` options (`fit_descriptor_scaler.py`):** `--scenario {1,2,3}`, `--split_csv`, `--feature_file`, `--checkpoint_dir`, `--scaler_output`, `--pathway_file`.
- **Inputs:** Split CSV, feature `.pt`, `data/drug_pathway_embeddings.xlsx`, `config.yaml`.
- **Expected outputs:** `checkpoints/drugcell_crossattention/descriptor_scaler_s{1,2,3}.npz`, `descriptor_scaler.pkl`, `preprocessing_config.json`.
- **Compute:** CPU. Dependencies: `numpy`, `pandas`, `torch`, `openpyxl`.

---

## 18. Preprocessing Verification

Verify exact 95-drug feature-store parity and 32-surface cached-vs-online prediction parity against the Scenario 1 smoke checkpoint:

```bash
python verify_pooling_parity.py --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt --output parity_replay_check
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **What it does:** Recomputes all 95 drugs' ECFP4 bits and 200-D descriptors under `rdkit==2025.09.4`, verifies `0` mismatches against cached features and all 3 scenario scalers, and verifies exact `0.0` input/output difference between `DrugComboDataset` and `SynergyPredictor`.
- **Inputs:** `--checkpoint`, `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt`, `data/splits/*.csv`, `checkpoints/drugcell_crossattention/descriptor_scaler_s{1,2,3}.npz`.
- **Expected outputs (in `--output` fresh directory):** `summary.json`, `drugs.csv`, `descriptors.csv`.
- **Compute:** CPU. Dependencies: `rdkit==2025.09.4`, `torch`, `pandas`, `numpy`.

---

## 19. Model Training

All training uses `train.py` (or `main.py --mode train` or `run_pooling_study.py`). Hyperparameters in `config.yaml`: `AdamW(lr=1e-4, weight_decay=1e-5)`, `batch_size=128`, `epochs=500`, `ReduceLROnPlateau(val_rmse, factor=0.5, patience=10)`, `EarlyStopping(val_rmse, patience=40)`, `seed=42`.

> **Important:** `config.yaml` writes checkpoints to `checkpoints/drugcell_crossattention/cancercombo_best.ckpt`. Always copy/rename `checkpoints/drugcell_crossattention/` (or use a scenario-specific `config.yaml` with distinct `training.checkpoint_dir`) before training another scenario so checkpoints and `preprocessing_config.json` do not overwrite each other.

### Scenario 1 Training
- **Linux / DGX (Bash):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 1 --seed 42
  ```
- **Windows PowerShell:**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="0"; python train.py --config config.yaml --scenario 1 --seed 42
  ```

### Scenario 2 Training
- **Linux / DGX (Bash):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 2 --seed 42
  ```
- **Windows PowerShell:**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="0"; python train.py --config config.yaml --scenario 2 --seed 42
  ```

### Scenario 3 Training
- **Linux / DGX (Bash):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3 --seed 42
  ```
- **Windows PowerShell:**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="0"; python train.py --config config.yaml --scenario 3 --seed 42
  ```

### Optional: Paired Attention vs. Mean Pooling Study (`run_pooling_study.py`)
Isolates each `(mode, scenario, seed)` run into its own `<output-root>/<variant>/scenario<N>/seed<S>/` directory:
```bash
python run_pooling_study.py --mode attention --scenario 3 --seed 42 --output-root experiments
python run_pooling_study.py --mode mean --scenario 3 --seed 42 --output-root experiments
```
- **Key `argparse` options (`train.py`):** `--config`, `--epochs`, `--max_samples`, `--scenario`, `--resume`, `--seed`.
- **Inputs:** `config.yaml`, `data/splits/*.csv`, `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt`, `data/drug_target_embeddings_2048.xlsx`, `data/drug_pathway_embeddings.xlsx`, `data/features/NCI-60_landmark_gex.csv`.
- **Expected outputs:** `cancercombo_best.ckpt`, periodic/top-k checkpoints, `descriptor_scaler_s{scenario}.npz`, `descriptor_scaler.pkl`, `preprocessing_config.json` inside `training.checkpoint_dir`.
- **Compute:** **GPU strongly recommended** (full 500-epoch training was not executed on this CPU-only Windows host).

---

## 20. Checkpoint Management

- **Best checkpoint:** `<checkpoint_dir>/cancercombo_best.ckpt` (selected by minimum `val_rmse`).
- **Resume training:**
  ```bash
  python train.py --config config.yaml --scenario 3 --resume checkpoints/drugcell_crossattention/cancercombo_best.ckpt
  ```
- **Strict provenance checks:** Every checkpoint stores `scenario`, `split_id`, `split_sha256`, `train_nsc_hash`, `config_hash`, `molecular_feature_store_hash`, `descriptor_scaler_hash`, `dti_feature_store_hash`, `pathway_feature_store_hash`, `gex_feature_store_hash`, `model_arch_id`, `code_revision`, `e_min`, `e_max`, `preprocessing_policy_version`, and `feature_schema_version`.
- **Scaler pairing:** Evaluation, export, and six-category evaluation automatically resolve `descriptor_scaler_s{scenario}.npz` **next to the requested checkpoint** (`os.path.dirname(checkpoint_path)`).
- **Smoke checkpoint on disk:** `corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt` (paired with `corrective_validation/original_smoke/config.yaml`, Scenario 1, seed 42, epoch 1). No full DGX checkpoints are stored in `checkpoints/drugcell_crossattention/`.

---

## 21. Model Evaluation

Evaluate any trained checkpoint on Validation (`split == 2`) and Held-Out Test (`split == 3`) sets:

```bash
python evaluate.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3
```

To verify on the included Scenario 1 smoke checkpoint:
```bash
python evaluate.py --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt --config corrective_validation/original_smoke/config.yaml --scenario 1
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **Key `argparse` options (`evaluate.py`):** `--checkpoint`, `--config`, `--scenario`, `--allow_legacy_checkpoint`.
- **Metrics reported:** `MSE`, `RMSE`, `MAE`, `R2`, `PEARSON`, `SPEARMAN`, `TOP_K_PRECISION`, `TOP_K_RECALL`, `TOP_K_HIT_RATE`, per-surface summaries, and grouped drug-pair / cell-line summaries.
- **Compute:** GPU recommended for full splits; CPU works (~2 min for 50,545 surfaces).

---

## 22. Prediction Export & Single-Pair CLI Inference

### Export Surface Predictions to CSV and Excel
```bash
python export_scenario_predictions.py \
    --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
    --config config.yaml \
    --scenario 3 \
    --split_type test \
    --output_excel scenario3_test_predictions.xlsx \
    --output_csv scenario3_test_predictions.csv
```
- **Key `argparse` options:** `--checkpoint`, `--config`, `--scenario {1,2,3}`, `--split_type {test,val,train,all}`, `--output_excel`, `--output_csv`, `--batch_size`, `--max_samples`, `--allow_legacy_checkpoint`.
- **Outputs:** `.csv` and `.xlsx` containing `Drug1_NSC`, `Drug2_NSC`, SMILES, `Cell_Line`, mean viability, RMSE, 8 Hill parameters (`e1..alpha`, `IC50_uM`), and all 16 predicted/observed well values (`Pred_V_d1_*`, `True_V_d1_*`).

### Single Drug-Pair CLI Inference (`main.py`)
An explicit `--cell_line` is required:
```bash
python main.py \
    --mode predict \
    --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt \
    --config corrective_validation/original_smoke/config.yaml \
    --cell_line MCF7 \
    --nsc_a 740 \
    --nsc_b 715055
```
- **Key `argparse` options (`main.py`):** `--mode {train,evaluate,predict}`, `--checkpoint`, `--config`, `--scenario`, `--scaler`, `--cell_line` (required in `predict`), `--nsc_a`, `--nsc_b`, `--drug_name_a`, `--drug_name_b`.

---

## 23. Drug Classification Generation & Validation

Validate the 95-NSC classification mapping against any split CSV and optionally export per-class drug counts:

```bash
python -m drug_classification.classify_drugs \
    --mapping_csv drug_classification/drug_class_mapping.csv \
    --split_csv data/splits/scenario3_drug_60_20_20.csv \
    --output_summary_csv results/drug_category_analysis/drug_class_summary.csv
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **What it does:** Loads `drug_classification/drug_class_mapping.csv`, validates schema/duplicates/valid classes, confirms coverage of all 95 active dataset NSCs, and prints per-class counts (`Chemotherapy`: 56, `Targeted`: 19, `Other`: 20, `Unverified`: 0).
- **Compute:** CPU (`< 2 s`). Dependencies: `pandas`.

---

## 24. Six-Category Evaluation

Evaluate a single trained checkpoint across all six drug-combination categories on a held-out split without modifying or retraining the model:

### Option A — Direct Checkpoint Evaluation
```bash
python -m analysis.category_evaluation \
    --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt \
    --config corrective_validation/original_smoke/config.yaml \
    --scenario 1 \
    --split_type test \
    --output_dir results/drug_category_analysis
```
*(For a full Scenario 3 checkpoint trained with `config.yaml`, pass `--checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3 --split_type test`.)*

### Option B — From Pre-Exported Predictions CSV
```bash
python -m analysis.category_evaluation \
    --predictions_csv scenario3_test_predictions.csv \
    --output_dir results/drug_category_analysis
```
- **Key `argparse` options (`analysis.category_evaluation`):** `--checkpoint`, `--config`, `--scenario {1,2,3}`, `--split_type {test,val,train,all}`, `--mapping_csv`, `--output_dir`, `--batch_size`, `--max_samples`, `--min_surfaces` (default `5`), `--top_k_ratio` (default `0.1`), `--allow_legacy_checkpoint`, `--predictions_csv`.
- **Outputs written to `--output_dir`:**
  - `category_metrics.csv`
  - `category_counts.csv`
  - `category_predictions.csv`
  - `category_comparison.png`
- **Safeguards:** Enforces `verify_records_alignment`, withholds metrics (`NaN`) for empty (`0` surfaces) or insufficient (`< min_surfaces`) categories, and records statistical limitations in `statistical_note`.

---

## 25. Visualization Generation

Regenerate `category_comparison.png` directly from `category_metrics.csv` and `category_counts.csv`:

```bash
python -m analysis.category_visualization \
    --metrics_csv results/drug_category_analysis/category_metrics.csv \
    --counts_csv results/drug_category_analysis/category_counts.csv \
    --output_png results/drug_category_analysis/category_comparison.png \
    --title "DoseWeave Six-Category Evaluation"
```
- **Working directory:** `cancercombo_candidate_c1/`.
- **Compute:** CPU. Dependencies: `matplotlib`, `pandas`, `numpy`.

---

## 26. Testing

Run the full automated test suite (`71` tests across `12` test modules, covering core model, preprocessing, scalers, attention, training protocol, checkpoint integrity, drug classification, six-category metrics, and visualization):

```bash
python -m pytest -v tests
```

Run focused six-category tests only:
```bash
python -m pytest -v tests/test_drug_category_analysis.py
```

*(Note on Windows ACLs: if `pytest` raises `WinError 5` on the default temp directory, add `--basetemp .pytest_tmp`.)*

---

## 27. Output Files and Their Locations

| Artifact | Location | Producer |
|---|---|---|
| Scenario splits (`seed=42`) | `data/splits/scenario{1,2,3}_*.csv` | `split_dataset.py` (Git LFS) |
| Raw molecular feature store | `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}` | `precompute_molecular_features.py` |
| Molecular standardization audit | `molecular_standardization_audit.csv` | `precompute_molecular_features.py` |
| Scenario scalers & config sidecar | `checkpoints/drugcell_crossattention/descriptor_scaler_s{1,2,3}.npz`, `descriptor_scaler.pkl`, `preprocessing_config.json` | `fit_descriptor_scaler.py` / `train.py` |
| Trained best checkpoint | `<checkpoint_dir>/cancercombo_best.ckpt` | `train.py` |
| Exported surface predictions | `<output_csv>` / `<output_excel>` | `export_scenario_predictions.py` |
| Verified 95-NSC mapping | `drug_classification/drug_class_mapping.csv` | Curated & validated via `drug_classification.classify_drugs` |
| Six-category metrics summary | `results/drug_category_analysis/category_metrics.csv` | `analysis.category_evaluation` |
| Six-category sample counts | `results/drug_category_analysis/category_counts.csv` | `analysis.category_evaluation` |
| Six-category aligned predictions | `results/drug_category_analysis/category_predictions.csv` | `analysis.category_evaluation` |
| Six-category comparison figure | `results/drug_category_analysis/category_comparison.png` | `analysis.category_visualization` |
| Audit & cleanup reports | `CODEBASE_AUDIT.md`, `CLEANUP_REPORT.md` | Repository audits |

---

## 28. Troubleshooting

1. **`RuntimeError: RDKit version mismatch: expected 2025.09.4, found ...`**
   - Install the exact pinned version inside an isolated `.venv`: `pip install rdkit==2025.09.4`.
2. **`WinError 5` / Access Denied in `pytest` on Windows**
   - Pass a local temp root: `python -m pytest -v tests --basetemp .pytest_tmp` (and remove `.pytest_tmp` afterward).
3. **`FileNotFoundError` or LFS pointer text (`version https://git-lfs.github.com/spec/v1`) in `data/splits/*.csv`**
   - Run `git lfs install` and `git lfs pull` inside `cancercombo_candidate_c1/`.
4. **`ValueError: Incompatible checkpoint provenance...` during evaluation/export**
   - Ensure `--config` matches the training config (e.g., `corrective_validation/original_smoke/config.yaml` for `pooling_mode: mean`) and that `descriptor_scaler_s{scenario}.npz` sits in the same directory as the checkpoint. Legacy checkpoints without provenance require `--allow_legacy_checkpoint`.
5. **Running `run_pooling_study.py` fails with `FileExistsError`**
   - `run_pooling_study.py` intentionally refuses to overwrite an existing run folder; supply a fresh `--output-root`.

---

## 29. Reproducibility

- **Deterministic Seeding:** `train.py` fixes Python, NumPy, PyTorch, `DataLoader` (`seed + 2000`), and `CancerComboLoss` ranking (`seed + 1000`) RNG streams with `cudnn_deterministic: true` (`config.yaml`).
- **Single-Thread BLAS/OMP:** Entry scripts enforce single-thread OpenBLAS/MKL/OMP (`helpers.enforce_single_thread()`) for deterministic CPU execution.
- **Anti-Leakage Isolation:** `DescriptorScaler` (both 200-D RDKit descriptors and 16-D Reactome pathways) is fitted strictly on `split == 1` training NSCs and bound via `train_nsc_hash`.
- **Execution Honesty Note:** On the local Windows workstation (`CPU-only PyTorch 2.14.0+cpu`, `rdkit 2025.09.4` in `.venv`), all `71` tests, 95-NSC dataset verification, and full Scenario 1 held-out six-category evaluation (`50,545` surfaces using the existing 1-epoch smoke checkpoint `corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt`) were executed and verified. Full 500-epoch GPU training for Scenarios 1–3 requires a CUDA-enabled Linux/DGX host and was not run on the CPU-only Windows host.

---

## 30. Complete End-to-End Execution Commands

Execute sequentially from `doseweave_bio/cancercombo_candidate_c1/`:

### Linux / DGX (Bash)

```bash
# 0. Enter repo and materialize Git LFS splits
cd /path/to/doseweave_bio/cancercombo_candidate_c1
git lfs pull

# 1. Create virtual environment and install CUDA PyTorch + pinned dependencies
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. Verify GPU/CUDA and pinned RDKit 2025.09.4
nvidia-smi
python -c "import torch, rdkit, matplotlib; assert rdkit.__version__ == '2025.09.4'; assert torch.cuda.is_available(); print(rdkit.__version__, torch.__version__, torch.cuda.get_device_name(0))"

# 3. Verify dataset files, 95-NSC drug classification, and automated test suite
python -m drug_classification.classify_drugs --split_csv data/splits/scenario3_drug_60_20_20.csv
python -m pytest -v tests

# 4. (Optional if regenerating from raw archive) Regenerate molecular features & TRAIN-only scalers
python precompute_molecular_features.py --mode features --input_csv data/DrugCombination_with_NSC_ID.zip --output_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --morgan_bits 1024 --morgan_radius 2 --n_descriptors 200 --audit_csv molecular_standardization_audit.csv
python fit_descriptor_scaler.py --scenario 1 --split_csv data/splits/scenario1_combination.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 2 --split_csv data/splits/scenario2_cell.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 3 --split_csv data/splits/scenario3_drug_60_20_20.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx

# 5. Train Scenario 3 model on GPU (repeat with archived checkpoint_dir for Scenarios 1 & 2)
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3 --seed 42

# 6. Standard held-out evaluation and prediction export
CUDA_VISIBLE_DEVICES=0 python evaluate.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3
CUDA_VISIBLE_DEVICES=0 python export_scenario_predictions.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3 --split_type test --output_excel scenario3_test_predictions.xlsx --output_csv scenario3_test_predictions.csv

# 7. Six-category drug-combination evaluation and visualization
CUDA_VISIBLE_DEVICES=0 python -m analysis.category_evaluation --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3 --split_type test --output_dir results/drug_category_analysis
python -m analysis.category_visualization --metrics_csv results/drug_category_analysis/category_metrics.csv --counts_csv results/drug_category_analysis/category_counts.csv --output_png results/drug_category_analysis/category_comparison.png

# 8. Single-pair CLI inference
python main.py --mode predict --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --cell_line MCF7 --nsc_a 740 --nsc_b 715055
```

### Windows PowerShell (Verification, Smoke Evaluation & Six-Category Analysis)

```powershell
Set-Location C:\path\to\doseweave_bio\cancercombo_candidate_c1
.\.venv\Scripts\Activate.ps1

# 1. Verify pinned dependencies, 95-NSC classification, and full 71-test suite
python -c "import torch, rdkit, matplotlib; assert rdkit.__version__ == '2025.09.4'; print(rdkit.__version__, torch.__version__, matplotlib.__version__)"
python -m drug_classification.classify_drugs --split_csv data/splits/scenario3_drug_60_20_20.csv
python -m pytest -v tests

# 2. Evaluate the included Scenario 1 smoke checkpoint (standard + six-category + plot)
python evaluate.py --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt --config corrective_validation/original_smoke/config.yaml --scenario 1
python -m analysis.category_evaluation --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt --config corrective_validation/original_smoke/config.yaml --scenario 1 --split_type test --output_dir results/drug_category_analysis
python -m analysis.category_visualization --metrics_csv results/drug_category_analysis/category_metrics.csv --counts_csv results/drug_category_analysis/category_counts.csv --output_png results/drug_category_analysis/category_comparison.png

# 3. Single-pair CLI inference on MCF7
python main.py --mode predict --checkpoint corrective_validation/original_smoke/checkpoints/cancercombo_best.ckpt --config corrective_validation/original_smoke/config.yaml --cell_line MCF7 --nsc_a 740 --nsc_b 715055
```
