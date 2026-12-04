# CancerCombo — Complete End-to-End DGX Training Runbook

**Working Directory:** `cancercombo_candidate_c1/`  
**Active Configuration:** `config.yaml` (`5,915,400` parameters)

> **Execution Note:** All Python CLI scripts and arguments below are verified against the active source code (`--help` / `argparse`). Linux/CUDA shell commands (`nvidia-smi`, `python3 -m venv`, `CUDA_VISIBLE_DEVICES`) are statically verified for NVIDIA DGX environments.

---

## Stage 1: DGX Environment Setup

1. **Navigate to the project root on DGX:**
   ```bash
   cd /path/to/cancercombo_candidate_c1
   ```
2. **Verify host Python, GPU visibility, and storage (`>= 50 GB` recommended):**
   ```bash
   python3 --version          # Python 3.10+ (tested locally on Python 3.13.2)
   nvidia-smi                 # Verify NVIDIA driver and GPU visibility
   df -h .                    # Verify free disk space
   ```
3. **Create and activate a dedicated virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   ```
4. **Install PyTorch (compatible with your DGX CUDA driver) and project dependencies:**
   - First install a CUDA-enabled `torch` wheel matching your DGX CUDA runtime (from [pytorch.org](https://pytorch.org/get-started/locally/)), then install `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `requirements.txt` pins `rdkit==2025.09.4` alongside `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `h5py`, `joblib`, `openpyxl`, `wandb`, `pyyaml`, `tqdm`, and `pytest`.)*
5. **Verify PyTorch, CUDA, GPU visibility, and RDKit:**
   ```bash
   python -c "import torch, rdkit; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count(), 'rdkit:', rdkit.__version__)"
   ```
6. **Optional environment variables:**
   - `CUDA_VISIBLE_DEVICES=0` to pin a single DGX GPU.
   - `WANDB_MODE=disabled` (or `offline`) if Weights & Biases network sync is disabled on the cluster.

---

## Stage 2: Raw Dataset & External File Verification

Verify the frozen inputs in `data/` before running any pipeline stage:

| Artifact | Origin | Required Format / Schema |
|---|---|---|
| `data/DrugCombination_with_NSC_ID.zip` | Frozen combination screen | Contains `DrugCombination_with_NSC_ID.csv` (`4,559,264` dose rows, `284,954` `Sample` blocks, `101` unique normalized NSCs, `60` cell lines; columns `Sample`, `Drug1_Dose`, `Drug2_Dose`, `Response`, `Drug1`, `Drug2`, `Drug1_SMILES`, `Drug2_SMILES`, `Drug1_NSC_ID`, `Drug2_NSC_ID`) |
| `data/drug_target_embeddings_2048.xlsx` | **Externally supplied** (ConPLex DTI) | `NSC_ID`, `num_target_pairs`, `dti_emb_1..2048` (`104` rows; covers `100/101` dataset drugs; missing only `NSC 761431`) |
| `data/drug_pathway_embeddings.xlsx` | **Externally supplied** (Reactome pathways) | `nsc id`, `num_unique_pathways`, `emb_0..emb_15` (`100` rows; covers `96/101` dataset drugs) |
| `data/features/NCI-60_landmark_gex.csv` | **Externally supplied** (NCI-60 GEX) | `976` ordered genes × `60` cell-line columns (`82` raw `NaN`s in `SF_539` replaced with `0.0` in `load_nci60_gex`) |
| `data/features/nci60_landmark_genes_976.txt` | Frozen gene-order manifest | Exact `976` landmark gene order (`EXPECTED_GENE_ORDER_SHA256 = 86760020...`) |

Quick verification command:
```bash
ls -lh data/DrugCombination_with_NSC_ID.zip \
       data/drug_target_embeddings_2048.xlsx \
       data/drug_pathway_embeddings.xlsx \
       data/features/NCI-60_landmark_gex.csv \
       data/features/nci60_landmark_genes_976.txt
```

---

## Stage 3: Split Verification & Generation (Authoritative Scenario 3 Protocol)

**Authoritative Script:** `split_dataset.py`  
*(Note: Pre-generated deterministic splits for `seed = 42` already exist under `data/splits/`. Do not regenerate them unnecessarily unless reproducing from raw `DrugCombination_with_NSC_ID.zip`.)*

Generate all three deterministic splits (`seed = 42`) from `data/DrugCombination_with_NSC_ID.zip` into `data/splits/` (or an isolated directory first, e.g. `data/splits_regenerated`):
```bash
python split_dataset.py \
    --input_csv data/DrugCombination_with_NSC_ID.zip \
    --output_dir data/splits \
    --seed 42
```
Outputs written to `data/splits/`:
- `scenario1_combination.csv` (combination-wise `60/20/20` split)
- `scenario2_cell.csv` (cell-line-wise `36/12/12` split)
- `scenario3_drug_60_20_20.csv` (**authoritative Scenario 3** drug-wise split: `101` sorted NSCs partitioned into `T=60` Train, `V=20` Val, `S=21` Test; `split=1` uses `T×T` (`100,233`), `split=2` uses `T×V ∪ V×V` (`77,071`), `split=3` uses `T×S ∪ V×S ∪ S×S` (`107,650`); `0` train/val/test drug leakage)

To run the standalone Scenario 3 audit script (`verify_scenario3_split_comprehensive.py`, which checks `data/splits_regenerated/scenario3_drug_60_20_20.csv` against the canonical `data/splits/scenario3_drug_60_20_20.csv`):
```bash
python split_dataset.py --input_csv data/DrugCombination_with_NSC_ID.zip --output_dir data/splits_regenerated --seed 42
python verify_scenario3_split_comprehensive.py
```

---

## Stage 4: Molecular Feature Generation (Generated by Project)

**Authoritative Script:** `precompute_molecular_features.py` (uses `preprocessor.py`)

Regenerate the generic all-drug molecular feature store (`101` unique NSCs):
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
- **Standardization (`standardize_smiles_string`):** Protected metals/metalloids (`Pt, As, Fe, Cu, Zn, Au, Bi, Ga, Ru, Sn, Sb, Ge, Ti, V, Co, Ni, Pd`) are left untouched; all others undergo `LargestFragmentChooser(preferOrganic=True)` + `Uncharger` with implicit hydrogens (`add_hs = False`).
- **Outputs:**
  - `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` and `.pkl`: `1024`-bit ECFP4 (`radius=2`) + raw `200`-D RDKit physical descriptors (`NaN` preserved for Stage 6 TRAIN-only median imputation; duplicate `(Morgan, RDKit)` collision check enforced).
  - `molecular_standardization_audit.csv`: Per-drug standardization log (`101` drugs).
- *Generated once:* `drug_features_ecfp4_1024_raw.pt` (generic across all scenarios). *Computed on the fly at inference:* `SynergyPredictor` computes Morgan + RDKit descriptors from input SMILES via `MolecularPreprocessor` and scales them with the frozen `DescriptorScaler`.

---

## Stage 5: Biological Feature Verification (Externally Supplied & Loaded at Training)

There is **no** in-repo generation script for DTI, Pathway, or GEX embeddings; they are externally supplied frozen files loaded and validated at training/inference time by `dataset.py`:
1. **DTI (`2048`-D):** `data/drug_target_embeddings_2048.xlsx` — loaded by `load_dti_embeddings()`, missing drugs (e.g. `NSC 761431`) receive `0.0` vector + mask `0.0`.
2. **Pathway (`16`-D):** `data/drug_pathway_embeddings.xlsx` — loaded by `load_pathway_embeddings()`, missing drugs receive `0.0` vector + mask `0.0`; available vectors (`mask=1.0`) are standardized in Stage 6.
3. **Cell-Line GEX (`976`-D):** `data/features/NCI-60_landmark_gex.csv` — loaded by `load_nci60_gex()`, validated against `data/features/nci60_landmark_genes_976.txt` (`SHA256`), `SF_539` `NaN`s replaced with `0.0`, and `MDA-MB-468` aliased to `MDA_N`.

---

## Stage 6: Scaler & Preprocessing Artifact Generation (TRAIN-Only Anti-Leakage)

**Authoritative Script:** `fit_descriptor_scaler.py`

Fit the scenario-specific `DescriptorScaler` strictly on **`split == 1` (TRAIN) drugs only**:
```bash
python fit_descriptor_scaler.py \
    --scenario 3 \
    --split_csv data/splits/scenario3_drug_60_20_20.csv \
    --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt \
    --checkpoint_dir checkpoints/drugcell_crossattention \
    --pathway_file data/drug_pathway_embeddings.xlsx
```
- **Anti-leakage contract:** Fits 200-D RDKit descriptor median/mean/std (clipped to `[-10.0, 10.0]`) and 16-D pathway mean/std (clipped to `[-5.0, 5.0]` for `mask=1.0`) exclusively on `split == 1` NSCs, and binds the `SHA256` hash of sorted `train_nsc_ids`.
- **Outputs:**
  - `checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz`
  - `checkpoints/drugcell_crossattention/descriptor_scaler.pkl`
  - `checkpoints/drugcell_crossattention/preprocessing_config.json`
- *(Note: `train.py` also fits/saves the scenario scaler automatically if missing, or validates it against `split == 1` NSCs.)*

---

## Stage 7: Pre-Training Validation

Run the full automated verification suite (`51` tests covering split integrity, feature schemas, scaler anti-leakage, missing-modality masks, `DrugCellCrossAttention` Pre-LN & shared-K/V equivalence, `4×4` forward pass, Hill solver bounds, and 1-step train/eval/predict smoke test):
```bash
python -m pytest -v tests
```
Run the focused cross-attention tests alone:
```bash
python -m pytest -v tests/test_drug_cell_attention.py
```

---

## Stage 8: Model Training on DGX

**Authoritative Entry Point:** `train.py` (or `python main.py --mode train ...`)  
**Configuration (`config.yaml`):** `batch_size: 128`, `epochs: 500`, `AdamW` (`lr: 1.0e-4`, `weight_decay: 1.0e-5`), `ReduceLROnPlateau` (`monitor: val_rmse`, `factor: 0.5`, `patience: 10`, `min_lr: 1.0e-6`), `EarlyStopping` (`monitor: val_rmse`, `patience: 40`, `min_delta: 1.0e-4`), `seed: 42`, `checkpoint_dir: checkpoints/drugcell_crossattention`.

### Scenario 3 Single-Seed Training (Default `seed=42` from `config.yaml`)
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3
```

### Multi-Seed Training (via `--seed`)
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3 --seed 42
```

### Resume Training from Checkpoint
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3 --resume checkpoints/drugcell_crossattention/cancercombo_best.ckpt
```

### Monitoring
- **GPU utilization:** `watch -n 2 nvidia-smi`
- **Training logs:** Printed to stdout/stderr and written to `cancercombo.log` (`tail -f cancercombo.log`).
- **Saved checkpoints:** `checkpoints/drugcell_crossattention/cancercombo_best.ckpt` (selected by minimum `val_rmse`) plus periodic/top-k checkpoints configured by `save_top_k: 3`.

---

## Stage 9: Evaluation & Prediction Export

### Held-Out Evaluation (`evaluate.py`)
Evaluates the checkpoint on both **Validation (`split == 2`, `77,071` matrices)** and **Held-Out Test (`split == 3`, `107,650` matrices = `T×S ∪ V×S ∪ S×S`, the complete primary DeepSynBa Scenario 3 test set where at least one drug is absent from Train and Val)** using the verified TRAIN-only `descriptor_scaler_s{scenario}.npz`:
```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
    --config config.yaml \
    --scenario 3
```
Computed metrics (`metrics.py`): `MSE`, `RMSE`, `MAE`, `R2`, `PEARSON`, `SPEARMAN`, `TOP_K_PRECISION`, `TOP_K_RECALL`, and `TOP_K_HIT_RATE` (`top_k_ratio = 0.1`), plus grouped per-drug-pair and per-cell-line summaries.

### Export Surface Predictions (`export_scenario_predictions.py`)
Exports `4×4` viability matrices and predicted Hill parameters (`e1..alpha`) to Excel and CSV:
```bash
CUDA_VISIBLE_DEVICES=0 python export_scenario_predictions.py \
    --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
    --config config.yaml \
    --scenario 3 \
    --split_type test \
    --output_excel scenario3_test_predictions.xlsx \
    --output_csv scenario3_test_predictions.csv
```

---

## Stage 10: Inference

> **Important Checkpoint Compatibility Notice:** Legacy checkpoints trained prior to the Pre-LN `DrugCellCrossAttention` correction (`self.norm` / `self.ffn.4`) are **not** compatible with the current `norm1` / `norm2` architecture. Use a fresh checkpoint trained with the corrected codebase.

- **Required artifacts:** Fresh `cancercombo_best.ckpt`, matching `config.yaml`, `checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz` (or `.pkl`), `data/drug_target_embeddings_2048.xlsx`, `data/drug_pathway_embeddings.xlsx`, and `976`-D cell-line expression vector.
- **CLI Smoke Inference (`main.py`):**
  ```bash
  python main.py \
      --mode predict \
      --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
      --config config.yaml \
      --nsc_a 118218 \
      --nsc_b 761431
  ```
- **Programmatic Inference (`predictor.py` -> `SynergyPredictor`):** Requires explicit `doses_unit="uM"` or `"M"` (no default), enforces `Drug1 <= Drug2` pair ordering via `order_pair_like_training()`, and returns `predicted_viability_matrix` (`(4, 4)` in `(0, 100]`) and `pharmacological_parameters`. See [EVALUATION_AND_PREDICTION.md](EVALUATION_AND_PREDICTION.md) for the full Python snippet.

---

## Stage 11: Final Reproducibility Checklist

To reproduce a complete Scenario 3 experiment end-to-end, verify and archive:
- [ ] Frozen inputs in `data/` (`DrugCombination_with_NSC_ID.zip`, `drug_target_embeddings_2048.xlsx`, `drug_pathway_embeddings.xlsx`, `NCI-60_landmark_gex.csv`, `nci60_landmark_genes_976.txt`)
- [ ] Deterministic splits (`data/splits/scenario3_drug_60_20_20.csv`, `seed=42`)
- [ ] Generic raw feature store (`data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt`)
- [ ] TRAIN-only scaler (`checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz`, `preprocessing_config.json`)
- [ ] Exact `config.yaml` and training `--seed`
- [ ] Freshly trained `cancercombo_best.ckpt` + `evaluate.py` log + `export_scenario_predictions.py` outputs
