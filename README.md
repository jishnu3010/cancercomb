# DoseWeave (CancerCombo): Biophysically Constrained Multimodal Synergy Surface Prediction

**Active Package:** `cancercombo_candidate_c1` (`5,915,400` total trainable parameters)

DoseWeave (`CancerCombo`) predicts full `4×4` drug-combination dose-response viability matrices (`(B, 4, 4)` in `(0, 100]`) from multimodal drug representations and NCI-60 cell-line transcriptomics, coupled to a differentiable bivariate Hill equation solver.

---

## 1. Research Objective & Benchmark Scenarios

DoseWeave targets accurate, biophysically constrained dose-response surface prediction across the three DeepSynBa stratification scenarios (`data/splits/`, `seed = 42`):
- **Scenario 1 (`scenario1_combination.csv`):** New drug combinations (`60% / 20% / 20%` pair split: `150,893 / 50,244 / 50,545` matrices).
- **Scenario 2 (`scenario2_cell.csv`):** Unseen cell lines (`36 / 12 / 12` disjoint cell-line split: `152,377 / 50,444 / 48,861` matrices).
- **Scenario 3 (`scenario3_drug_60_20_20.csv` — Primary Unseen-Drug Benchmark):** `95` normalized NSCs partitioned `60 / 20 / 20` (`T=57` Train, `V=19` Val, `S=19` Test). Every validation combination (`split == 2`, `67,966` matrices: `T×V ∪ V×V`) contains at least one drug absent from `T`, and every test combination (`split == 3`, `92,522` matrices: `T×S ∪ V×S ∪ S×S`) contains at least one drug absent from `T ∪ V`.

---

## 2. Model Architecture & Input Modalities

- **Drug Inputs & `MultimodalDrugEncoder` (`blocks/multimodal_drug_encoder.py`):** Encodes Drug A and Drug B identically from `1024`-bit ECFP4 Morgan fingerprints (`radius=2`, implicit H), `200`-D RDKit descriptors (`descriptor_schema.py`), `2048`-D DTI embeddings, and `16`-D pathway embeddings via chemistry-anchored gated fusion (`Z_A, Z_B ∈ ℝ^{B × 256}`).
- **Cell-Line Input & `CellLineEncoder` (`blocks/cell_encoder.py`):** Maps `976`-D NCI-60 landmark gene expression to `300` learned cell-line latent tokens (`(B, 300, 256)`).
- **`DrugCellCrossAttention` (`blocks/drug_cell_attention.py`):** `4`-head cross-attention (`d_model=256`, `head_dim=64`, configurable `d_ff=512`) with Pre-LN FFN residual (`x = norm1(q + attn_out)`, `out = x + ffn(norm2(x))`). `forward_pair(Z_A, Z_B, cell_emb)` projects `K, V` from `cell_emb` once and computes separate Drug A and Drug B queries (`cond_a, cond_b ∈ ℝ^{B × 256}`).
- **Prediction Heads & Hill Solver (`blocks/prediction_heads.py`, `blocks/hill_equation.py`):** Concatenates `[cond_a; cond_b]` (`(B, 512)`) into `8` independent progressive MLPs (`512 -> 256 -> 128 -> 64 -> 1`) predicting bounded Hill parameters (`e1, e2, e3 ∈ (0, 1)`, `log_c1, log_c2`, `h1, h2 ∈ (0.1, 10.0)`, `alpha ∈ (1e-4, 100.0)`), solved by `BivariateHillSolver(e0=100.0)` into `(B, 4, 4)`.

---

## 3. Dataset Requirements & Environment Setup

Required inputs in `data/`:
- `data/DrugCombination_with_NSC_ID.zip` (`4,026,912` dose rows, `251,682` matrices, `95` NSCs, `60` cell lines)
- `data/drug_target_embeddings_2048.xlsx` (externally supplied `2048`-D DTI embeddings)
- `data/drug_pathway_embeddings.xlsx` (externally supplied `16`-D pathway embeddings)
- `data/features/NCI-60_landmark_gex.csv` and `data/features/nci60_landmark_genes_976.txt` (`976`-D GEX matrix and gene-order schema)

```bash
cd cancercombo_candidate_c1
git lfs pull   # Downloads data/splits/*.csv if cloning via Git
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Install CUDA-compatible PyTorch first, then:
pip install -r requirements.txt
python -m pytest -v tests
```

---

## 4. Complete DGX Workflow Commands (Start to End)

See [docs/DGX_TRAINING_RUNBOOK.md](docs/DGX_TRAINING_RUNBOOK.md) for detailed explanations of every stage.

```bash
# 1. Generate deterministic Scenario 1, 2, 3 splits (seed = 42)
python split_dataset.py --input_csv data/DrugCombination_with_NSC_ID.zip --output_dir data/splits --seed 42

# 2. Precompute generic molecular features (1024-bit ECFP4 + 200-D RDKit descriptors)
python precompute_molecular_features.py --mode features --input_csv data/DrugCombination_with_NSC_ID.zip --output_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --morgan_bits 1024 --morgan_radius 2 --n_descriptors 200 --audit_csv molecular_standardization_audit.csv

# 3. Fit TRAIN-only scalers (split == 1 only)
python fit_descriptor_scaler.py --scenario 1 --split_csv data/splits/scenario1_combination.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 2 --split_csv data/splits/scenario2_cell.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx
python fit_descriptor_scaler.py --scenario 3 --split_csv data/splits/scenario3_drug_60_20_20.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx

# 4. Run pre-training verification tests
python -m pytest -v tests

# 5. Train Scenario 3 model (rename checkpoint before running another scenario)
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3

# 6. Evaluate on Validation (split == 2) & complete Scenario 3 Test (split == 3)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3

# 7. Export test predictions to Excel / CSV
CUDA_VISIBLE_DEVICES=0 python export_scenario_predictions.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3 --split_type test --output_excel scenario3_test_predictions.xlsx --output_csv scenario3_test_predictions.csv

# 8. CLI inference
python main.py --mode predict --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --nsc_a 740 --nsc_b 750
```

> **Note:** Checkpoints store strict scenario, split, scaler, feature-store, and config provenance hashes. Older checkpoints trained prior to provenance stamping require `--allow_legacy_checkpoint` during evaluation/export.


