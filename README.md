# DoseWeave (CancerCombo): Biophysically Constrained Multimodal Synergy Surface Prediction

**Active Package:** `cancercombo_candidate_c1` (`5,915,400` total trainable parameters)

DoseWeave (`CancerCombo`) predicts full `4×4` drug-combination dose-response viability matrices (`(B, 4, 4)` in `(0, 100]`) from multimodal drug representations and NCI-60 cell-line transcriptomics, coupled to a differentiable bivariate Hill equation solver.

---

## 1. Research Objective & Benchmark Scenarios

DoseWeave targets accurate, biophysically constrained dose-response surface prediction across the three DeepSynBa stratification scenarios (`data/splits/`, `seed = 42`):
- **Scenario 1 (`scenario1_combination.csv`):** New drug combinations (`60% / 20% / 20%` pair split).
- **Scenario 2 (`scenario2_cell.csv`):** Unseen cell lines (`36 / 12 / 12` disjoint cell-line split).
- **Scenario 3 (`scenario3_drug_60_20_20.csv` — Primary Unseen-Drug Benchmark):** `101` normalized NSCs partitioned `60 / 20 / 21` (`T=60` Train, `V=20` Val, `S=21` Test). Every validation combination (`split == 2`, `77,071` matrices: `T×V ∪ V×V`) contains at least one drug absent from `T`, and every test combination (`split == 3`, `107,650` matrices: `T×S ∪ V×S ∪ S×S`) contains at least one drug absent from `T ∪ V` (`95,434` one-unseen + `12,216` both-unseen matrices).

---

## 2. Model Architecture & Input Modalities

- **Drug Inputs & `MultimodalDrugEncoder` (`blocks/multimodal_drug_encoder.py`):** Encodes Drug A and Drug B identically from `1024`-bit ECFP4 Morgan fingerprints (`radius=2`, implicit H), `200`-D RDKit descriptors (`descriptor_schema.py`), `2048`-D DTI embeddings, and `16`-D pathway embeddings via chemistry-anchored gated fusion (`Z_A, Z_B ∈ ℝ^{B × 256}`).
- **Cell-Line Input & `CellLineEncoder` (`blocks/cell_encoder.py`):** Maps `976`-D NCI-60 landmark gene expression to `300` learned cell-line latent tokens (`(B, 300, 256)`).
- **`DrugCellCrossAttention` (`blocks/drug_cell_attention.py`):** `4`-head cross-attention (`d_model=256`, `head_dim=64`, configurable `d_ff=512`) with Pre-LN FFN residual (`x = norm1(q + attn_out)`, `out = x + ffn(norm2(x))`). `forward_pair(Z_A, Z_B, cell_emb)` projects `K, V` from `cell_emb` once and computes separate Drug A and Drug B queries (`cond_a, cond_b ∈ ℝ^{B × 256}`).
- **Prediction Heads & Hill Solver (`blocks/prediction_heads.py`, `blocks/hill_equation.py`):** Concatenates `[cond_a; cond_b]` (`(B, 512)`) into `8` independent progressive MLPs (`512 -> 256 -> 128 -> 64 -> 1`) predicting bounded Hill parameters (`e1, e2, e3 ∈ (0, 1)`, `log_c1, log_c2`, `h1, h2 ∈ (0.1, 10.0)`, `alpha ∈ (1e-4, 100.0)`), solved by `BivariateHillSolver(e0=100.0)` into `(B, 4, 4)`.

---

## 3. Dataset Requirements & Environment Setup

Required frozen inputs in `data/`:
- `data/DrugCombination_with_NSC_ID.zip` (`4,559,264` dose rows, `284,954` matrices, `101` NSCs, `60` cell lines)
- `data/drug_target_embeddings_2048.xlsx` (externally supplied `2048`-D DTI embeddings)
- `data/drug_pathway_embeddings.xlsx` (externally supplied `16`-D pathway embeddings)
- `data/features/NCI-60_landmark_gex.csv` and `data/features/nci60_landmark_genes_976.txt` (`976`-D GEX matrix and gene-order schema)

```bash
cd cancercombo_candidate_c1
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Install CUDA-compatible PyTorch first, then:
pip install -r requirements.txt
python -m pytest -v tests
```

---

## 4. DGX Workflow Summary (Training, Evaluation, Export & Inference)

See [docs/DGX_TRAINING_RUNBOOK.md](docs/DGX_TRAINING_RUNBOOK.md) for full environment, split, feature, and scaler steps. Core Scenario 3 execution commands:

```bash
# 1. Fit TRAIN-only scaler (split == 1 only) if not already generated
python fit_descriptor_scaler.py --scenario 3 --split_csv data/splits/scenario3_drug_60_20_20.csv --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt --checkpoint_dir checkpoints/drugcell_crossattention --pathway_file data/drug_pathway_embeddings.xlsx

# 2. Train Scenario 3 model
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --scenario 3

# 3. Evaluate on Validation (split == 2) & complete Scenario 3 Test (split == 3)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3

# 4. Export test predictions to Excel / CSV
CUDA_VISIBLE_DEVICES=0 python export_scenario_predictions.py --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3 --split_type test --output_excel scenario3_test_predictions.xlsx --output_csv scenario3_test_predictions.csv

# 5. CLI inference (requires a fresh checkpoint trained on the current Pre-LN architecture)
python main.py --mode predict --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --nsc_a 118218 --nsc_b 761431
```

---

## 5. Canonical Documentation & Important Limitations

- [docs/README.md](docs/README.md) — Documentation index
- [docs/DGX_TRAINING_RUNBOOK.md](docs/DGX_TRAINING_RUNBOOK.md) — Complete 11-stage DGX workflow
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Architecture & loss specification
- [docs/DATASET_AND_SPLITS.md](docs/DATASET_AND_SPLITS.md) — Dataset provenance & Scenario 1–3 splits
- [docs/PREPROCESSING.md](docs/PREPROCESSING.md) — Molecular schema (`EXPECTED_DESCRIPTOR_SHA256`), standardization, caching & GEX/bio preprocessing
- [docs/EVALUATION_AND_PREDICTION.md](docs/EVALUATION_AND_PREDICTION.md) — Evaluation metrics, `SynergyPredictor` API & export
- [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) — Pair-order asymmetry, `NSC 761431` DTI absence, `e_max = 1.0` ceiling floor (`RMSE = 3.1771` / `3.1978` Test), and `SF_539` `0.0` imputation
- [CHANGELOG.md](CHANGELOG.md) — Chronological change history
