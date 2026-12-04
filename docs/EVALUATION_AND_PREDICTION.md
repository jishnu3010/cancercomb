# Evaluation, Inference & Prediction Export

---

## 1. Held-Out Evaluation (`evaluate.py`)

Evaluates a trained checkpoint cleanly on **Validation (`split == 2`)** and **Held-Out Test (`split == 3`)** splits using the paired TRAIN-only `DescriptorScaler` (`descriptor_scaler_s{scenario}.npz`, SHA256-verified against `split == 1` NSCs). Under Scenario 3, `split == 3` (`107,650` matrices) is the complete primary DeepSynBa new-drug test set (`T×S ∪ V×S ∪ S×S`, where at least one drug is unseen in Train/Val: `95,434` one-unseen-drug + `12,216` both-unseen-drug matrices; any `S×S`-only breakdown from exported predictions is supplementary):

```bash
python evaluate.py \
    --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
    --config config.yaml \
    --scenario 3
```

Metrics computed via `metrics.py` (`calculate_metrics`): `MSE`, `RMSE`, `MAE`, `R2`, `PEARSON`, `SPEARMAN`, `TOP_K_PRECISION`, `TOP_K_RECALL`, and `TOP_K_HIT_RATE` (`top_k_ratio = 0.1`, where lower viability corresponds to higher inhibition).

---

## 2. Programmatic Inference (`predictor.py` -> `SynergyPredictor`)

`SynergyPredictor` enforces full numerical preprocessing parity with training (`MolecularPreprocessor`, frozen TRAIN-only `DescriptorScaler`, load-time biological store validation, strict `{0.0, 1.0}` masks):

```python
from predictor import SynergyPredictor

predictor = SynergyPredictor(
    checkpoint_path="checkpoints/drugcell_crossattention/cancercombo_best.ckpt",
    device="cuda",  # or "cpu"
    dti_path="data/drug_target_embeddings_2048.xlsx",
    pathway_path="data/drug_pathway_embeddings.xlsx",
)

# Single drug pair (explicit doses_unit required: "uM" or "M", no default)
out = predictor.predict(
    smiles_a="...",
    smiles_b="...",
    cell_line_gene_expr=gex_976_vec,
    doses_a=[0.0, 0.1, 1.0, 10.0],
    doses_b=[0.0, 0.2, 2.0, 20.0],
    doses_unit="uM",
    nsc_a="118218",
    nsc_b="761431",
)
surface_4x4 = out["predicted_viability_matrix"]       # shape (4, 4), range (0, 100]
hill_params = out["pharmacological_parameters"]       # e1, e2, e3, log_c1, log_c2, c1, c2, h1, h2, alpha
```

For batched inference, use `predictor.predict_batch(...)` with `(B, M)` / `(B, N)` dose arrays.

---

## 3. CLI Prediction (`main.py`) & Surface Export (`export_scenario_predictions.py`)

### Unified CLI
```bash
python main.py --mode evaluate --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --scenario 3
python main.py --mode predict --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt --config config.yaml --nsc_a 118218 --nsc_b 761431
```

### Bulk Scenario Prediction Export (Excel / CSV)
Exports predicted `4×4` viability surfaces alongside estimated `e1..alpha` parameters and summary statistics:
```bash
python export_scenario_predictions.py \
    --checkpoint checkpoints/drugcell_crossattention/cancercombo_best.ckpt \
    --config config.yaml \
    --scenario 3 \
    --split_type test \
    --output_excel scenario3_test_predictions.xlsx \
    --output_csv scenario3_test_predictions.csv
```

*(Note: Always match `--config` to the configuration under which the checkpoint was trained so `e_min` / `e_max` bounds stay aligned, or load via `SynergyPredictor` with `config=None` to read embedded `ckpt["config"]`.)*
