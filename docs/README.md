# CancerCombo Documentation Index

All authoritative documentation for `cancercombo_candidate_c1` lives in `docs/`.

## Authoritative Documentation (`docs/`)

| Document | Scope |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Active multimodal architecture (`5,915,400` params): `MultimodalDrugEncoder`, `CellLineEncoder`, Pre-LN shared-K/V `DrugCellCrossAttention`, `512 -> 256 -> 128 -> 64 -> 1` heads, `BivariateHillSolver(e0=100.0)`, and `CancerComboLoss` |
| [DATASET_AND_SPLITS.md](DATASET_AND_SPLITS.md) | Frozen datasets in `data/`, `MDA-MB-468 -> MDA_N` mapping, `SF_539` `0.0` imputation, unclipped target statistics, and deterministic Scenario 1–3 splits (`seed=42`) |
| [PREPROCESSING.md](PREPROCESSING.md) | Two-stage molecular preprocessing (`ecfp4_implicit_h_lfc_uncharger_v2`, `1024`-bit ECFP4 + `200`-D RDKit descriptors), TRAIN-only `DescriptorScaler` (descriptors + 16-D pathways), `976`-D GEX validation, and dose units |
| [DGX_TRAINING_RUNBOOK.md](DGX_TRAINING_RUNBOOK.md) | Complete 11-stage DGX workflow: environment setup, dataset verification, split generation, feature/scaler generation, pre-training tests, training, evaluation, inference, and reproducibility checklist |
| [EVALUATION_AND_PREDICTION.md](EVALUATION_AND_PREDICTION.md) | Held-out evaluation (`evaluate.py`), programmatic inference (`SynergyPredictor`), CLI prediction (`main.py`), and surface export (`export_scenario_predictions.py`) |
| [EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md) | Audit and refactoring history (split pipeline fix, modality masking, efficacy bounds, `NSC 761431` / `SF_539` findings) |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | Scientific and modeling limitations (pair-order asymmetry, `NSC 761431` DTI absence, `e_max=1.0` ceiling floor, `SF_539` imputation) and operational safeguards |
| [../CHANGELOG.md](../CHANGELOG.md) | Chronological changelog across refactoring phases and maintenance updates |

## Verification Quickstart

```bash
python -m pytest -v tests
```
