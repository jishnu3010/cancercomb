# Known Limitations & Operational Risks

---

## 1. Scientific & Modeling Limitations

1. **Pair-Order Non-Invariance (`cancercombo.py`):**
   - `CancerCombo.forward()` concatenates `[cond_a; cond_b]` in fixed input order into unshared `CancerComboPredictionHeads`. Predictions are **not** strictly permutation-equivariant under `(Drug A, Drug B) <-> (Drug B, Drug A)` swaps, and source rows follow alphabetical `Drug1 <= Drug2` order (`0` reversed pairs). `SynergyPredictor` enforces `order_pair_like_training()` and restores caller drug order by transposing the output matrix.

2. **Asymmetric Test Concentration of Sole Missing-DTI Drug (`NSC 761431`):**
   - *Vemurafenib* (`NSC 761431`) is the only drug missing DTI embeddings (`1 / 101`), appears exclusively in `nsc_b` (`5,547` rows vs `0` in `nsc_a`), and lies solely in Scenario 3 Test (`split == 3`). Scenario 3 Train (`0` naturally DTI-missing rows) relies on synthetic `dti_dropout = 0.20` and `both_biology_dropout = 0.10` (~`28%` marginal DTI drop per epoch) to train missing-DTI and gated-fusion fallback behavior.

3. **Output-Ceiling Floor Under Physical Efficacy Bounds (`e_min = 0.0`, `e_max = 1.0`, `e0 = 100.0`):**
   - Original experimental viability targets are preserved unclipped (`data/splits/scenario3_drug_60_20_20.csv`: `27.5767%`, `1,257,295 / 4,559,264` wells exceed `100.0`, reaching `207.77`). With `e_k in (0, 1)` and `e0 = 100.0`, predicted viability lies strictly in `(0, 100]`, imposing a theoretical output-ceiling floor (`min(y, 100.0)`) of `RMSE = 3.177108` (`3.197821` Test) and `MAE = 1.132691` (`1.149063` Test), and constant-partner rays remain monotonic.

4. **`MDA-MB-468` -> `MDA_N` Cell-Line Mapping (`4,792` Recovered Samples):**
   - `DrugCombination_with_NSC_ID.zip` contains `4,792` response surfaces (`76,672` raw rows) for `MDA-MB-468`, which maps to the existing `MDA_N` expression profile in `data/features/NCI-60_landmark_gex.csv` under DeepSynBa's `convert_cell_name()` convention (recovering all `60` NCI-60 cell lines and `284,954` complete matrices without modifying expression values or asserting biological equivalence beyond DeepSynBa's identifier alias).

5. **Constant `0.0` Imputation of `SF_539` GEX (`dataset.py`):**
   - All `82` raw `NaN`s in `NCI-60_landmark_gex.csv` occur in column `SF_539` (which resides in Scenario 2 Train `split == 1` in the 60-cell split) and are replaced with constant `0.0` during `load_nci60_gex()` (matching DeepSynBa `torch.nan_to_num`).

---

## 2. Engineering & Operational Safeguards

1. **Checkpoint Metadata Compatibility Guard (`evaluate.py`, `train.py`, `predictor.py`):**
   - Checkpoints store `e_min`, `e_max`, `preprocessing_policy_version`, and `feature_schema_version` and are strictly validated on `--resume`, evaluation, and `SynergyPredictor` initialization. Incompatible checkpoints (such as legacy `e_max = 2.0` runs) fail loudly with `ValueError`.
2. **Explicit Efficacy Bounds in `config.py`:**
   - `load_config` explicitly requires `model.e_min` and `model.e_max` with no silent fallback defaults.
3. **Shared Default `checkpoint_dir` (`config.yaml:47`):**
   - Without overriding `--config` to point to a separate `training.checkpoint_dir`, smoke tests (`--epochs 1 --max_samples 4`) or secondary scenario runs overwrite `cancercombo_best.ckpt`, `descriptor_scaler.pkl`, and `preprocessing_config.json` inside `checkpoints/drugcell_crossattention/`.
4. **Upstream Normalization Metadata Absent:**
   - `DrugCombination_with_NSC_ID.zip` does not include plate/assay IDs or upstream control normalization documentation; values `> 100` cannot be programmatically partitioned into assay variance vs. net proliferation per plate.
