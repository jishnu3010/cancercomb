# Experiment, Audit & Architecture Decision History

This log summarizes all verified audits, protocol corrections, and mathematical validations completed prior to DGX Scenario 3 training. Full original reports are preserved in `archive/documentation/`.

---

## 1. Split Pipeline Correction & Verification (`seed = 42`)
- **Finding & Fix:** Standardized `SCENARIO_CONFIG[3]` in `config.py` and active scripts to `data/splits/scenario3_drug_60_20_20.csv`; updated `split_dataset.py` to sort `unique_nscs` deterministically after `normalize_clean_nsc` prior to `np.random.default_rng(42).permutation`, eliminating source-row-order sensitivity and enforcing `assigned.all()` completeness (`0` dropped pairs).
- **Verified Partition Metrics (`280,162` rows per scenario):**
  - Scenario 1 (`scenario1_combination.csv`): `168,308 / 55,837 / 56,017` (`2,938 / 979 / 980` unordered pairs; `0` overlap).
  - Scenario 2 (`scenario2_cell.csv`): `165,519 / 57,356 / 57,287` (`35 / 12 / 12` cell lines; `0` overlap).
  - Scenario 3 (`scenario3_drug_60_20_20.csv`): sorted pools `T = 60`, `V = 20`, `S = 21` -> `98,547` (`T×T`, `1,724` pairs), `75,770` (`T×V ∪ V×V`, `1,317` pairs), `105,845` (`T×S ∪ V×S ∪ S×S`, `1,856` pairs).
- **Dose Conversion Fixture Repair:** Repaired `verify_dose_conversion.py` (`NSC 118218` failure from mixed real/synthetic fixture) using a deterministic self-contained `TemporaryDirectory()` fixture without altering production dose conversion.

---

## 2. Biological Modality Availability, Mask Propagation & Pair-Order Audits
- **Modality Availability (`101` dataset drugs):** `95` (`94.06%`) have both DTI and Pathway; `5` (`4.95%`) DTI-only (`45388`, `762`, `77213`, `85998`, `92859`); `1` (`0.99%`) Pathway-only (`NSC 761431`, *vemurafenib*, all `5,547` records exclusively in `nsc_b` of Scenario 3 Test); `0` neither. DTI (`104 × 2050`) and Pathway (`100 × 18`) Excel tables contain `0` corrupt, `NaN`, `Inf`, or all-zero vectors.
- **Mask Propagation:** Verified `DrugComboDataset` -> `DataLoader` -> `MultimodalDrugEncoder` -> `BiologyAttentionPooling` -> `ChemistryAnchoredGatedFusion`: masked (`0.0`) modalities yield exact `0.0` attention weight, exact `0.0` gradients, perturbation invariance (`max|dB| = max|dZ| = 0.0`), and clean pure-chemistry fallback (`Z == C`) when both are absent.
- **Pair-Order Asymmetry & Dropout Simulation:** Verified `MultimodalDrugEncoder` and `DrugCellCrossAttention` are symmetric (`0.00` diff) in `eval()`, whereas `torch.cat([cond_a, cond_b], dim=1)` (`use_symmetric_fusion: false`) + 8 unshared MLPs exhibit structural swap asymmetry (`max|Y_AB - Y_BA^T| = 28.14–54.73` at init). Empirical `N = 100,000` dropout simulation confirmed analytical marginal drop rates (`28.00%` DTI, `28.00%` PW, `13.60%` both).

---

## 3. Target Provenance, Bounded-Hill Efficacy Bounds & Ceiling Verification
- **Ceiling Floor Measurement (`e_min = 0.0`, `e_max = 1.0`, `e0 = 100.0`):** `27.6354%` (`1,238,782 / 4,482,592`) of Scenario 3 target viability values exceed `100.0` (reaching `179.25`), creating a theoretical output-ceiling `RMSE` floor of **`3.192233`** (`3.147889` Train, `3.221890` Val, `3.211843` Test) and `MAE` floor of **`1.139988`** (`1.102026` Train, `1.168200` Val, `1.155137` Test) under physical `(0, 100]` viability bounds. Targets are never clipped.
- **Target Provenance:** Confirmed `> 100` measurements come verbatim from `DrugCombination_with_NSC_ID.zip` (`1,257,295 / 4,559,264` rows, `max = 207.77`) and `(0, 0)` untreated controls equal exact `100.0000` (`100.00%`). Monotherapy margins are pooled replicate averages (`std = 4.11–4.72`) while interior combination wells reflect wider plate noise (`std = 8.87`) plus real proliferative combinations (`SW620`, *Capecitabine + vemurafenib*, up to `170.28`).
- **Active Hill Efficacy Bounds:** `config.yaml` sets `e_min = 0.0` and `e_max = 1.0` with `e0 = 100.0` (eliminating the earlier exploratory `e_max = 2.0` variant). `config.py` enforces explicit `e_min`/`e_max` without fallback defaults, and checkpoints enforce `e_min`/`e_max` + preprocessing/feature metadata compatibility on `--resume`, evaluation, and prediction.

---

## 4. `NSC 761431` / `NSC 761437` & Cell-Line GEX Audits
- **`NSC 761431`:** Confirmed *vemurafenib* (`C23H18ClF2N3O3S`, valid canonical SMILES, valid `16-D` Pathway vector, missing DTI properly zero-masked across all `5,547` Scenario 3 Test rows). **`NSC 761437`:** Verified absent (`0` matches across source archive, parsed records, Scenarios 1–3, DTI/Pathway tables, GEX CSV, and code/docs).
- **Cell-Line GEX Audit (`NCI-60_landmark_gex.csv`):** Verified `976` gene rows × `60` cell cols, `82` missing values in `SF_539` cleanly imputed via gene-wise median, `280,162` matched surfaces across `59` cell lines, all `4,792` rejected samples cleanly attributable to missing `MDA-MB-468` expression (`MDA_N` unused), strict `35/12/12` disjoint Scenario 2 partition, and `976-D -> (300, 256)` sensitivity in `CellLineEncoder`. Verdict: **APPROVED FOR DGX ENVIRONMENT SETUP**.
