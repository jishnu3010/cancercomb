# Molecular & Biological Preprocessing Specification

---

## 1. Decoupled Two-Stage Molecular Preprocessing

CancerCombo strictly separates **scenario-independent feature extraction** from **scenario-specific TRAIN-only descriptor and pathway scaling**:

### Stage 1: Generic All-Drug Feature Store (`precompute_molecular_features.py` + `preprocessor.py`)
- **Input:** `data/DrugCombination_with_NSC_ID.zip` (`101` unique normalized NSCs across all combinations).
- **Output Path (`config.py`):** `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt` (and `.pkl`).
- **SMILES Standardization (`standardize_smiles_string` / `MolecularPreprocessor.standardize_smiles`):**
  - **Protected metals/metalloids left untouched:** `Pt, As, Fe, Cu, Zn, Au, Bi, Ga, Ru, Sn, Sb, Ge, Ti, V, Co, Ni, Pd`.
  - **All other molecules:** Apply RDKit `LargestFragmentChooser(preferOrganic=True)` followed by `Uncharger` (no tautomer canonicalization or hard-coded alkali registry).
  - **Standardization Audit:** `generate_standardization_audit_csv` writes `molecular_standardization_audit.csv` (`23/101` non-protected drugs changed; `4` protected metal/metalloid drugs left untouched).
- **Morgan Fingerprints (ECFP4):** `1024`-bit unscaled binary (`float32` `{0.0, 1.0}`), **radius `2`**, **implicit hydrogens** (no `Chem.AddHs()`), `useBondTypes=True`, `includeChirality=False`, `useFeatures=False`.
- **Continuous RDKit Descriptors (`descriptor_schema.py`, `preprocessor.py`):**
  - Exact ordered `200`-D physical descriptors obtained via `get_ordered_descriptor_names(200)` (`Descriptors._descList[:200]`), validated on first import/call by `validate_descriptor_schema()` in `descriptor_schema.py` (the single authoritative schema definition).
  - **Authoritative Descriptor SHA256 (`EXPECTED_DESCRIPTOR_SHA256`):** `572e205ba9e631d5f11a4a5ef70cc07198643de065989e1708278e37b977c107` (newline-joined ordered 200 descriptor names; `EXPECTED_RDKIT_VERSION = "2025.09.4"`).
  - Descriptor order must stay identical across precomputation, `DescriptorScaler` (`median_vec`, `mean_vec`, `std_vec`), training, and `SynergyPredictor` inference because features are index-aligned without name headers at tensor time. Any descriptor count or SHA256 mismatch fails loudly (`RuntimeError` in `validate_descriptor_schema()`, `ValueError` in `load_precomputed_drug_features()`).
  - Values are computed on the implicit-hydrogen parent molecule; `±Inf` is mapped to `NaN`, finite values are clipped to `[-1e6, 1e6]`, and `NaN`s are preserved for Stage 2 TRAIN-only imputation.
- **Invalid SMILES & Failure Handling (`preprocessor.py`, `precompute_molecular_features.py`):**
  - `precompute_molecular_features.py` (`DrugRegistry.register` / `canonicalize_smiles`) raises `InvalidSMILESError` on `None`, `NaN`, empty, or unparseable SMILES, and `precompute_molecular_features()` invokes `generate_molecular_features(..., raise_on_invalid=True)`.
  - `MolecularPreprocessor.generate_molecular_features(smiles, raise_on_invalid=True)` raises `ValueError` on invalid/unparseable SMILES or feature-generation exceptions; only when explicitly called with `raise_on_invalid=False` does it return `(zeros(1024), full(200, NaN))`.
  - `get_morgan_fingerprint(None)` fails loudly (`ValueError`).
  - `get_physical_descriptors(None)` returns `full(200, NaN)`, and individual RDKit descriptor exceptions are logged and stored as `NaN`.
- **Duplicate NSC & Collision Handling (`precompute_molecular_features.py`):**
  - `DrugRegistry` normalizes NSC IDs (`validate_nsc_id`) and verifies canonical SMILES consistency across repeated observations of the same NSC; conflicting canonical SMILES for the same NSC raise `ConflictingNSCSMILESError` (differing raw SMILES syntax with identical canonical SMILES is logged at `DEBUG` and allowed).
  - `precompute_molecular_features()` also checks all generated `(Morgan, 200-D descriptor)` vectors across distinct NSC IDs and raises `ValueError` on any duplicate collision (`0` collisions across all `101` drugs).
- **In-Memory Feature Caching (`MolecularPreprocessor._cache`):**
  - Caches `(morgan_fp, descriptors, True)` in `self._cache` keyed by `(morgan_nbits, morgan_radius, n_descriptors, canonical_smiles)` up to `cache_size = 10000` entries (stops inserting once full; returns `.copy()` arrays so callers cannot mutate cached buffers). Including `(morgan_nbits, morgan_radius, n_descriptors)` alongside `canonical_smiles` prevents cross-configuration cache collisions while avoiding repeated RDKit work for recurring drugs.
- **Metadata Validation (`load_precomputed_drug_features`, `dataset.py`):** Enforces `morgan_nbits == 1024`, `morgan_radius == 2`, `key_type == "NSC"`, `descriptor_names` list match, `descriptor_sha256` match, `STANDARDISATION_POLICY_VERSION == "ecfp4_implicit_h_lfc_uncharger_v2"`, and `add_hs == False`. RDKit version mismatch emits `RuntimeWarning` rather than hard failure while still enforcing exact `descriptor_names` and `descriptor_sha256`.

### Stage 2: Scenario-Specific TRAIN-Only `DescriptorScaler` (`fit_descriptor_scaler.py`, `dataset.py`)
- **Strict Anti-Leakage Contract:** `extract_scenario_nscs(split_df)` extracts unique normalized NSCs from **`split == 1` only** (e.g., `60` Train-pool drugs in Scenario 3). Validation and test drugs never influence statistics.
- **200-D Descriptor Transform Pipeline:**
  1. Replace `±Inf -> NaN` and clip raw values to `[-1e6, 1e6]`.
  2. Impute `NaN` with the TRAIN-drug feature-wise median (falling back to `0.0` if an entire feature is `NaN`).
  3. Standardize using TRAIN-drug `mean` and `std` (clamping `std < 1e-8 -> 1.0`).
  4. Clip standardized descriptors to `[-10.0, 10.0]` and assert `0` NaN/Inf values.
- **16-D Pathway Standardization Pipeline (`fit_pathway_from_store`, `transform_pathway`):**
  1. Fit mean and std (`std < 1e-8 -> 1.0`) strictly on available (`mask=1.0`) TRAIN-drug 16-D pathway embeddings.
  2. Log a warning when raw TRAIN pathway PC1 variance ratio exceeds `0.95` (observed `0.9940` on 57 Scenario 3 TRAIN drugs).
  3. Standardize available (`mask=1.0`) vectors and clip to `[-5.0, 5.0]`; preserve exact zeros (`0.0`) when `mask=0.0`.
- **Artifact Binding & Hashing:** Saves `descriptor_scaler_s{scenario}.npz`, `descriptor_scaler.pkl`, and `preprocessing_config.json` with a `SHA256` hash of sorted `train_nsc_ids`. Loading with a mismatched scenario split raises `ValueError`.
- **Training/Evaluation Parity:** `SynergyPredictor` (`predictor.py`) uses the exact same `MolecularPreprocessor` and paired frozen `DescriptorScaler` (including pathway scaling).

---

## 2. Cell-Line Gene Expression & Mapping (`dataset.py`, `gene_schema.py`)

- `load_nci60_gex("data/features/NCI-60_landmark_gex.csv", target_dim=976)` validates the exact ordered `976` landmark gene identifiers against `data/features/nci60_landmark_genes_976.txt` (`EXPECTED_GENE_ORDER_SHA256 = 86760020...`), loads `60` cell lines, raises `FileNotFoundError`/`ValueError` loudly on missing, malformed, or reordered gene input, replaces missing entries (`82` NaNs in `SF_539`) with constant `0.0` (matching DeepSynBa `torch.nan_to_num`), verifies `976-D` `float32`, and aliases `MDA-MB-468` (and normalized variants) to the existing `MDA_N` vector.
- `convert_cell_name` / `resolve_cell_line` / `match_cell_line` reproduce DeepSynBa's cell-line normalization rules (`MDA-MB-468` -> `MDA_N`, `-` -> `_`, `/ATCC` -> `''`, spaces -> `''`, `(TB)` -> `''`, `NCI/` -> `NCI_`, `RXF393` -> `RXF_393`, `T_47D` -> `T47D`) while preserving the `59` existing DoseWeave cell names (`60 / 60` active cell lines across `284,954` combinations).
- `DrugComboDataset.__getitem__` and `SynergyPredictor.resolve_cell_line_expression` share `lookup_cell_line_gex()` and fail loudly (`KeyError`) on any unmatched cell line without silent zero-padding, while `SynergyPredictor` validates persisted/supplied 976-gene ordering via `validate_gene_expression_order()`.

---

## 3. Biological Modality Lookup & Availability Masks (`dataset.py`)

- **Canonical NSC Normalization (`normalize_clean_nsc`):** Strips case-insensitive `NSC-`/`NSC_` prefixes and `.0+` spreadsheet suffixes (matching integers, strings, floats, and `NSC-*` keys consistently).
- **Load-Time Validation:** `load_dti_embeddings` (`2048-D` Excel) and `load_pathway_embeddings` (`16-D` Excel/CSV) reject missing files, duplicate NSCs, wrong dimensions, and non-finite entries.
- **Dataset Mask Generation (`_get_bio_features`):**
  - Present vector -> standardized `float32` vector (`raw` for DTI; TRAIN z-scored `[-5, 5]` for Pathway) + scalar mask `1.0`.
  - Missing vector (e.g., `NSC 761431` in DTI) -> exact zero vector (`(2048,)` or `(16,)`) + scalar mask `0.0`.
- **No Silent Fabrication at Inference:** `SynergyPredictor` validates that provided masks are strictly `{0.0, 1.0}` and refuses to invent zero vectors when required biological stores are missing.

---

## 4. Dose Units & Training Pair Ordering (`dataset.py`, `predictor.py`)

- Combination split files store raw concentrations in **Molar (M)**; `DrugComboDataset.__getitem__` multiplies by `1e6` once to convert to **micromolar (µM)** (`0.0` stays `0.0`), matching the Hill solver log-IC50 domain (`[1e-6, 1e3]` µM).
- `SynergyPredictor.predict` / `predict_batch` require an explicit keyword-only `doses_unit` argument strictly equal to `"uM"` or `"M"` (no default), converting Molar inputs once (`× 1e6`) while rejecting `NaN`, `Inf`, empty, wrong-dimension, or negative doses.
- Training pairs follow `Drug1 <= Drug2` alphabetically by drug name (`AUTHORITATIVE_NSC_TO_DRUG_NAME` in `nsc_mapping.py`). `SynergyPredictor.order_pair_like_training` resolves names via NSC ID or explicit `drug_name_a`/`drug_name_b`, raises `ValueError` if unresolved, and transposes returned viability matrices and Drug 1/2 Hill parameters back to the caller's original drug order when swapped.
