# Missing Biological Embeddings Audit (`cancercombo_candidate_c1`)

**Scope:** Strictly read-only audit of `data/drug_target_embeddings_2048.xlsx`, `data/drug_pathway_embeddings.xlsx`, `data/splits/scenario3_drug_60_20_20.csv`, `nsc_mapping.py`, and missing-modality handling across `dataset.py`, `blocks/multimodal_drug_encoder.py`, `cancercombo.py`, and `predictor.py`.

---

## 1. Executive Summary

Across all **`101`** unique normalized NSC drugs and **`284,954`** combination matrices in `data/splits/scenario3_drug_60_20_20.csv`:
- **Missing DTI (`2048`-D):** **`1` unique drug (`NSC 761431`, *vemurafenib*)** is absent from `data/drug_target_embeddings_2048.xlsx`. It appears **`0`** times in Training (`0.0000%`), **`0`** times in Validation (`0.0000%`), and **`5,641`** times in Test (**`5.2401%`** of `107,650` test samples).
- **Missing Pathway (`16`-D):** **`5` unique drugs** (`NSC 762`, `NSC 45388`, `NSC 77213`, `NSC 85998`, `NSC 92859`) are absent from `data/drug_pathway_embeddings.xlsx`, affecting **`9,917`** Training samples (`9.8939%`), **`7,730`** Validation samples (`10.0297%`), and **`10,267`** Test samples (`9.5374%`).
- **Simultaneous Drug-Level Missingness:** **`0` drugs** lack both DTI and Pathway embeddings (`95` have both, `5` have DTI-only, `1` has Pathway-only). At the **sample level** (two drugs per pair), **`283`** Test combinations pair `NSC 761431` (missing DTI) with a drug missing Pathway (`both_miss_sample = 283`, `0.2629%` of Test), though each individual drug still retains one biological modality.
- **Data Quality:** Both raw Excel files contain **`0` duplicate normalized NSCs, `0` NaNs, `0` Infs, and `0` all-zero rows** (`DTI: (104, 2050)` with `2048` emb cols; `Pathway: (100, 18)` with `16` emb cols; both include `4` extra non-dataset drugs).
- **Code Handling:** Missing embeddings are cleanly converted to zero vectors paired with `0.0` masks (`m_DTI`, `m_Pathway`), which exclude missing slots inside `BiologyAttentionPooling` and `ChemistryAnchoredGatedFusion` identically across training, evaluation, and `SynergyPredictor` inference.

---

## 2. Exact Missing Drug Lists

### 2.1 Drugs Missing DTI Only (`1 / 101`)
| NSC ID | Drug Name | In DTI | In Pathway | Train Occurrences | Val Occurrences | Test Occurrences |
|---|---|---|---|---:|---:|---:|
| `761431` | `vemurafenib` | `False` (`ABSENT`) | `True` (`VALID`) | `0` | `0` | `5,641` |

### 2.2 Drugs Missing Pathway Only (`5 / 101`)
| NSC ID | Drug Name | In DTI | In Pathway | Train Occurrences | Val Occurrences | Test Occurrences |
|---|---|---|---|---:|---:|---:|
| `762` | `Mechlorethamine hydrochloride` | `True` (`VALID`) | `False` (`ABSENT`) | `3,287` | `1,114` | `1,210` |
| `45388` | `Dacarbazine` | `True` (`VALID`) | `False` (`ABSENT`) | `3,446` | `1,136` | `1,253` |
| `77213` | `Procarbazine hydrochloride` | `True` (`VALID`) | `False` (`ABSENT`) | `3,362` | `1,105` | `1,091` |
| `85998` | `Streptozocin` | `True` (`VALID`) | `False` (`ABSENT`) | `0` | `0` | `5,718` |
| `92859` | `Arsenic trioxide` | `True` (`VALID`) | `False` (`ABSENT`) | `0` | `4,549` | `1,224` |

### 2.3 Summary by Availability Category (`101` Scenario 3 Drugs)
- **Missing DTI only:** `1` (`761431`)
- **Missing Pathway only:** `5` (`762`, `45388`, `77213`, `85998`, `92859`)
- **Missing both modalities:** `0`
- **Both modalities available:** `95` (full table in `drug_level_modality_availability.csv`)

---

## 3. Split-Wise Statistics (`data/splits/scenario3_drug_60_20_20.csv`)

### 3.1 Sample-Level & Unique-Drug-Level Missingness (`split_wise_missingness.csv`)
| Split | Total Samples | Missing DTI Samples | Missing DTI % | Missing Pathway Samples | Missing Pathway % | Unique Drugs | Unique Drugs Missing DTI | Unique Drugs Missing Pathway |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training (`split=1`) | `100,233` | `0` | `0.0000%` | `9,917` | `9.8939%` | `60` | `0` | `3` |
| Validation (`split=2`) | `77,071` | `0` | `0.0000%` | `7,730` | `10.0297%` | `80` | `0` | `4` |
| Test (`split=3`) | `107,650` | `5,641` | `5.2401%` | `10,267` | `9.5374%` | `101` | `1` | `5` |

### 3.2 Sample-Level Missingness Overlap (`missing_modality_overlap.csv`)
| Split | Total Samples | Both Modalities Missing (Pair) | Only DTI Missing | Only Pathway Missing | Neither Modality Missing |
|---|---:|---:|---:|---:|---:|
| Training (`split=1`) | `100,233` | `0` | `0` | `9,917` | `90,316` |
| Validation (`split=2`) | `77,071` | `0` | `0` | `7,730` | `69,341` |
| Test (`split=3`) | `107,650` | `283` | `5,358` | `9,984` | `92,025` |

---

## 4. Data-Quality Findings

- **DTI (`data/drug_target_embeddings_2048.xlsx`):** `(104, 2050)`, `2,048` embedding columns (`dti_emb_1..2048`), ID column `NSC_ID`. `0` duplicate normalized NSCs, `0` NaNs, `0` Infs, `0` all-zero rows. Covers `100 / 101` Scenario 3 drugs (`4` extra non-dataset drugs).
- **Pathway (`data/drug_pathway_embeddings.xlsx`):** `(100, 18)`, `16` embedding columns (`emb_0..emb_15`), ID column `nsc id`. `0` duplicate normalized NSCs, `0` NaNs, `0` Infs, `0` all-zero rows. Covers `96 / 101` Scenario 3 drugs (`4` extra non-dataset drugs).
- **Absent vs. Invalid/Zero:** Every missing embedding in Scenario 3 is genuinely **absent** from the corresponding Excel store (`ABSENT`), not an all-zero or NaN/Inf row.

---

## 5. Code-Level Missing-Value Handling Verification

1. **Zero-vector replacement & mask generation:**
   - **Dataset (`dataset.py:1549-1582`, `_get_bio_features`):** Normalizes NSC via `normalize_clean_nsc` (`1551`). Absent DTI yields `np.zeros(2048, dtype=np.float32)` and `m_dti = 0.0` (`1565-1566`); absent Pathway yields `np.zeros(16, dtype=np.float32)` and `m_pathway = 0.0` (`1579-1580`).
   - **Inference (`predictor.py:430-505+`, `_resolve_single_bio`):** Uses identical NSC lookup; absent DTI in a loaded `dti_store` yields `np.zeros(dti_dim, dtype=np.float32)` and `m_dti = 0.0` (`484-485`), and refuses (`ValueError`) if `dti_store` is missing or `nsc_id` is empty (`455-465`).
2. **Masks passed into model (`cancercombo.py:115-116`):** `drug_a_m_dti`, `drug_a_m_pathway`, `drug_b_m_dti`, `drug_b_m_pathway` are passed directly to `self.drug_encoder(...)`.
3. **Biological attention exclusion (`blocks/multimodal_drug_encoder.py:100-135`, `BiologyAttentionPooling.forward`):** Fills masked scores with `torch.finfo(scores.dtype).min` before `max` subtraction and `torch.exp` (`119-125`), and guards `T, P` with `torch.where(valid_mask, ..., 0)` (`130-131`), guaranteeing `0.0` attention weight and zero gradient for missing modalities.
4. **Chemistry-only fallback when both missing (`blocks/multimodal_drug_encoder.py:133,165-172`):** `BiologyAttentionPooling.forward` sets `B = 0` (`133`), and `ChemistryAnchoredGatedFusion.forward` sets `B_tilde = 0` and `Z = C` (`166,172`).
5. **Train vs Eval/Inference parity (`blocks/multimodal_drug_encoder.py:224-252`, `_apply_modality_dropout`):** During `self.training == True`, present modalities are additionally dropped stochastically (`p_both=0.10`, `p_dti=0.20`, `p_pathway=0.20`); in `eval()` mode, raw masks are returned unchanged, matching inference.
6. **No confusion with genuine zeros / no silent remapping:** Explicit `{0.0, 1.0}` masks + load-time all-zero row rejection prevent misinterpreting missingness as genuine zero biology; no silent drug remapping occurs.

---

## 6. Scenario 3 Generalization Implications & Limitations

- **Verified:**
  - Missing DTI is **100% concentrated in Scenario 3 Test** (`NSC 761431`, *vemurafenib*, `5,641` Test rows vs `0` Train/Val rows).
  - Missing Pathway is distributed across all three splits (`9.89%` Train, `10.03%` Val, `9.54%` Test), though `NSC 85998` (*Streptozocin*, `5,718` rows) is Test-only and `NSC 92859` (*Arsenic trioxide*) appears only in Val (`4,549`) and Test (`1,224`).
  - Because `NSC 761431` has `0` naturally missing-DTI rows in Train, the model relies on synthetic `dti_modality_dropout = 0.20` and `both_biology_dropout = 0.10` during training to learn how to condition on Pathway-only (`m_DTI=0, m_Pathway=1`) and chemistry-only (`Z=C`) branches.
- **Hypotheses / Unresolved Questions (Requires Checkpoint Evaluation):**
  - Whether predictions for `NSC 761431` (or the `5` missing-Pathway drugs) have systematically higher or lower RMSE than fully-covered test drugs cannot be determined without running `evaluate.py` / per-drug diagnostics on a trained DGX checkpoint.

---

## 7. Generated Artifacts (`diagnostics/missing_biological_embeddings/`)

1. `missing_dti_drugs.csv`
2. `missing_pathway_drugs.csv`
3. `drug_level_modality_availability.csv`
4. `split_wise_missingness.csv`
5. `missing_modality_overlap.csv`
6. `missing_embeddings_audit.md`
