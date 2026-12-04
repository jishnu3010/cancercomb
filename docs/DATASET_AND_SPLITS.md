# Dataset Inventory, Biological Tables, Target Provenance & Authoritative Splits

---

## 1. External Datasets (Frozen Inputs in `data/`)

| Artifact Path | Contents & Schema | Verified Count / Dimensions |
|---|---|---|
| `data/DrugCombination_with_NSC_ID.zip` (`DrugCombination_with_NSC_ID.csv`) | Root combination screen (`Sample`, `Drug1_Dose`, `Drug2_Dose`, `Response`, `Drug1`, `Drug2`, `Drug1_SMILES`, `Drug2_SMILES`, `Drug1_NSC_ID`, `Drug2_NSC_ID`) | `4,559,264` dose rows; `284,954` unique `Sample` blocks (`60` raw cell suffixes); `101` unique normalized NSCs; `4,897` unordered pairs |
| `data/drug_target_embeddings_2048.xlsx` | Frozen 2048-D ConPLex DTI embeddings (`NSC_ID`, `num_target_pairs`, `dti_emb_1..2048`) | `104` rows × `2,050` cols (`0` NaN/Inf, `0` all-zero; covers `100 / 101` dataset drugs; missing only `NSC 761431`) |
| `data/drug_pathway_embeddings.xlsx` | Frozen 16-D Reactome pathway embeddings (`nsc id`, `num_unique_pathways`, `emb_0..emb_15`) | `100` rows × `18` cols (`0` NaN/Inf, `0` all-zero; covers `96 / 101` dataset drugs; missing `45388`, `762`, `77213`, `85998`, `92859`) |
| `data/features/NCI-60_landmark_gex.csv` | Frozen 976-D landmark gene expression matrix (`genes` + `60` cell-line columns) | `976` ordered genes (`SHA256 = 86760020...`, manifest `nci60_landmark_genes_976.txt`) × `60` cell cols (`82` raw NaNs solely in `SF_539`, constant `0.0` imputed via `torch.nan_to_num`; `0` dup genes/cells) |

*Note:* Both biological embedding Excel tables contain `4` extra valid drugs (`256439`, `256942`, `707389`, `753082`) not appearing in the combination matrix dataset. Within the `101` active dataset drugs: `95` have both DTI + Pathway, `5` have DTI-only (`45388`, `762`, `77213`, `85998`, `92859`), `1` has Pathway-only (`761431`, *vemurafenib*), and `0` lack both.

---

## 2. Dataset Parsing & `MDA-MB-468` -> `MDA_N` Resolution

When `split_dataset.py` parses `DrugCombination_with_NSC_ID.zip` (`preprocess_blank_smiles` + `parse_dataframe_to_records(..., known_gex_dict)` in `dataset.py`):
- **`284,954` raw unique `Sample` groups** all resolve to **`284,954` accepted complete $4 \times 4$ matrices** across **`60` matched NCI-60 cell lines** (`0` rejected surfaces).
- **`4,792` `MDA-MB-468` `Sample` groups (`76,672` raw rows):** Mapped to `MDA_N` via DeepSynBa-compatible cell-line normalization (`convert_cell_name()` / `resolve_cell_line()`) to retrieve the existing `976`-D `MDA_N` expression profile without modifying expression values. All `59` other cell lines preserve their existing mappings (`3,111` in `SKMEL2` to `4,880` in `NCIADRRES`; `MDA_N` has `4,792`).
- **Source drug ordering rule:** Every raw row (`4,559,264 / 4,559,264`, `100.00%`) orders `Drug1 <= Drug2` lexicographically by drug name; `0` reversed `(B, A)` pairs occur in any split.

---

## 3. Experimental Target Viability Distribution & Provenance

Verified across all **`4,559,264`** target measurements (`284,954` matrices × `16` dose coordinates) in `data/splits/scenario3_drug_60_20_20.csv`:
- **Untreated zero-dose control `(0, 0)`:** `100.0000` identically across all `284,954 / 284,954` matrices (`std = 0.0`).
- **Target range (`Scenario 3`):** `[0.01, 207.77]`, `mean = 85.6668`, `median = 96.9200`, `std = 25.5245` (`0` values `< 0`).
- **Measurements `> 100.0`:** **`27.5767%` (`1,257,295 / 4,559,264`)** overall (`26.7890%` Train, `27.8890%` Val, `28.0866%` Test). These values originate directly in `DrugCombination_with_NSC_ID.zip` and reflect both unpooled interior replicate variability and monotonic proliferative responses above control.
- Targets are never clipped, log-transformed, or normalized.

---

## 4. Authoritative Benchmark Splits (`data/splits/`, `seed = 42`)

Generated deterministically by `split_dataset.py --input_csv data/DrugCombination_with_NSC_ID.zip --output_dir ./data/splits --seed 42` (`284,954` rows per file):

| Scenario | File | Grouping Unit & Pools | Train (`split=1`) | Val (`split=2`) | Test (`split=3`) | Leakage Check |
|---|---|---|---|---|---|---|
| **Scenario 1** *(New Combinations)* | `data/splits/scenario1_combination.csv` | Canonical unordered pairs (`4,897` total -> `2,938 / 979 / 980`) | `171,200` (`60.08%`), `60` cells | `56,786` (`19.93%`), `60` cells | `56,968` (`19.99%`), `60` cells | `0` pair overlaps across `1/2/3` |
| **Scenario 2** *(Unseen Cell Lines)* | `data/splits/scenario2_cell.csv` | Canonical cell lines (`60` total -> `36 / 12 / 12`) | `172,447` (`60.52%`), `36` cells | `57,088` (`20.03%`), `12` cells | `55,419` (`19.45%`), `12` cells | `0` cell-line overlaps (`36 / 12 / 12` disjoint) |
| **Scenario 3** *(Unseen Drugs)* | `data/splits/scenario3_drug_60_20_20.csv` | Sorted normalized NSC pools (`101` total -> `T=60, V=20, S=21`) | `100,233` (`35.18%`), `T×T` (`1,724` pairs) | `77,071` (`27.05%`), `T×V ∪ V×V` (`1,317` pairs) | `107,650` (`37.78%`), `T×S ∪ V×S ∪ S×S` (`1,856` pairs) | `0` pool overlaps; `0` `S`-pool drugs in Train/Val; `0` discarded pairs |

### Scenario 3 Biological & Special-Drug Facts
- All `5,547` combinations of **`NSC 761431`** (*vemurafenib*, the sole drug missing DTI embeddings) occur exclusively in `nsc_b` (`0` in `nsc_a`, `96` partners) and fall entirely into Scenario 3 Test (`split == 3`). Thus Scenario 3 joint biological coverage is `90.10%` complete in Train, `89.97%` in Val, and `85.48%` in Test.
- **`NSC 761437`** does not exist in `DrugCombination_with_NSC_ID.zip`, Scenarios 1–3, the DTI/Pathway Excel tables, or `NCI-60_landmark_gex.csv`.
