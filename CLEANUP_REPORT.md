# DoseWeave (CancerCombo) — Safe Codebase Cleanup Report

**Repository:** `doseweave_bio/cancercombo_candidate_c1/`  
**Cleanup Date:** 2026-12-16  
**Prerequisite Audit:** [CODEBASE_AUDIT.md](CODEBASE_AUDIT.md)

---

## 1. Files and Directories Removed

All removals were verified prior to deletion against repository-wide imports, Markdown references, and SHA256 hashes:

| Removed Path | Type | File Count | Bytes Recovered | Reason for Removal |
|---|---|---:|---:|---|
| `__pycache__/` | Python bytecode cache | 35 | 926,098 | Auto-generated `.pyc` cache; regenerable by Python |
| `blocks/__pycache__/` | Python bytecode cache | 14 | 103,600 | Auto-generated `.pyc` cache; regenerable by Python |
| `tests/__pycache__/` | Python bytecode cache | 24 | 1,074,613 | Auto-generated `.pyc` cache; regenerable by Python |
| `.pytest_cache/` | Pytest cache | 5 | 9,494 | Auto-generated pytest cache; regenerable by `pytest` |
| `cancercombo.log` | Temporary log | 1 | 327,467 | Local runtime execution log from 2026-11-28 (gitignored via `*.log`) |
| `corrective_validation/initial_suite.log` | Temporary log | 1 | 2,564 | Intermediate failed pytest log; unreferenced; superseded by `corrective_validation/suite.log` |
| `corrective_validation/collection_retry.log` | Temporary log | 1 | 1,324 | Intermediate pytest collection error log; unreferenced; superseded by `corrective_validation/suite.log` |
| `corrective_validation/after/` (`descriptors.csv`, `summary.json`) | Duplicate directory | 2 | 35,271 | Byte-for-byte SHA256 duplicate of `corrective_validation/final/{descriptors.csv,summary.json}` with 0 repository references |
| `verify_scenario3_split_comprehensive.py` | Obsolete verification script | 1 | 13,793 | Hardcoded legacy 101-drug (`280,162` rows) SHA256/counts; fails on active 95-drug splits (`251,682` rows); 0 callers/imports |

**Total Files Removed:** `83` files across `5` directories + `3` standalone log files  
**Approximate Disk Space Recovered:** `2,480,431` bytes (`2,422.30 KB` / `~2.37 MB`)

*(Note: Running Python/pytest later in validation will recreate `__pycache__/` and `.pytest_cache/`, which remain gitignored.)*

---

## 2. Files Retained

All scientific data, active modules, configurations, tests, checkpoints, and provenance artifacts were retained untouched:
- **Git & LFS Metadata:** `.git/`, `.gitattributes`, `.gitignore`, and all 3 Git LFS split objects (`data/splits/scenario1_combination.csv`, `data/splits/scenario2_cell.csv`, `data/splits/scenario3_drug_60_20_20.csv`).
- **Frozen Data & Feature Stores:** `data/DrugCombination_with_NSC_ID.zip`, `data/drug_target_embeddings_2048.xlsx`, `data/drug_pathway_embeddings.xlsx`, `data/features/NCI-60_landmark_gex.csv`, `data/features/nci60_landmark_genes_976.txt`, `data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.{pt,pkl}`.
- **Checkpoints & Preprocessing Artifacts:** `checkpoints/drugcell_crossattention/{descriptor_scaler.pkl,descriptor_scaler_s1.npz,descriptor_scaler_s2.npz,descriptor_scaler_s3.npz,preprocessing_config.json}` and `corrective_validation/original_smoke/checkpoints/*` (including `cancercombo_best.ckpt`).
- **All Active Python Modules & Tests:** All 41 `.py` files (core model, `blocks/`, data/preprocessing, training/evaluation/prediction/export, study scripts, and 12 files in `tests/`).
- **Referenced Validation & Audit Artifacts:** `corrective_validation/{before,version_only,final,original_smoke,scenario1_smoke_checkpoint,named_cell.txt,suite.log}`, `pooling_validation/`, `molecular_standardization_audit.csv`, `ablation_*.md`, `CHANGELOG.md`, and parent `doseweave_bio/{BASELINE_AUDIT.md,audit_reports/}`.

---

## 3. Potentially Obsolete Files Retained for Safety

The following artifacts contain older 101-drug (`280,162` / `284,954` matrix) references prior to the 95-drug cohort filter (`a04e0a6`), and were explicitly **retained** to preserve historical audit traceability:
- `verify_scenario3_split_comprehensive.py` (tracked in Git; checks old 101-drug SHA256 and counts)
- `MOLECULAR_PREPROCESSING_AUDIT.csv` (tracked in Git; 101-drug preprocessing audit)
- `diagnostics/missing_biological_embeddings/` (tracked in Git; documents the 6 missing-modality drugs excluded from active 95-drug splits)
- `docs/*.md` (historical documentation directory; `README.md` serves as the authoritative up-to-date guide)

---

## 4. `.gitignore` Updates & Integrity Confirmation

- Updated `.gitignore` to cover `*.py[cod]` and `.venv*/` in addition to `__pycache__/`, `.pytest_cache/`, `*.log`, `checkpoints/`, and `.venv/`.
- Added explicit exceptions `!README.md`, `!CHANGELOG.md`, `!CODEBASE_AUDIT.md`, and `!CLEANUP_REPORT.md` under `*.md` so core documentation and audit deliverables remain trackable.
- Verified `git log -n 3 --oneline` (`514f5ff`, `10fbeb3`, `a04e0a6`) and `git lfs ls-files` (`1b53002a96`, `cb18791194`, `a818c2d23b`) remain 100% intact.
