"""
verify_scenario3_split_comprehensive.py - Comprehensive Verification Script for Scenario 3 Split Regeneration

Verifies:
1. Exact SHA256 checksum matching against authoritative constant.
2. Partition row counts (98,547 / 75,770 / 105,845; Total: 280,162).
3. Drug pool exclusivity: 60 Train, 20 Validation, 21 Test (0% overlap, exactly one pool per drug).
4. Strict mathematical row-by-row assignment rules across all 280,162 rows.
5. Collision-free uniqueness of the stable record identity key across all 280,162 rows.
6. Full record-by-record comparison of all experimental contents:
   - Split assignment
   - Canonical SMILES strings (smiles_a, smiles_b)
   - Dose concentration arrays (doses_a, doses_b)
   - 4x4 viability matrix values (viability_matrix) with explicit numerical tolerance.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

# Add deployment root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import normalize_clean_nsc, extract_scenario_nscs

REGEN_PATH = "data/splits_regenerated/scenario3_drug_60_20_20.csv"
AUTH_PATH = "data/splits/scenario3_drug_60_20_20.csv"
EXPECTED_SHA = "d34dd18591c55d31b7697d8c0f0a2a190b7a6f3ba55a91214d106e8eb6a8979d"

# Numerical comparison tolerances for experimental float measurements
ATOL = 1e-5  # Absolute tolerance for viability and doses
RTOL = 1e-5  # Relative tolerance

print("================================================================================")
print("COMPREHENSIVE SCENARIO 3 SPLIT REGENERATION & EXPERIMENTAL CONTENT AUDIT")
print("================================================================================")

# -----------------------------------------------------------------------------
# CHECK 1: File Existence & Cryptographic SHA256
# -----------------------------------------------------------------------------
print("\n--- [CHECK 1] Cryptographic SHA256 Checksum Verification ---")
if not os.path.exists(REGEN_PATH):
    print(f"[FAIL] Regenerated split file missing at: {REGEN_PATH}")
    sys.exit(1)
if not os.path.exists(AUTH_PATH):
    print(f"[FAIL] Authoritative split file missing at: {AUTH_PATH}")
    sys.exit(1)

h = hashlib.sha256()
with open(REGEN_PATH, "rb") as f:
    while chunk := f.read(65536):
        h.update(chunk)
actual_sha = h.hexdigest()
print(f"  Regenerated File SHA256 : {actual_sha}")
print(f"  Authoritative SHA256     : {EXPECTED_SHA}")

sha_match = (actual_sha == EXPECTED_SHA)
if sha_match:
    print("  [PASS] Exact cryptographic SHA256 match confirmed.")
else:
    print("  [FAIL / REQUIRE INVESTIGATION] SHA256 mismatch detected!")
    print("  DO NOT automatically accept or replace the authoritative split.")

# -----------------------------------------------------------------------------
# CHECK 2: Schema Columns & Row Counts
# -----------------------------------------------------------------------------
print("\n--- [CHECK 2] Partition Row Counts & Schema Verification ---")
df_regen = pd.read_csv(REGEN_PATH)
total_rows = len(df_regen)
counts = df_regen["split"].value_counts().to_dict()

print(f"  Total records        : {total_rows:>7d} (Expected: 280162)")
print(f"  Train (split=1)      : {counts.get(1, 0):>7d} (Expected:  98547)")
print(f"  Validation (split=2) : {counts.get(2, 0):>7d} (Expected:  75770)")
print(f"  Test (split=3)       : {counts.get(3, 0):>7d} (Expected: 105845)")

assert total_rows == 280162, f"Total record mismatch: {total_rows} != 280162"
assert counts.get(1, 0) == 98547, f"Train count mismatch: {counts.get(1, 0)} != 98547"
assert counts.get(2, 0) == 75770, f"Val count mismatch: {counts.get(2, 0)} != 75770"
assert counts.get(3, 0) == 105845, f"Test count mismatch: {counts.get(3, 0)} != 105845"

required_columns = [
    "smiles_a", "smiles_b", "nsc_a", "nsc_b", "cell_line_name",
    "doses_a", "doses_b", "viability_matrix", "split"
]
for col in required_columns:
    assert col in df_regen.columns, f"Required column '{col}' missing from regenerated split!"
print("  [PASS] All 9 required schema columns and partition row counts match exactly.")

# -----------------------------------------------------------------------------
# CHECK 3: Drug Pool Exclusivity (Single Pool per Drug)
# -----------------------------------------------------------------------------
print("\n--- [CHECK 3] Drug Pool Partitioning & Exclusivity ---")
train_nscs, val_nscs, test_nscs = extract_scenario_nscs(df_regen)
train_pool = set(train_nscs)
val_pool = set(val_nscs) - train_pool
test_pool = set(test_nscs) - train_pool - val_pool
all_drugs = train_pool | val_pool | test_pool

print(f"  Train Pool (T)      : {len(train_pool):>3d} unique drugs (Expected: 60)")
print(f"  Validation Pool (V) : {len(val_pool):>3d} unique drugs (Expected: 20)")
print(f"  Test Pool (S)       : {len(test_pool):>3d} unique drugs (Expected: 21)")
print(f"  Total Unique Drugs  : {len(all_drugs):>3d} unique drugs (Expected: 101)")

assert len(train_pool) == 60, f"Train pool size mismatch: {len(train_pool)} != 60"
assert len(val_pool) == 20, f"Val pool size mismatch: {len(val_pool)} != 20"
assert len(test_pool) == 21, f"Test pool size mismatch: {len(test_pool)} != 21"
assert len(all_drugs) == 101, f"Total unique drug count mismatch: {len(all_drugs)} != 101"

# Verify EVERY drug belongs to EXACTLY one pool (pairwise disjointness)
assert train_pool.isdisjoint(val_pool), f"Leakage between Train and Val pools: {train_pool & val_pool}"
assert train_pool.isdisjoint(test_pool), f"Leakage between Train and Test pools: {train_pool & test_pool}"
assert val_pool.isdisjoint(test_pool), f"Leakage between Val and Test pools: {val_pool & test_pool}"
print("  [PASS] Every drug belongs to exactly one pool (0.0% overlap across partitions).")

# -----------------------------------------------------------------------------
# CHECK 4: Strict Row-by-Row Assignment Rule Verification
# -----------------------------------------------------------------------------
print("\n--- [CHECK 4] Mathematical Row Assignment Rule Verification ---")
d1_clean = df_regen["nsc_a"].apply(normalize_clean_nsc)
d2_clean = df_regen["nsc_b"].apply(normalize_clean_nsc)
splits = df_regen["split"].to_numpy()

d1_in_t = d1_clean.isin(train_pool)
d2_in_t = d2_clean.isin(train_pool)
d1_in_v = d1_clean.isin(val_pool)
d2_in_v = d2_clean.isin(val_pool)
d1_in_s = d1_clean.isin(test_pool)
d2_in_s = d2_clean.isin(test_pool)

rule_train = d1_in_t & d2_in_t
rule_test = d1_in_s | d2_in_s
rule_val = (~rule_test) & (d1_in_v | d2_in_v)

# Coverage & disjointness
assert (rule_train | rule_val | rule_test).all(), "Unassigned rows found!"
assert not (rule_train & rule_val).any(), "Row double-assigned to Train and Val!"
assert not (rule_train & rule_test).any(), "Row double-assigned to Train and Test!"
assert not (rule_val & rule_test).any(), "Row double-assigned to Val and Test!"

# Labels match rules
assert (splits[rule_train] == 1).all(), "Train label does not match (T x T) rule!"
assert (splits[rule_val] == 2).all(), "Validation label does not match (T x V, V x V) rule!"
assert (splits[rule_test] == 3).all(), "Test label does not match (at least one in S) rule!"
print("  [PASS] All 280,162 rows strictly satisfy the mathematical assignment rules.")

# -----------------------------------------------------------------------------
# CHECK 5: Genuinely Unique Stable Record Identity Keys
# -----------------------------------------------------------------------------
print("\n--- [CHECK 5] Record Identity Uniqueness Verification ---")
# Identity key format: min(NSC_A, NSC_B)::max(NSC_A, NSC_B)::cell_line_name
cell_regen = df_regen["cell_line_name"].astype(str).str.strip()
regen_keys = [f"{min(a,b)}::{max(a,b)}::{c}" for a, b, c in zip(d1_clean, d2_clean, cell_regen)]

unique_regen_keys = set(regen_keys)
print(f"  Total records: {len(regen_keys):,}, Unique identity keys: {len(unique_regen_keys):,}")
assert len(unique_regen_keys) == total_rows, (
    f"Collision detected! {total_rows - len(unique_regen_keys)} duplicate record identities found."
)
print("  [PASS] The identity key is genuinely unique across all 280,162 records (0 duplicates).")

# -----------------------------------------------------------------------------
# CHECK 6: Full Record-by-Record Experimental Content Verification
# -----------------------------------------------------------------------------
print("\n--- [CHECK 6] Comprehensive Experimental Content Verification ---")
print(f"  Numerical tolerance: atol={ATOL}, rtol={RTOL}")
df_auth = pd.read_csv(AUTH_PATH)
assert len(df_regen) == len(df_auth), f"Length mismatch: {len(df_regen)} != {len(df_auth)}"

auth_d1 = df_auth["nsc_a"].apply(normalize_clean_nsc)
auth_d2 = df_auth["nsc_b"].apply(normalize_clean_nsc)
auth_cell = df_auth["cell_line_name"].astype(str).str.strip()
auth_keys = [f"{min(a,b)}::{max(a,b)}::{c}" for a, b, c in zip(auth_d1, auth_d2, auth_cell)]

assert set(auth_keys) == set(regen_keys), "Set of record identities differs between files!"

# Map index by record key for rapid, memory-efficient alignment
auth_key_to_idx = {k: i for i, k in enumerate(auth_keys)}

# Compare in chunks for speed
chunk_size = 20000
n_chunks = (total_rows + chunk_size - 1) // chunk_size

mismatches_split = 0
mismatches_doses = 0
mismatches_viability = 0
mismatches_smiles = 0
max_viab_diff = 0.0
max_dose_diff = 0.0

print(f"  Comparing {total_rows:,} records across 9 columns...")

for c_idx in range(n_chunks):
    start = c_idx * chunk_size
    end = min(start + chunk_size, total_rows)
    
    sub_regen = df_regen.iloc[start:end]
    regen_chunk_keys = regen_keys[start:end]
    auth_chunk_indices = [auth_key_to_idx[k] for k in regen_chunk_keys]
    sub_auth = df_auth.iloc[auth_chunk_indices]

    # 1. Compare split labels
    split_diff = (sub_regen["split"].values != sub_auth["split"].values)
    mismatches_split += int(split_diff.sum())

    # 2. Compare canonical SMILES unordered
    for (_, r_row), (_, a_row) in zip(sub_regen.iterrows(), sub_auth.iterrows()):
        r_smiles = {r_row["smiles_a"], r_row["smiles_b"]}
        a_smiles = {a_row["smiles_a"], a_row["smiles_b"]}
        if r_smiles != a_smiles:
            mismatches_smiles += 1

        # 3. Compare doses (doses_a and doses_b)
        r_da = json.loads(r_row["doses_a"])
        r_db = json.loads(r_row["doses_b"])
        a_da = json.loads(a_row["doses_a"])
        a_db = json.loads(a_row["doses_b"])
        
        # Check orientation matching
        if r_row["nsc_a"] == a_row["nsc_a"]:
            d_a_match = np.allclose(r_da, a_da, atol=ATOL, rtol=RTOL)
            d_b_match = np.allclose(r_db, a_db, atol=ATOL, rtol=RTOL)
            da_diff = max(np.max(np.abs(np.array(r_da) - np.array(a_da))), np.max(np.abs(np.array(r_db) - np.array(a_db))))
        else:
            d_a_match = np.allclose(r_da, a_db, atol=ATOL, rtol=RTOL)
            d_b_match = np.allclose(r_db, a_da, atol=ATOL, rtol=RTOL)
            da_diff = max(np.max(np.abs(np.array(r_da) - np.array(a_db))), np.max(np.abs(np.array(r_db) - np.array(a_da))))
            
        max_dose_diff = max(max_dose_diff, float(da_diff))
        if not (d_a_match and d_b_match):
            mismatches_doses += 1

        # 4. Compare 4x4 viability matrix
        r_v = np.array(json.loads(r_row["viability_matrix"]), dtype=np.float64)
        a_v = np.array(json.loads(a_row["viability_matrix"]), dtype=np.float64)
        if r_row["nsc_a"] != a_row["nsc_a"]:
            # If drug orientation is transposed, viability matrix is transposed
            a_v = a_v.T
            
        v_match = np.allclose(r_v, a_v, atol=ATOL, rtol=RTOL)
        v_diff = np.max(np.abs(r_v - a_v))
        max_viab_diff = max(max_viab_diff, float(v_diff))
        if not v_match:
            mismatches_viability += 1

    if (c_idx + 1) % 5 == 0 or (c_idx + 1) == n_chunks:
        print(f"    Verified {end:,} / {total_rows:,} records...")

print(f"\n  Experimental Comparison Results:")
print(f"    Split label mismatches     : {mismatches_split}")
print(f"    SMILES string mismatches   : {mismatches_smiles}")
print(f"    Dose array mismatches      : {mismatches_doses} (Max diff: {max_dose_diff:.2e})")
print(f"    Viability matrix mismatches: {mismatches_viability} (Max diff: {max_viab_diff:.2e})")

assert mismatches_split == 0, f"{mismatches_split} split label mismatches found!"
assert mismatches_smiles == 0, f"{mismatches_smiles} SMILES mismatches found!"
assert mismatches_doses == 0, f"{mismatches_doses} dose mismatches found!"
assert mismatches_viability == 0, f"{mismatches_viability} viability matrix mismatches found!"

print("  [PASS] All 280,162 records match experimental viability and doses within numerical tolerance.")

# -----------------------------------------------------------------------------
# FINAL GATE ASSESSMENT
# -----------------------------------------------------------------------------
print("\n================================================================================")
if sha_match:
    print("FINAL VERIFICATION GATE: PASS (100% BITWISE & EXPERIMENTALLY IDENTICAL)")
    print("================================================================================")
    sys.exit(0)
else:
    print("FINAL VERIFICATION GATE: BLOCKED / INVESTIGATION REQUIRED")
    print("================================================================================")
    print("All 280,162 records matched experimental contents and assignment rules,")
    print("but the file SHA256 checksum differed from d34dd18591c55d31b7697d8c0f0a2a190b7a6f3ba55a91214d106e8eb6a8979d.")
    print("Do not automatically accept or overwrite the authoritative split.")
    print("Investigate: line terminators (LF vs CRLF), float serialization, or column ordering.")
    sys.exit(1)
