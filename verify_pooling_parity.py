"""Revalidate the original C1 feature store and the 32-surface parity probes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import torch

from config import RAW_FEATURE_STORE_PATH, SCENARIO_CONFIG, load_config
from cancercombo import CancerCombo
from dataset import (DrugComboDataset, extract_scenario_nscs, load_descriptor_scaler,
                     load_dti_embeddings, load_nci60_gex, load_pathway_embeddings,
                     load_precomputed_drug_features, parse_dataframe_to_records, lookup_cell_line_gex)
from gene_schema import get_authoritative_gene_names
from predictor import SynergyPredictor, validate_nsc_smiles_consistency
from preprocessor import get_shared_preprocessor, standardize_smiles_string


def sha(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def descriptor_rows(names, cached, fresh, stage):
    mismatch = ~np.isclose(cached, fresh, rtol=0, atol=0, equal_nan=True)
    for j, name in enumerate(names):
        delta = np.abs(cached[:, j].astype(float) - fresh[:, j])
        finite = delta[np.isfinite(delta)]
        yield dict(stage=stage, descriptor=name, mismatched_drugs=int(mismatch[:, j].sum()),
                   max_abs=float(finite.max()) if finite.size else None,
                   mean_abs=float(finite.mean()) if finite.size else None,
                   atol=0, rtol=0, status="FAIL" if mismatch[:, j].any() else "PASS")


def audit(checkpoint, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    raw = load_precomputed_drug_features(RAW_FEATURE_STORE_PATH)
    pre = get_shared_preprocessor(1024, 2, 200)
    gx = load_nci60_gex()
    dt, pw = load_dti_embeddings(), load_pathway_embeddings()
    summary = dict(rdkit=rdkit.__version__, checkpoint_sha256=sha(checkpoint),
                   feature_store_sha256=sha(RAW_FEATURE_STORE_PATH), splits={})
    scenario = torch.load(checkpoint, map_location="cpu", weights_only=False)["scenario"]
    cfg, _ = load_config()
    counts = {}
    for mode in ("attention", "mean"):
        cfg.pooling_mode = mode
        counts[mode] = sum(p.numel() for p in CancerCombo(cfg).parameters() if p.requires_grad)
    summary["trainable_parameters"] = counts
    reference = pd.read_csv("molecular_standardization_audit.csv", dtype={"NSC": str}).set_index("NSC")
    drug_rows = []
    rows = []
    for number, path in SCENARIO_CONFIG.items():
        frame = pd.read_csv(path, dtype={"nsc_a": str, "nsc_b": str})
        train_ids = extract_scenario_nscs(frame)[0]
        scaler_dir = checkpoint.parent if number == scenario else Path("checkpoints/drugcell_crossattention")
        scaler = load_descriptor_scaler(str(scaler_dir / f"descriptor_scaler_s{number}.npz"), train_ids)
        scaler.validate_pathway_scaler()
        info = dict(train_drugs=len(train_ids), split_sha256=sha(path))
        summary["splits"][number] = info
        if number == 2:
            sets = [{lookup_cell_line_gex(c, gx).tobytes() for c in group.cell_line_name.unique()}
                    for _, group in frame.groupby("split")]
            info["expression_overlap"] = [len(sets[a] & sets[b]) for a,b in ((0,1),(0,2),(1,2))]
        pairs = pd.concat([frame[[f"nsc_{s}", f"smiles_{s}"]].set_axis(["id", "smiles"], axis=1)
                           for s in ("a", "b")]).drop_duplicates().sort_values("id")
        assert len(pairs) == pairs.id.nunique() == 95
        original, fresh = [], []
        fingerprint_mismatches = 0
        for n, smiles in pairs.itertuples(index=False):
            validate_nsc_smiles_consistency(n, smiles)
            fp, desc = pre.generate_molecular_features(smiles, raise_on_invalid=True)
            fingerprint_mismatches += int(not np.array_equal(fp, raw[n]["morgan"].numpy()))
            standardized, _ = standardize_smiles_string(smiles)
            expected_smiles = reference.loc[n, "Standardized_SMILES"]
            cached_desc = raw[n]["descriptors"].numpy()
            if number == 1:
                drug_rows.append(dict(nsc=n, identity_valid=True, protected_metal=reference.loc[n, "Protected_Metal"],
                                      standardized_smiles_match=standardized == expected_smiles,
                                      differing_bits=int(np.count_nonzero(fp != raw[n]["morgan"].numpy())),
                                      differing_raw_values=int((~np.isclose(desc, cached_desc, atol=0, rtol=0, equal_nan=True)).sum())))
            original.append(raw[n]["descriptors"].numpy())
            fresh.append(desc)
        info["fingerprint_mismatches"] = fingerprint_mismatches
        a, b = np.stack(original), np.stack(fresh)
        # Independently apply the saved TRAIN statistics in the documented order.
        sanitized = np.clip(np.where(np.isinf(a), np.nan, a), -1e6, 1e6)
        imputed = np.where(np.isnan(sanitized), scaler.median_vec, sanitized)
        expected = np.clip((imputed - scaler.mean_vec) / scaler.std_vec, -10., 10.)
        np.testing.assert_array_equal(expected, scaler.transform(a))
        if number == 1:
            rows.extend(descriptor_rows(pre.descriptor_names, a, b, "raw"))
        rows.extend(descriptor_rows(pre.descriptor_names, scaler.transform(a), scaler.transform(b), f"scaled_s{number}"))
        if number == scenario:
            held = parse_dataframe_to_records(frame[frame.split == 3].sample(32, random_state=42), gx)
            first = parse_dataframe_to_records(frame.head(32), gx)
            pred = SynergyPredictor(str(checkpoint), device="cpu", dti_store=dt, pathway_store=pw)
            assert pred.config.pooling_mode == "mean"
            ds_args = dict(cell_line_features=gx, drug_feature_store=raw, descriptor_scaler=scaler,
                           dti_store=dt, pathway_store=pw)
            data = DrugComboDataset(held, **ds_args)
            differences, surface_diffs = {}, []
            for i, record in enumerate(held):
                inputs = {k:v.unsqueeze(0) for k,v in data[i].items() if k != "viability"}
                with torch.no_grad():
                    cached = pred.model(**inputs)[0][0].numpy()
                def capture(model, args, kwargs):
                    assert inputs.keys() == kwargs.keys()
                    for key, val in kwargs.items():
                        differences.setdefault(key, []).append((val - inputs[key]).abs().flatten().numpy())
                hook = pred.model.register_forward_pre_hook(capture, with_kwargs=True)
                try:
                    y = pred.predict(record["smiles_a"], record["smiles_b"], gx[record["cell_line_name"]],
                                     record["doses_a"], record["doses_b"], doses_unit="M",
                                     nsc_a=record["nsc_a"], nsc_b=record["nsc_b"],
                                     cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names())
                finally:
                    hook.remove()
                surface_diffs.append(np.abs(cached-y["predicted_viability_matrix"]))
            dy = np.stack(surface_diffs).astype(float)
            dx = np.concatenate([np.concatenate(vals) for vals in differences.values()]).astype(float)
            summary["parity"] = dict(mismatched_input_types=[k for k,v in differences.items() if np.any(v)],
                                      input_max=dx.max(), input_mean=dx.mean(), changed_surfaces=int(dy.any(axis=(1,2)).sum()),
                                      viability_max=dy.max(), viability_mean=dy.mean(), viability_rms=np.sqrt((dy**2).mean()),
                                      median_surface_max=np.median(dy.max(axis=(1,2))))
            grads = {}
            for phase in ("eval","train"):
                torch.manual_seed(42)
                pred.model.train(phase == "train")
                batch = next(iter(torch.utils.data.DataLoader(DrugComboDataset(first, **ds_args), batch_size=32)))
                inputs = {k:v.requires_grad_() for k,v in batch.items() if k != "viability"}
                pred.model(**inputs)[0][:,1:,1:].mean().backward()
                grads[phase] = {}
                for k,v in inputs.items():
                    if "_m_" in k:
                        continue
                    g = v.grad.flatten(1)
                    assert torch.isfinite(g).all()
                    grads[phase][k] = [float(g.norm()), int(g.any(dim=1).sum())]
            summary["gradient_l2_and_nonzero_rows"] = grads
    with (output/"drugs.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=drug_rows[0].keys())
        writer.writeheader()
        writer.writerows(drug_rows)
    with (output/"descriptors.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output/"summary.json").write_text(json.dumps(summary, indent=2))
    return all(r["standardized_smiles_match"] for r in drug_rows) and not any(r["status"] == "FAIL" for r in rows) and not summary["parity"]["changed_surfaces"] and not summary["parity"]["mismatched_input_types"] and all(not s["fingerprint_mismatches"] for s in summary["splits"].values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.checkpoint, args.output) else 1)
