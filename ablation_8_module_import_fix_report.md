# Ablation 8 module import audit

**Disposition.** The supplied Windows tree imports its own model and passes all 64 tests. The supplied Ablation 8 ZIP contains the same source. The DGX run reported zero items and 11 collection errors because Python could not resolve the top-level name `cancercombo`. The underlying reason on that host remains open. Its directory listing, interpreter search path and deployed file hashes were unavailable.

## Source and transfer evidence

- In the model directory, `find_spec('cancercombo').origin` and `cancercombo.__file__` resolved to `C:\Users\jishn\Downloads\ablication8\doseweave_bio\cancercombo_candidate_c1\cancercombo.py`. The file defines `CancerCombo` and has exactly the lowercase filename used by the callers. Python's search path includes the working directory, and the existing test configuration adds the project root.
- The ZIP member is `ablication8/doseweave_bio/cancercombo_candidate_c1/cancercombo.py`, 6,356 bytes, SHA-256 `b5a2cd9672a70b70747e7d63951b4350527033e8df877490d39c987544c7663a`. All 41 project Python files matched the ZIP byte for byte. All 186 archived project files outside Git metadata were present locally. The archive had no case-folded filename collisions among them.
- The nested repository's HEAD is `514f5ffa92a0808b3a1bb403017c8717447c173e`. The model file is tracked under its exact name and its Git blob matches HEAD (`d6d47b191cb57a5f1790a366a12da348e48a44db`). Its history traces to `bda503b`. The working tree also contains Ablation 8 encoder and config changes relative to HEAD and untracked Python files including the pooling launcher and tests. A checkout of HEAD alone cannot reproduce the archived experiment.
- The before and after source layout is the same. The project root contains the model, config, training/evaluation/prediction scripts and dataset modules. Sibling directories include `blocks/`, `tests/`, `data/`, `checkpoints/`, `corrective_validation/` and `pooling_validation/`. The only deliverable changes are this report and a one-line exception to the existing Markdown ignore rule. Pytest and the application also wrote runtime cache/log entries.
- No model recovery or import edits were needed in this copy. The scripts use flat sibling imports and consistently cased block module names. The project runs from its model directory, where the relative config and data defaults resolve. No package initializer or external search-path override was required. The inspected Python source yielded no hardcoded Windows drive or Linux home/mount path needed for model resolution.

## Architecture and entry points

Runtime identity checks showed that training, evaluation, predictor, scenario exporter and pooling launcher all reference the same local class. The main CLI delegates to these paths. Dataset and config provide inputs and configuration. **Mode selection matters:** the root YAML selects baseline attention. The archived mean variant YAML selects `pooling_mode: mean`, and the study launcher explicitly sets the requested mode.

| Verified configuration | Archived trainable count | Instantiated locally | Difference |
|---|---:|---:|---:|
| Ablation 8 mean | 5,783,304 | 5,783,304 | 0 |
| C1 attention | 5,915,400 | 5,915,400 | 0 |

The shared encoder maps Morgan (1,024) and RDKit (200) inputs to two chemistry tokens, and DTI (2,048) and pathway (16) inputs to two biology tokens. Each stream has shape [batch, 2, 256]. Chemistry uses `tokens.mean(dim=1)`. Biology zeros invalid tokens, sums along dimension 1 and divides by the effective valid count clamped to at least one. The masks incorporate natural availability and training-time modality dropout. Both missing gives zero biology and an exact chemistry-only fallback. Both mean pools are parameter-free.

Chemistry-anchored gated residual fusion produces one 256-dimensional vector per drug. Each drug queries the 300 × 256 cell tokens derived from the ordered 976-gene input through four-head cross-attention with shared keys and values. The conditioned pair has width 512. The heads produce eight Hill parameters. The bivariate Hill solver uses the supplied dose axes and returns [batch, doses A, doses B], including the tested 4 × 4 grid, with zero-dose viability 100 and positive-dose values in (0, 100]. Checkpoint integrity and one-step train/evaluate/predict smoke tests passed in the suite, including both pooling modes. This establishes compatibility for the tested checkpoints.

## Windows verification

| Affected test module | Tests passed in pinned suite |
|---|---:|
| test_cell_line_normalization.py | 7 |
| test_checkpoint_integrity.py | 3 |
| test_corrective_inputs.py | 6 |
| test_drug_cell_attention.py | 7 |
| test_hill_and_model_contracts.py | 8 |
| test_predictor_and_metrics.py | 3 |
| test_preprocessing_and_features.py | 10 |
| test_scalers_and_masking.py | 10 |
| test_splits_and_smoke.py | 3 |
| test_stream_mean_pooling.py | 3 |
| test_training_protocol.py | 4 |

- Ordinary `python -m pytest --collect-only -q tests` collected **64 tests in 3.53 s**, across all 11 modules, with zero errors. The direct class import succeeded.
- Ordinary `python -m pytest -v -ra tests` under the default Windows interpreter collected 64, with 29 passed, 7 failed, 0 skipped and 28 fixture setup errors in 25.59 s. The seven failures reported the strict RDKit guard (expected 2025.09.4, found 2026.03.6). The setup errors reported WinError 5 on the default pytest temporary directory. Neither error occurred during collection.
- The existing corrective environment provided CPython 3.14.7, pytest 9.1.1, CPU PyTorch 2.14.0 and pinned RDKit 2025.09.4. The existing Windows test runner supplied a fresh writable directory per test using the `tmp_path` fixture. The four requested focused modules passed **29/29 in 22.11 s**. The full suite collected **64**, with **64 passed, 0 failed, 0 skipped, 0 setup or collection errors in 52.59 s**. Test selection and assertions were intact.
- Coverage includes known-token arithmetic, all four biology masks, masked gradients, post-dropout fallback, baseline attention parameters, finite training/forward passes, SMILES standardization, fingerprints and descriptors, strict schema/version checks, checkpoint-paired scalers, training-only fitting, gene order, external cell expression and dataset/predictor parity. The pinned run produced no BertzCT mismatch. No dependencies were installed or changed. Production feature caches, scalers, checkpoints, splits and experimental outputs were preserved.

## DGX diagnosis and verification

Run these commands in the active DGX virtual environment from the reported deployment. Capture the output before changing that tree.

```bash
cd ~/ablication8/ablication8/doseweave_bio/cancercombo_candidate_c1
pwd -P
ls -la
find ~/ablication8 -not -path '*/.venv/*' -iname '*cancercombo*' -print
python -c "import importlib.util as u, sys; print(sys.executable, sys.version); print(*sys.path, sep='\n'); print(u.find_spec('cancercombo'))"
sha256sum cancercombo.py
```

If the source is missing or the deployed tree differs, the verified archive can be tested in a fresh directory while preserving existing DGX checkpoints. Place the supplied ZIP at `~/ablication8.zip` and run the following in Bash. The checksum refers to the exact archive inspected here.

```bash
(
  set -e
  cd ~
  echo 'f7e0d678d69dfc051afb82fbcf051c6a7979cb876c81a80dcb19cb1358feae6b  ablication8.zip' | sha256sum -c -
  fresh=$(mktemp -d "$HOME/ablation8-verified.XXXXXXXX")
  unzip -q ablication8.zip -d "$fresh"
  echo "Verified archive extracted to $fresh/ablication8/doseweave_bio/cancercombo_candidate_c1"
)
```

For the fresh-copy check, change to the model directory printed above. For an intact deployment, stay in the original model directory. Run with the project's existing pinned environment:

```bash
python -c "from cancercombo import CancerCombo; print('Import successful')"
python -c "from pathlib import Path; import cancercombo; print(cancercombo.__file__); assert Path(cancercombo.__file__).resolve() == Path('cancercombo.py').resolve()"
python -c "from cancercombo import CancerCombo; from config import load_config; c,_=load_config('pooling_validation/cancercombo_candidate_c1_ablation_mean_pooling/scenario1/seed42/config.yaml'); m=CancerCombo(c); assert c.pooling_mode=='mean'; assert sum(p.numel() for p in m.parameters() if p.requires_grad)==5783304"
python -m pytest --collect-only -q tests
python -m pytest -v tests/test_stream_mean_pooling.py
python -m pytest -v tests/test_corrective_inputs.py
python -m pytest -v tests/test_preprocessing_and_features.py
python -m pytest -v tests/test_scalers_and_masking.py
python -m pytest -v tests
```

**Pending:** Linux DGX execution under the reported Python 3.13.14 and pytest 9.2.0. Only a check on the failing host can distinguish an incomplete transfer, different execution directory or interpreter path configuration and confirm resolution there.
