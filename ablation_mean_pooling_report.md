# Candidate C1 stream mean-pooling ablation

The shared drug encoder contains two modality pools. The variant `cancercombo_candidate_c1_ablation_mean_pooling` replaces both with a uniform mean, reducing trainable parameters by 132,096 (2.23%). All three held-out comparisons are pending. The real-data smoke run establishes pipeline compatibility only.

## Architecture and dimensions

In `blocks/multimodal_drug_encoder.py`, `MultimodalDrugEncoder.forward` stacks tokens along axis 1 within each domain. Chemistry receives encoded Morgan and RDKit vectors. Biology receives encoded DTI and pathway vectors plus their availability masks after the existing modality-dropout step. Each drug uses the same encoder and pooling parameters.

| Stage per drug | Baseline | Mean variant |
|---|---|---|
| Chemistry encoding | Morgan 1024 and descriptors 200 → two [B,256] vectors | Same |
| Biology encoding | DTI 2048 and pathway 16 → two [B,256] vectors | Same |
| Each pool | [B,2,256] → [B,256], diagnostic weights [B,2] | Same |
| Chemistry-anchored gated residual | Chemistry C, biology H and two masks → Z [B,256] | Same |
| Drug–cell cross-attention | Each drug queries 300 learned [B,300,256] cell tokens with four heads → [B,256] | Same |
| Pair, heads and solver | Concatenate conditioned drugs → [B,512] → eight Hill parameters → [B,4,4] on the study grid | Same |

**Baseline.** For each domain separately, the token score is $s_i=v^\top\tanh(W h_i+b)$. The projection is 256 × 256 with bias, followed by a bias-free 256-to-1 linear map. Its vector $v$ scores the projected token. Chemistry uses $a_i=\exp(s_i)/\sum_j\exp(s_j)$ and returns $\sum_i a_i h_i$. Biology subtracts the maximum valid score before exponentiation, sets invalid numerators to zero and adds $10^{-8}$ to the denominator. It zeroes invalid token values before summing and returns zero if both tokens are missing.

**Mean.** Chemistry returns $(M+R)/2$ using `tokens.mean(dim=1)`. For biology let $V$ be the set of positive effective masks. For nonempty $V$, the result is $\sum_{i\in V} h_i/|V|$. With one valid token, that token passes through exactly. With zero valid tokens the output and both diagnostic weights are zero, and gated fusion returns chemistry alone. Invalid values are masked before summation. The gradient of the pooled vector with respect to each valid input is the identity divided by the valid count.

| Trainable parameters | Attention | Mean | Reduction |
|---|---:|---:|---:|
| Chemistry pool | 66,048 | 0 | 66,048 |
| Biology pool | 66,048 | 0 | 66,048 |
| All other components | 5,783,304 | 5,783,304 | 0 |
| **Total** | **5,915,400** | **5,783,304** | **132,096** |

Each scorer contributes $256^2+256+256$ parameters. Counts come from instantiated models using the repository dimensions. The two drugs share these parameters. Separate snapshots and counts are in `pooling_validation/<variant>/scenario1/seed42/`.

## Implementation changes

- `blocks/multimodal_drug_encoder.py` adds parameter-free `StreamMeanPooling` and selects the two active modules at construction. Both original attention classes and their parameter names remain available.
- `config.py` and `config.yaml` select attention by default, including for configs that omit the field. Invalid modes raise an error on model construction.
- `train.py` reserves fresh checkpoint storage for new mean runs and logs the already-computed validation loss per epoch. `evaluate.py` distinguishes mean checkpoints in architecture/config provenance, preserves the historical attention config digest and returns full-precision validation/test metrics and test inference-loop time.
- `run_pooling_study.py` derives each run from the same YAML, varies the requested pooling mode and paired seed, and redirects artifacts to a fresh directory. It calls the existing trainer, evaluator and prediction exporter. Each result includes training wall time, test inference-loop time and test surface count. Inference time includes loading batches, device transfers, model execution and prediction collection. It excludes metric calculation. Training wall time includes setup and best-checkpoint restoration.
- `tests/test_stream_mean_pooling.py` checks arithmetic, masks, permutation invariance, gradients and the surviving parameter inventory. `tests/test_splits_and_smoke.py` runs the checkpoint/evaluation/predictor smoke test in both modes. `.gitignore` makes this report trackable.
- `pooling_validation/` holds the generated configuration and count artifacts. The model and test data use the original encoders, dropout, fusion, cross-attention, Hill heads and solver. Historical checkpoints with a different strict code-revision fingerprint still require their matching source revision. Run both arms on this revision for the comparison.

## Validation

At seed 42, the default model's complete state dictionary and its full predicted response on a two-sample input matched the pre-edit encoder from Git revision `514f5ff` exactly. All three local split CSV hashes matched their committed Git LFS objects. The experiment launcher also refused a duplicate output directory during validation.

The known-tensor tests cover chemistry weights of 1/2 and all four biology availability patterns. They use masked NaN and infinity, check the exact gradients for valid and invalid tokens, and permute tokens and their corresponding masks together. The full-model smoke test exercises an optimizer step, strict checkpoint reload, validation metrics and online prediction.

A separate Scenario 1 smoke run used the actual feature stores, the first 128 training surfaces, 32 validation surfaces, seed 42 and a single optimizer step. The mean model completed the epoch and restored its best checkpoint. The existing exporter then loaded this checkpoint and wrote eight held-out surfaces to CSV and Excel. These sample and epoch limits applied only to smoke validation.

The local Python environment uses CPU-only PyTorch 2.14.0 and RDKit 2026.03.6. The repository pins RDKit 2025.09.4. The local test run used a fresh writable temporary directory per test because the standard pytest temporary-directory ACL denied access. The full suite finished with **56 passed, 2 failed**. Both pooling modes passed the end-to-end smoke test, including finite gradients throughout the model and a nonzero drug?cell query-projection gradient. The two failures were:

- `test_in_repo_implementation_parity_and_dataset_vs_predictor_6_modalities` observed differences between scaled, cached descriptors and descriptors generated by the live predictor.
- `test_all_101_drugs_precomputed_vs_live_parity_raw_imputed_scaled` observed a mismatch between raw cached and live descriptors before scaling.

The feature store records RDKit 2025.09.4. The version discrepancy is a plausible explanation. Causality has not been verified under the pinned version. The dependency download was declined. The cached data, chemistry code and test tolerances were left intact.

## Reproduce the paired study

Run from `doseweave_bio/cancercombo_candidate_c1` with the repository requirements, pinned RDKit and a CUDA-enabled PyTorch build on the training host. For a single matched pair:

```sh
python -m pytest -q
python run_pooling_study.py --mode attention --scenario 1 --seed 42
python run_pooling_study.py --mode mean --scenario 1 --seed 42
```

For a three-seed study across all scenarios, use this PowerShell command on a fresh output root. Seeds 43 and 44 are proposed replications of the repository's seed 42 protocol.

```powershell
foreach ($scenario in 1..3) {
    foreach ($seed in 42..44) {
        foreach ($mode in "attention","mean") {
            python run_pooling_study.py --mode $mode --scenario $scenario --seed $seed --output-root paired_study
            if ($LASTEXITCODE -ne 0) { throw "Run failed for $mode, scenario $scenario, seed $seed" }
        }
    }
}
```

Each invocation trains, evaluates the best validation-RMSE checkpoint, and exports test predictions. The directory `<output-root>/<variant>/scenario<N>/seed<S>/` holds the YAML snapshot, parameter counts, checkpoints and preprocessing artifacts, training/evaluation/export logs, `results.json`, and prediction CSV/XLSX files. The runner rejects existing directories. The saved YAML and checkpoint also work with the native evaluator, for example:

```powershell
$run = "paired_study/cancercombo_candidate_c1_ablation_mean_pooling/scenario1/seed42"
python evaluate.py --config "$run/config.yaml" --checkpoint "$run/checkpoints/cancercombo_best.ckpt" --scenario 1
```

Both arms inherit AdamW, learning rate 0.0001, batch size 128, maximum 500 epochs, ReduceLROnPlateau, and early stopping on validation RMSE with patience 40. Ranking and data-loader seeds default to the run seed plus 1000 and 2000 respectively. The baseline stochastic initialization protocol is preserved. Removing scorer initialization changes subsequent random draws, so equal run seeds do not imply identical initial tensors for every common layer.

## Held-out results and interpretation

| Repository scenario | Training / validation / test surfaces in split CSV | Attention test metrics | Mean test metrics | Paired difference |
|---|---:|---|---|---|
| 1 · Unseen drug combinations | 150,893 / 50,244 / 50,545 | Pending | Pending | Pending |
| 2 · Unseen cell lines | 152,377 / 50,444 / 48,861 | Pending | Pending | Pending |
| 3 · Unseen drugs | 91,194 / 67,966 / 92,522 | Pending | Pending | Pending |

Scenario 3 uses the repository's cumulative drug partition. Each test pair contains at least one held-out drug and may also contain a previously seen partner.

For each scenario report MSE, RMSE, MAE, Pearson, Spearman and R² from full-precision evaluator results. Report each arm's mean and sample standard deviation over the same completed seeds, and compute each mean-minus-attention difference within a seed before aggregation. Report training wall time, test inference time per surface, epoch of best validation RMSE, epochs executed, and training/validation losses alongside these metrics. All full-run values remain pending.

The installed software could run smoke validation, but the pinned chemistry environment and a CUDA-enabled PyTorch runtime were unavailable for the full paired study. The observed result is a 2.23% reduction in model size at the same representation dimensions. Predictive accuracy, convergence, between-seed variability and the effect of learned weighting on generalization remain undetermined.
## Independent feature-use audit

**Verdict.** The mean-pooling architecture uses the intended features during training and cached evaluation. Online SMILES prediction exhibits a reproducible descriptor mismatch in the available environment. The affected values reach the response surface. This is a shared preprocessing issue in the C1 pipeline. A paired comparison using the identical cache in both arms can still address the pooling question.

| Check | Evidence |
|---|---|
| Molecule identity and fingerprints | Across all 95 distinct NSC/SMILES pairs in Scenario 1, all passed the predictor identity check and matched the stored 1024 fingerprint bits exactly. The other two splits contain the same 95 drug IDs. The common code preserves protected metal-containing structures and otherwise chooses the largest preferred organic fragment and uncharges it. The radius-2 fingerprint omits chirality. These are representation choices shared by both arms. |
| Descriptor parity | Compared all 200 raw coordinates and the Scenario 1 scaled values for every drug, using exact equality and matched NaNs. BertzCT differed for 95/95 drugs and NumHAcceptors for 24/95. The other 198 descriptor coordinates matched. The maximum absolute difference after scaling was 0.41304. Identical descriptor names and order therefore do not certify numerical parity. |
| Effect on predictions | Sampled 32 held-out Scenario 1 rows with pandas random_state=42. Passed each row through DrugComboDataset and SynergyPredictor.predict with the same CPU mean-pooling smoke checkpoint in evaluation mode. A forward pre-hook compared all 15 input tensors at model entry. Only the two descriptor tensors differed on each row. All 32 response matrices changed. The median of the per-surface maximum absolute differences was 0.16048 viability points, and the largest was 4.98036. This isolates a numerical input effect on one checkpoint. Accuracy and bias require evaluation against targets on trained models. |
| Scaler isolation | fit_scenario_scaler fits imputation and scaling on unique training NSCs. The stored scenario scalers loaded against their training NSC hashes, with 95, 95 and 57 training drugs respectively. Validation and export consume the fitted scaler. Online inference applies it to freshly generated descriptors. |
| Biology inputs | The current splits have DTI and pathway vectors for all 95 drugs. Each modality has 95 finite, nonzero row vectors, with 95 distinct DTI vectors and 94 distinct pathway vectors. Only indexed embedding columns enter the model. The file-level annotation counts are metadata. The older missingness diagnostic uses a different cohort and cannot describe these splits. Training modality dropout still exercises unavailable-token handling. |
| Pathway information | PCA of centered, scenario-scaled pathway vectors for unique training drugs gives 90.57%, 90.57% and 89.56% of variance in PC1. A 16-coordinate pathway vector therefore carries substantial redundancy. A pooling weight of one half cannot be interpreted as half of the biological evidence. The supplied embedding tables alone do not establish upstream training provenance or rule out upstream leakage. |
| Cell context and pairs | All active split cell labels resolved to the expression store. No identical 976-value expression profile appeared across Scenario 2 partitions. Across all three split files, every stored pair obeyed the predictor's alphabetical drug order. On the 32-row paired probe the cell, both dose vectors, DTI, pathway and masks matched exactly. Dataset ingestion converts M to micromolar. Prediction requires explicit units and restores caller order after canonicalization. |
| Actual use of inputs | On the first 32 Scenario 1 rows, differentiated the mean of the positive-dose subgrid with respect to inputs. In evaluation mode, both drugs' fingerprints, descriptors, DTI, pathway, doses and the cell expression had nonzero gradients on every row. In training mode at seed 42, all chemistry and cell inputs had nonzero gradients, and DTI/pathway gradients were present on subsets as expected with modality dropout. Local sensitivity establishes connectivity. Biological importance and out-of-sample benefit still require trained comparisons. All three dedicated mean-pooling unit tests passed on rerun. |

**Prediction safeguards.** The demonstration CLI silently substitutes a random expression profile if its GEX file is missing and uses the first profile if MCF7 is absent. MCF7 is present in the audited file, so neither fallback explains the measured differences. The predictor also accepts a finite 976-vector without gene labels. Its optional gene-name check should be used on external profiles, together with confirmation that the expression scale matches training. In-memory biological stores and caller-supplied vectors likewise need verified feature ordering and provenance.

**Reviewer disposition.** Retain the existing stored features for both experimental arms. Re-run the 95-drug parity comparison in the original RDKit environment, then repeat the end-to-end input and output comparison before quantitative claims about online prediction. If discrepancies persist, investigate feature-store generation history before changing either arm. Use an explicit cell profile for scientific prediction. Report the joint effect of replacing the chemistry and biology pooling scorers on held-out viability surfaces. The present experiment cannot attribute the effect to a single stream, infer a specific pathway mechanism, or establish pharmacological synergy from a viability prediction alone.

## Corrective revalidation

The subsequent controlled RDKit replay resolved the descriptor and online-prediction discrepancies recorded above. With RDKit 2025.09.4, all 95 drugs matched on every fingerprint bit and all 200 descriptors, before scaling and after applying each of the three scenario scalers. The original Scenario 1 smoke checkpoint produced identical values for all 15 model input tensors and all 32 sampled viability surfaces. The newer RDKit build is now rejected. Scientific prediction requires verified expression ordering and an identified training-scale profile. Evaluation and export use the scaler paired with the requested checkpoint.

The corrected CPU suite passed all 64 tests. Full DGX performance comparisons and Scenario 2/3 checkpoint replays remain pending. The linked report includes the conditions, replication commands, gradient measurements and the limits of interpreting computation as biological evidence. [Corrective audit report](ablation_8_corrective_audit_report.md)
