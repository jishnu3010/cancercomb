# CancerCombo Architecture (Active Candidate C1 Specification)

**Top-Level Module:** `cancercombo.py` (`CancerCombo`, `5,915,400` parameters; historical pre-cleanup count `14,010,520` / `14,010,120`)  
**Configuration:** `config.yaml` parsed via `config.py` (`ModelConfig`)

---

## 1. End-to-End Forward Pipeline

```text
Drug A: (Morgan 1024-D, RDKit 200-D, DTI 2048-D, Pathway 16-D, m_DTI, m_Pathway)
  └─► ONE Shared MultimodalDrugEncoder (blocks/multimodal_drug_encoder.py) ─► Z_A (B, 256)

Drug B: (Morgan 1024-D, RDKit 200-D, DTI 2048-D, Pathway 16-D, m_DTI, m_Pathway)
  └─► SAME Shared MultimodalDrugEncoder                                      ─► Z_B (B, 256)

Cell Line GEX (976-D)
  └─► CellLineEncoder (blocks/cell_encoder.py) ─► 300 learned cell-line latent tokens (B, 300, 256)

Drug-Cell Cross-Attention (blocks/drug_cell_attention.py):
  H_A, H_B = drug_cell_attn.forward_pair(Z_A, Z_B, cell_emb)  # (B, 256) each; shared K/V, separate Q_A & Q_B

Pair Concatenation (cancercombo.py):
  pair_rep = torch.cat([H_A, H_B], dim=1)  # (B, 512)

8 Prediction Heads (blocks/prediction_heads.py):
  pair_rep ─► (e1, e2, e3, log_c1, log_c2, h1, h2, alpha)  # each (B, 1)

Differentiable Bivariate Hill Solver (blocks/hill_equation.py, e0 = 100.0):
  (doses_a, doses_b, e1..alpha) ─► Y_pred = Y_Hill  # (B, M, N), bias-free
```

---

## 2. Shared Multimodal Drug Encoder (`blocks/multimodal_drug_encoder.py`)

A single `self.drug_encoder = MultimodalDrugEncoder(config)` (`cancercombo.py`) processes both Drug A and Drug B identically:

1. **Chemistry Branch (`blocks/morgan_encoder.py`, `blocks/descriptor_encoder.py`):**
   - `M = morgan_enc(morgan)` (`1024 -> 256`) and `R = descriptor_enc(rdkit)` (`200 -> 256 -> 256`, no input `LayerNorm(200)` on already train-only standardized descriptors).
   - `ChemistryAttentionPooling` pools `[M, R]` via learned attention softmax weights into `C` (`(B, 256)`).
2. **Biology Branch (`DTIEncoder`, `PathwayEncoder`):**
   - `T = dti_enc(dti)` (`2048 -> 1024 -> 512 -> 256`) and `P = pathway_enc(pathway)` (`16 -> 256`).
   - *Pathway collinearity note:* On Scenario 3 training drugs (`n = 57`), raw `16`-D pathway vectors have `PC1 = 99.4048%` and standardized vectors have `PC1 = 89.9647%`, `PC2 = 8.0252%`, mean `|r| = 0.8658`. High explained variance and feature correlation indicate redundancy in the pathway representation. They do not independently establish predictive usefulness or lack of biological information. Predictive contribution requires controlled ablation experiments.
   - `_apply_modality_dropout(m_DTI, m_Pathway)` (`config.yaml`): active only when `self.training == True`, using `both_biology_dropout = 0.10`, `dti_modality_dropout = 0.20`, `pathway_modality_dropout = 0.20` (separated from `pathway_encoder_dropout = 0.20` in `PathwayEncoder`; preserving `0.0 -> 0.0`).
   - `BiologyAttentionPooling`: excludes masked scores before max subtraction and before exponentiation (`torch.exp` computed only on valid entries, `torch.where(both_missing, 0, B)`, plus `torch.where` guards on `T, P`) so extreme positive or negative scores never cause `inf * 0 -> NaN`. Missing/dropped modalities receive exact `0.0` weight and zero gradient.
3. **Chemistry-Anchored Gated Fusion (`ChemistryAnchoredGatedFusion`):**
   $$B_{\text{tilde}} = W_B B + b_B, \qquad g = \sigma\bigl(W_g [C; B; m_{\text{DTI}}; m_{\text{Pathway}}] + b_g\bigr), \qquad Z = C + g \odot B_{\text{tilde}}$$
   When both biological masks are `0`, `B = 0`, `B_tilde = 0`, and `Z` collapses strictly to `C` (`Z == C`).

---

## 3. Cell-Line Expression Encoder & Drug-Cell Conditioning

- **Cell-Line Expression Encoder (`CellLineEncoder`, `blocks/cell_encoder.py`):** The Cell-Line Expression Encoder transforms the 976-dimensional cell-line gene-expression vector into 300 learned latent tokens, each with a 256-dimensional representation (`expression_to_token_scores`: `Linear(976, 300)` -> `token_score_projection`: `ReLU -> Dropout -> Linear(300, 300) -> LayerNorm(300)`, multiplied elementwise by `cell_token_embeddings` `(300, 256)` to emit `(B, 300, 256)`). These tokens provide learned contextual representations of the cell line and are subsequently used by the drug-cell cross-attention mechanism.
  - The 300 tokens are learned latent representations; they are **not** mapped to 300 known biological pathways.
  - No explicit Reactome pathway membership matrix, pathway-specific gene aggregation, or pathway hierarchy is implemented in this component.
  - Attention over these tokens must not be interpreted as pathway-specific biological attention without additional validation.
- **`DrugCellCrossAttention` (`blocks/drug_cell_attention.py`):** Shared 4-head cross-attention (`d_model = 256`, `head_dim = 64`, `527,104` params) with Pre-LN residual structure (`x = norm1(q + attn_out)`, `out = x + ffn(norm2(x))`) and configurable FFN hidden layer (`d_ff = 512` wired from `config.d_ff`, `256 -> 512 -> 256` without internal LayerNorm). `forward_pair(Z_A, Z_B, cell_emb)` projects `K, V` from `cell_emb` once (`project_cell_kv`) and computes separate `Q_A` and `Q_B` attention outputs, emitting independent `cond_a` and `cond_b` (`(B, 256)`).
- Pair representation uses ordered concatenation `torch.cat([cond_a, cond_b], dim=1)` (`(B, 512)`).

---

## 4. Prediction Heads (`blocks/prediction_heads.py`)

`CancerComboPredictionHeads` contains 8 independent `DeepSynBaPredictionHead` 3-block progressive MLPs (`512 -> 256 -> 128 -> 64 -> 1`, configured via `prediction_head_emb_size: 256`; `173,441` params/head, `1,387,528` total head params; historical `1024`-wide variant had `9,482,248` head params) transformed through shared `squash(raw, lo, hi) = lo + (hi - lo) * torch.sigmoid(raw)`:

| Parameter(s) | Config Bounds (`config.yaml`) | Range | Special Constraints / Initialization |
|---|---|---|---|
| `e1`, `e2`, `e3` | `e_min: 0.0`, `e_max: 1.0` | `(0.0, 1.0)` | `__init__` enforces finite `0.0 <= e_min < e_max`; `raw = 0` maps cleanly to `0.5` |
| `log_c1`, `log_c2` | `c_min: 1.0e-6`, `c_max: 1.0e3` | `(ln(1e-6), ln(1e3))` | In µM log-space; enforces `0 < c_min < c_max` |
| `h1`, `h2` | `h_min: 0.1`, `h_max: 10.0` | `(0.1, 10.0)` | Enforces `h_min < h_max` |
| `alpha` | `alpha_min: 1.0e-4`, `alpha_max: 100.0` | `(1.0e-4, 100.0)` | Final linear layer weight zero-initialized and bias set to `logit((1 - alpha_min)/(alpha_max - alpha_min))` so initial `alpha ≈ 1.0` for all inputs |

---

## 5. Differentiable Bivariate Hill Solver (`blocks/hill_equation.py`)

`CancerCombo` instantiates `self.hill_solver = BivariateHillSolver(e0=100.0)` (`cancercombo.py`). Zero-dose masking sets $w_B = 0$ if $x_1 = 0$, $w_C = 0$ if $x_2 = 0$, and $w_D = 0$ if either dose is zero ($x_1 = 0$ shifted to `1e-6` prior to `log` under mask protection). Using log-sum-exp stabilization ($M = \max\{\text{term}_A, \text{term}_B, \text{term}_C, \text{term}_D\}$):

$$Y_{\text{Hill}}(x_1, x_2) = e_0 \cdot \frac{w_A + w_B e_1 + w_C e_2 + w_D (\alpha e_3)}{w_A + w_B + w_C + w_D \alpha}$$

- **Exact zero-dose control:** At $(x_1, x_2) = (0, 0)$, $w_B = w_C = w_D = 0 \implies Y_{\text{Hill}}(0, 0) = 100.0$.
- **Attainable range:** $(0.0, 100.0]$ for finite doses and $e_k \in (0, 1)$, matching the physical inhibition-domain Bivariate Hill formulation.
- **Direct output:** Active `CancerCombo.forward()` returns `y_pred = Y_Hill` directly with zero post-clipping or batch-wise `/ 100.0` rescaling.

---

## 6. Loss Function (`losses.py`)

`CancerComboLoss(rank_lambda=1.0, num_ranking_pairs=256)` computes:
$$\mathcal{L} = \text{MSE}(Y_{\text{pred}}, Y_{\text{true}}) + 1.0 \cdot \mathcal{L}_{\text{rank}}(Y_{\text{pred}}, Y_{\text{true}})$$
using dense masked pairwise margin ranking over `256` sampled grid well pairs in training (and exhaustive deterministic pairs during evaluation).
