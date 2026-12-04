import dataclasses
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from blocks.drug_cell_attention import DrugCellCrossAttention
from cancercombo import CancerCombo
from config import load_config


def _legacy_forward_no_kv_share(module: DrugCellCrossAttention, drug_emb: torch.Tensor, cell_emb: torch.Tensor) -> torch.Tensor:
    """Reference pre-fix forward with original LayerNorm placement and independent K/V projections."""
    B = drug_emb.size(0)
    q = drug_emb.unsqueeze(1)
    Q = module.q_proj(q).view(B, 1, module.n_heads, module.head_dim).transpose(1, 2)
    K = module.k_proj(cell_emb).view(B, -1, module.n_heads, module.head_dim).transpose(1, 2)
    V = module.v_proj(cell_emb).view(B, -1, module.n_heads, module.head_dim).transpose(1, 2)

    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(module.head_dim)
    attn_weights = torch.softmax(scores, dim=-1)
    attn_out = torch.matmul(attn_weights, V)
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, module.d_model)
    attn_out = module.out_proj(attn_out)

    x = module.norm1(q + attn_out)
    # Emulate legacy LayerNorm(FFN(x)) + x using norm2 as post-FFN norm
    out = module.norm2(module.ffn(x)) + x
    return out.squeeze(1)


def _legacy_shared_kv_forward_pair(
    module: DrugCellCrossAttention, drug_a: torch.Tensor, drug_b: torch.Tensor, cell_emb: torch.Tensor
):
    """Shared-K/V version of the pre-LayerNorm-fix forward to verify pure K/V-sharing equivalence."""
    K, V = module.project_cell_kv(cell_emb)

    def _run_one(drug_emb: torch.Tensor) -> torch.Tensor:
        B = drug_emb.size(0)
        q = drug_emb.unsqueeze(1)
        Q = module.q_proj(q).view(B, 1, module.n_heads, module.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(module.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, module.d_model)
        attn_out = module.out_proj(attn_out)
        x = module.norm1(q + attn_out)
        out = module.norm2(module.ffn(x)) + x
        return out.squeeze(1)

    return _run_one(drug_a), _run_one(drug_b)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_cross_attention_output_shapes_and_finiteness(batch_size: int):
    torch.manual_seed(0)
    attn = DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=512, dropout=0.2)
    attn.eval()

    drug_a = torch.randn(batch_size, 256)
    drug_b = torch.randn(batch_size, 256)
    cell_emb = torch.randn(batch_size, 300, 256)

    cond_a, cond_b = attn.forward_pair(drug_a, drug_b, cell_emb)
    assert cond_a.shape == (batch_size, 256)
    assert cond_b.shape == (batch_size, 256)
    assert torch.isfinite(cond_a).all()
    assert torch.isfinite(cond_b).all()

    # Verify attention weights are finite and sum to 1.0 across the 300 cell tokens
    with torch.no_grad():
        K, _ = attn.project_cell_kv(cell_emb)
        Q = attn.q_proj(drug_a.unsqueeze(1)).view(batch_size, 1, 4, 64).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(64)
        weights = torch.softmax(scores, dim=-1)
    assert weights.shape == (batch_size, 4, 1, 300)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, 4, 1), atol=1e-6)


def test_cross_attention_structure_and_gradients():
    torch.manual_seed(1)
    attn = DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=512, dropout=0.2)
    attn.train()

    # Pre-LN structure: norm1, norm2, and FFN has no LayerNorm inside Sequential
    assert isinstance(attn.norm1, nn.LayerNorm)
    assert isinstance(attn.norm2, nn.LayerNorm)
    assert not any(isinstance(layer, nn.LayerNorm) for layer in attn.ffn)
    assert len(attn.ffn) == 4
    assert attn.ffn[0].in_features == 256 and attn.ffn[0].out_features == 512
    assert attn.ffn[3].in_features == 512 and attn.ffn[3].out_features == 256
    assert sum(p.numel() for p in attn.parameters()) == 527_104

    drug_a = torch.randn(3, 256, requires_grad=True)
    drug_b = torch.randn(3, 256, requires_grad=True)
    cell_emb = torch.randn(3, 300, 256, requires_grad=True)

    cond_a, cond_b = attn.forward_pair(drug_a, drug_b, cell_emb)
    loss = (cond_a.pow(2).sum() + cond_b.pow(2).sum())
    loss.backward()

    for tensor_name, tensor in [("drug_a", drug_a), ("drug_b", drug_b), ("cell_emb", cell_emb)]:
        assert tensor.grad is not None, f"Missing grad for {tensor_name}"
        assert torch.isfinite(tensor.grad).all(), f"Non-finite grad for {tensor_name}"
        assert tensor.grad.abs().sum() > 0, f"Zero grad for {tensor_name}"

    for name, param in attn.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum() > 0, f"Zero grad for {name}"


def test_independent_conditioning_and_shared_kv_equivalence():
    torch.manual_seed(2)
    attn = DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=512, dropout=0.2)
    attn.eval()

    drug_a = torch.randn(4, 256)
    drug_b = torch.randn(4, 256)
    drug_b_alt = torch.randn(4, 256)
    cell_emb = torch.randn(4, 300, 256)

    # 1. Pre-LayerNorm-fix K/V sharing mathematical equivalence
    ref_a = _legacy_forward_no_kv_share(attn, drug_a, cell_emb)
    ref_b = _legacy_forward_no_kv_share(attn, drug_b, cell_emb)
    shared_ref_a, shared_ref_b = _legacy_shared_kv_forward_pair(attn, drug_a, drug_b, cell_emb)
    assert torch.allclose(ref_a, shared_ref_a, atol=1e-6)
    assert torch.allclose(ref_b, shared_ref_b, atol=1e-6)

    # 2. Corrected module: forward_pair matches separate forward() calls in eval mode
    pair_a, pair_b = attn.forward_pair(drug_a, drug_b, cell_emb)
    sep_a = attn(drug_a, cell_emb)
    sep_b = attn(drug_b, cell_emb)
    assert torch.allclose(pair_a, sep_a, atol=1e-6)
    assert torch.allclose(pair_b, sep_b, atol=1e-6)

    # 3. Independence: changing Drug B does not alter Drug A conditioning; swapping swaps outputs
    pair_a_alt, _ = attn.forward_pair(drug_a, drug_b_alt, cell_emb)
    assert torch.allclose(pair_a, pair_a_alt, atol=1e-6)
    swap_b, swap_a = attn.forward_pair(drug_b, drug_a, cell_emb)
    assert torch.allclose(pair_a, swap_a, atol=1e-6)
    assert torch.allclose(pair_b, swap_b, atol=1e-6)

    # 4. Verify k_proj and v_proj are each invoked only once per forward_pair call
    kv_calls = {"k": 0, "v": 0}
    h_k = attn.k_proj.register_forward_hook(lambda *_args: kv_calls.__setitem__("k", kv_calls["k"] + 1))
    h_v = attn.v_proj.register_forward_hook(lambda *_args: kv_calls.__setitem__("v", kv_calls["v"] + 1))
    try:
        attn.forward_pair(drug_a, drug_b, cell_emb)
    finally:
        h_k.remove()
        h_v.remove()
    assert kv_calls == {"k": 1, "v": 1}


def test_eval_vs_train_dropout_behavior():
    torch.manual_seed(3)
    attn = DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=512, dropout=0.2)
    drug_a = torch.randn(4, 256)
    drug_b = torch.randn(4, 256)
    cell_emb = torch.randn(4, 300, 256)

    attn.eval()
    a1, b1 = attn.forward_pair(drug_a, drug_b, cell_emb)
    a2, b2 = attn.forward_pair(drug_a, drug_b, cell_emb)
    assert torch.equal(a1, a2)
    assert torch.equal(b1, b2)

    attn.train()
    torch.manual_seed(10)
    ta1, _ = attn.forward_pair(drug_a, drug_b, cell_emb)
    torch.manual_seed(11)
    ta2, _ = attn.forward_pair(drug_a, drug_b, cell_emb)
    assert not torch.allclose(ta1, ta2)


def test_d_ff_config_propagation_and_validation():
    with pytest.raises(ValueError, match="d_ff"):
        DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=0, dropout=0.2)
    with pytest.raises(ValueError, match="d_ff"):
        DrugCellCrossAttention(d_model=256, n_heads=4, d_ff=-64, dropout=0.2)

    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert m_cfg.d_ff == 512

    model_512 = CancerCombo(m_cfg)
    assert model_512.drug_cell_attn.d_ff == 512
    assert model_512.drug_cell_attn.ffn[0].out_features == 512
    assert model_512.drug_cell_attn.ffn[3].in_features == 512
    assert sum(p.numel() for p in model_512.parameters()) == 5_915_400

    cfg_1024 = dataclasses.replace(m_cfg, d_ff=1024)
    model_1024 = CancerCombo(cfg_1024)
    assert model_1024.drug_cell_attn.d_ff == 1024
    assert model_1024.drug_cell_attn.ffn[0].out_features == 1024
    assert model_1024.drug_cell_attn.ffn[3].in_features == 1024
    assert sum(p.numel() for p in model_1024.drug_cell_attn.parameters()) > sum(
        p.numel() for p in model_512.drug_cell_attn.parameters()
    )


def test_full_model_forward_4x4_with_corrected_cross_attention():
    torch.manual_seed(4)
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    model.eval()

    B = 2
    y_pred, hill_params = model(
        drug_a_morgan=torch.randint(0, 2, (B, 1024)).float(),
        drug_a_desc=torch.randn(B, 200),
        drug_b_morgan=torch.randint(0, 2, (B, 1024)).float(),
        drug_b_desc=torch.randn(B, 200),
        cell_line=torch.randn(B, 976),
        doses_a=torch.tensor([[0.0, 0.1, 1.0, 10.0]] * B),
        doses_b=torch.tensor([[0.0, 0.1, 1.0, 10.0]] * B),
        drug_a_dti=torch.randn(B, 2048),
        drug_a_pathway=torch.randn(B, 16),
        drug_a_m_dti=torch.ones(B, 1),
        drug_a_m_pathway=torch.ones(B, 1),
        drug_b_dti=torch.randn(B, 2048),
        drug_b_pathway=torch.randn(B, 16),
        drug_b_m_dti=torch.ones(B, 1),
        drug_b_m_pathway=torch.ones(B, 1),
    )
    assert y_pred.shape == (B, 4, 4)
    assert torch.isfinite(y_pred).all()
    assert len(hill_params) == 8
    assert all(p.shape == (B, 1) and torch.isfinite(p).all() for p in hill_params)
