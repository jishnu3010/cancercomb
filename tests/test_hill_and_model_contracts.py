"""Phase 1 & 2 tests: Bounded Hill [0, 1] efficacy, Y(0,0)=100, (0,100] outputs, config, checkpoint metadata, and architecture."""

import inspect
import os

import pytest
import torch

from blocks.cell_encoder import CellLineEncoder
from blocks.hill_equation import BivariateHillSolver
from blocks.multimodal_drug_encoder import MultimodalDrugEncoder
from blocks.prediction_heads import CancerComboPredictionHeads
import blocks.prediction_heads as ph_module
from cancercombo import CancerCombo
from gene_schema import get_authoritative_gene_names
from config import RAW_FEATURE_STORE_PATH, load_config
from evaluate import build_checkpoint_metadata, load_checkpoint_strictly, validate_checkpoint_compatibility
from losses import CancerComboLoss

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_config_explicit_efficacy_bounds_and_validation(tmp_path):
    """config.yaml requires explicit e_min=0.0, e_max=1.0; missing or invalid bounds fail clearly."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert m_cfg.e_min == 0.0
    assert m_cfg.e_max == 1.0
    assert m_cfg.morgan_radius == 2
    assert m_cfg.n_cell_tokens == 300
    assert m_cfg.prediction_head_emb_size == 256
    assert not hasattr(m_cfg, "emb_size")
    assert not hasattr(m_cfg, "n_pathways")
    assert RAW_FEATURE_STORE_PATH == "data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt"

    with open(os.path.join(ROOT_DIR, "config.yaml"), "r", encoding="utf-8") as f:
        orig_yaml = f.read()

    # Missing e_max
    no_emax = orig_yaml.replace("e_max: 1.0", "# removed e_max")
    p1 = tmp_path / "no_emax.yaml"
    p1.write_text(no_emax, encoding="utf-8")
    with pytest.raises(ValueError, match="e_max"):
        load_config(str(p1))

    # Invalid negative e_min or e_min >= e_max
    bad_range = orig_yaml.replace("e_min: 0.0", "e_min: 1.5")
    p2 = tmp_path / "bad_range.yaml"
    p2.write_text(bad_range, encoding="utf-8")
    with pytest.raises(ValueError, match="e_min"):
        load_config(str(p2))


def test_hill_efficacy_bounds_y00_100_and_output_range():
    """Efficacy parameters strictly in [0, 1], Y(0, 0) = 100.0, and positive-dose outputs in (0, 100]."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    hill = BivariateHillSolver(e0=100.0)
    head = CancerComboPredictionHeads(m_cfg)

    bsz = 16
    emb = torch.randn(bsz, m_cfg.d_model * 2) * 5.0
    e1, e2, e3, log_c1, log_c2, h1, h2, alpha = head(emb)
    for e_tensor in (e1, e2, e3):
        assert torch.all(e_tensor >= 0.0) and torch.all(e_tensor <= 1.0)

    doses_zero = torch.zeros(bsz, 4)
    doses_a = torch.tensor([[0.0, 0.01, 1.0, 100.0]] * bsz)
    doses_b = torch.tensor([[0.0, 0.05, 5.0, 500.0]] * bsz)

    with torch.no_grad():
        y_00 = hill(doses_zero, doses_zero, e1, e2, e3, log_c1, log_c2, h1, h2, alpha)
        assert torch.allclose(y_00, torch.full_like(y_00, 100.0), atol=1e-5)

        y_pos = hill(doses_a, doses_b, e1, e2, e3, log_c1, log_c2, h1, h2, alpha)
        assert torch.all(y_pos > 0.0) and torch.all(y_pos <= 100.0 + 1e-5)
        assert torch.allclose(y_pos[:, 0, 0], torch.full((bsz,), 100.0), atol=1e-5)


def test_inactive_bias_molformer_attention_and_loss_removed():
    """Confirm removed classes, attributes, methods, and forward arguments are absent."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert not hasattr(ph_module, "DoseResponsePredictor")
    head = CancerComboPredictionHeads(m_cfg)
    assert not hasattr(head, "bias_predictor1")
    assert not hasattr(head, "bias_predictor2")
    assert not hasattr(head, "predict_bias")

    # Deleted modules should not exist on disk
    for deleted_rel in (
        "trainer.py",
        "blocks/molformer_encoder.py",
        "blocks/drug_drug_attention.py",
        "blocks/fusion.py",
        "blocks/shared_feature.py",
        "blocks/drug_cell_encoder.py",
    ):
        assert not os.path.exists(os.path.join(ROOT_DIR, deleted_rel)), f"{deleted_rel} still exists!"

    # Unused forward arguments removed
    sig = inspect.signature(CancerCombo.forward)
    for unused_arg in ("drug_a_ids", "drug_a_mask", "drug_a_emb", "drug_b_ids", "drug_b_mask", "drug_b_emb"):
        assert unused_arg not in sig.parameters

    # CellLineEncoder uses pathway branch unconditionally & Loss has no aux_lambda
    cell_sig = inspect.signature(CellLineEncoder.__init__)
    assert "use_pathway_projection" not in cell_sig.parameters
    loss_sig = inspect.signature(CancerComboLoss.__init__)
    assert "aux_lambda" not in loss_sig.parameters
    md_sig = inspect.signature(MultimodalDrugEncoder.__init__)
    assert "use_dti" not in md_sig.parameters and "use_pathway" not in md_sig.parameters


def test_checkpoint_metadata_compatibility_enforcement(tmp_path):
    """Incompatible e_min/e_max, preprocessing_policy_version, or feature_schema_version must fail loudly."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    meta = build_checkpoint_metadata(m_cfg)

    valid_ckpt = tmp_path / "valid.ckpt"
    torch.save({"state_dict": model.state_dict(), **meta}, valid_ckpt)
    loaded = load_checkpoint_strictly(model, str(valid_ckpt), config=m_cfg)
    assert loaded["e_max"] == 1.0

    # Wrong e_max
    bad_emax = tmp_path / "bad_emax.ckpt"
    torch.save({"state_dict": model.state_dict(), **meta, "e_max": 2.0}, bad_emax)
    with pytest.raises(ValueError, match="efficacy bounds"):
        validate_checkpoint_compatibility(torch.load(bad_emax, weights_only=False), m_cfg)

    # Wrong policy version
    bad_pol = tmp_path / "bad_pol.ckpt"
    torch.save({"state_dict": model.state_dict(), **meta, "preprocessing_policy_version": "legacy_v1"}, bad_pol)
    with pytest.raises(ValueError, match="preprocessing policy"):
        load_checkpoint_strictly(model, str(bad_pol), config=m_cfg)

    # Wrong schema version
    bad_sch = tmp_path / "bad_sch.ckpt"
    torch.save({"state_dict": model.state_dict(), **meta, "feature_schema_version": "wrong_schema"}, bad_sch)
    with pytest.raises(ValueError, match="feature schema"):
        load_checkpoint_strictly(model, str(bad_sch), config=m_cfg)


def test_model_parameter_count_and_gradient_flow():
    """Verify exact active CancerCombo parameter count (5,915,400) and end-to-end gradient flow."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    model = CancerCombo(m_cfg)
    assert sum(p.numel() for p in model.parameters()) == 5915400

    bsz = 2
    y_true = torch.rand(bsz, 4, 4) * 100.0
    doses = torch.tensor([[0.0, 0.1, 1.0, 10.0]] * bsz)
    y_pred, _ = model(
        torch.randn(bsz, 1024), torch.randn(bsz, 200),
        torch.randn(bsz, 1024), torch.randn(bsz, 200),
        torch.randn(bsz, 976), doses, doses,
        torch.randn(bsz, 2048), torch.randn(bsz, 16), torch.ones(bsz, 1), torch.ones(bsz, 1),
        torch.randn(bsz, 2048), torch.randn(bsz, 16), torch.ones(bsz, 1), torch.ones(bsz, 1),
    )
    loss = CancerComboLoss()(y_pred, y_true)
    assert torch.isfinite(loss) and loss.item() >= 0.0
    loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())


def test_descriptor_encoder_no_input_layernorm_and_training_inference_parity(tmp_path):
    """Verify DescriptorEncoder has no input LayerNorm, keeps both hidden LayerNorms, 256-D output, finite grads, and train/inference parity."""
    import torch.nn as nn
    from blocks.descriptor_encoder import DescriptorEncoder
    from predictor import SynergyPredictor

    enc = DescriptorEncoder(in_dim=200, d_model=256, dropout=0.1)
    layers = list(enc.projection.children())
    assert len(layers) == 6
    assert isinstance(layers[0], nn.Linear) and layers[0].in_features == 200 and layers[0].out_features == 256
    assert isinstance(layers[1], nn.LayerNorm) and layers[1].normalized_shape == (256,)
    assert isinstance(layers[2], nn.ReLU)
    assert isinstance(layers[3], nn.Dropout)
    assert isinstance(layers[4], nn.Linear) and layers[4].in_features == 256 and layers[4].out_features == 256
    assert isinstance(layers[5], nn.LayerNorm) and layers[5].normalized_shape == (256,)
    assert not isinstance(layers[0], nn.LayerNorm)

    x = torch.randn(4, 200, requires_grad=True)
    out = enc(x)
    assert out.shape == (4, 256)
    assert torch.all(torch.isfinite(out))
    # Use a non-uniform reduction because sum(LayerNorm(z)) with gamma=1 is invariant to z
    (out * torch.arange(1, 257, dtype=out.dtype)).sum().backward()
    assert x.grad is not None and torch.any(x.grad != 0)
    for p in enc.parameters():
        assert p.grad is not None and torch.any(p.grad != 0)

    # Verify training model and SynergyPredictor instantiate identical updated DescriptorEncoder
    import numpy as np
    from dataset import DescriptorScaler, save_descriptor_scaler
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    train_model = CancerCombo(m_cfg)
    ckpt_p = str(tmp_path / "desc_parity.ckpt")
    scaler_p = str(tmp_path / "descriptor_scaler.npz")
    scaler = DescriptorScaler()
    scaler.fit([np.random.randn(200).astype(np.float32) for _ in range(8)])
    save_descriptor_scaler(scaler, scaler_p, train_nsc_ids=["10"])
    torch.save({"state_dict": train_model.state_dict(), **build_checkpoint_metadata(m_cfg)}, ckpt_p)
    predictor = SynergyPredictor(checkpoint_path=ckpt_p, config=m_cfg, scaler_path=scaler_p, train_nsc_ids=["10"])

    train_enc = train_model.drug_encoder.descriptor_enc
    infer_enc = predictor.model.drug_encoder.descriptor_enc
    assert isinstance(train_enc, DescriptorEncoder) and isinstance(infer_enc, DescriptorEncoder)
    assert [type(m) for m in train_enc.projection] == [type(m) for m in infer_enc.projection]
    assert list(train_enc.state_dict().keys()) == list(infer_enc.state_dict().keys())


def test_progressive_prediction_heads_architecture_bounds_grads_and_ckpt_compat(tmp_path):
    """Verify 512->256->128->64->1 prediction heads, parameter count, bounds, gradients, Hill integration, and checkpoint rejection of legacy 1024-D heads."""
    import math
    import numpy as np
    import torch.nn as nn
    from blocks.prediction_heads import DeepSynBaBlock
    from dataset import DescriptorScaler, save_descriptor_scaler
    from predictor import SynergyPredictor

    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    heads = CancerComboPredictionHeads(m_cfg)
    assert sum(p.numel() for p in heads.parameters()) == 1387528

    head_names = ["head_e1", "head_e2", "head_e3", "head_log_c1", "head_log_c2", "head_h1", "head_h2", "head_alpha"]
    for h_name in head_names:
        head = getattr(heads, h_name)
        seq = list(head.prediction_head.children())
        assert len(seq) == 4
        expected_dims = [(512, 256), (256, 128), (128, 64)]
        for blk_idx, (exp_in, exp_out) in enumerate(expected_dims):
            blk = seq[blk_idx]
            assert isinstance(blk, DeepSynBaBlock)
            layers = list(blk.block.children())
            assert isinstance(layers[0], nn.Linear) and layers[0].in_features == exp_in and layers[0].out_features == exp_out
            assert isinstance(layers[1], nn.LayerNorm) and layers[1].normalized_shape == (exp_out,)
            assert isinstance(layers[2], nn.ReLU)
            assert isinstance(layers[3], nn.Dropout) and abs(layers[3].p - 0.2) < 1e-9
        assert isinstance(seq[3], nn.Linear) and seq[3].in_features == 64 and seq[3].out_features == 1

    heads.eval()
    with torch.no_grad():
        _, _, _, _, _, _, _, alpha_init = heads(torch.randn(4, 512))
        assert torch.allclose(alpha_init, torch.ones_like(alpha_init), atol=1e-5)

    heads.train()
    rep = torch.randn(4, 512, requires_grad=True)
    e1, e2, e3, log_c1, log_c2, h1, h2, alpha = heads(rep)
    for t in (e1, e2, e3, log_c1, log_c2, h1, h2, alpha):
        assert t.shape == (4, 1) and torch.all(torch.isfinite(t))
    assert torch.all((e1 > 0.0) & (e1 < 1.0))
    assert torch.all((e2 > 0.0) & (e2 < 1.0))
    assert torch.all((e3 > 0.0) & (e3 < 1.0))
    assert torch.all((log_c1 > math.log(1e-6)) & (log_c1 < math.log(1e3)))
    assert torch.all((log_c2 > math.log(1e-6)) & (log_c2 < math.log(1e3)))
    assert torch.all((h1 > 0.1) & (h1 < 10.0))
    assert torch.all((h2 > 0.1) & (h2 < 10.0))
    assert torch.all((alpha > 1e-4) & (alpha < 100.0))

    total = sum(t.sum() for t in (e1, e2, e3, log_c1, log_c2, h1, h2, alpha))
    total.backward()
    for name, p in heads.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))
        if not name.startswith("head_alpha.") or name.startswith("head_alpha.prediction_head.3."):
            assert torch.any(p.grad != 0), f"Expected non-zero grad on {name}"
    # After 1 step (once head_alpha final weight becomes non-zero), all head_alpha layers receive non-zero grads
    with torch.no_grad():
        for p in heads.parameters():
            p -= 0.01 * p.grad
    heads.zero_grad()
    rep2 = torch.randn(4, 512)
    sum(t.sum() for t in heads(rep2)).backward()
    for name, p in heads.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)) and torch.any(p.grad != 0), f"Zero grad on {name} after 1 step"

    # Reject legacy 1024-D head checkpoint loudly
    model = CancerCombo(m_cfg)
    meta = build_checkpoint_metadata(m_cfg)
    legacy_sd = dict(model.state_dict())
    legacy_sd["heads.head_e1.prediction_head.0.block.0.weight"] = torch.zeros(1024, 512)
    legacy_ckpt = tmp_path / "legacy_heads.ckpt"
    torch.save({"state_dict": legacy_sd, **meta}, legacy_ckpt)
    with pytest.raises(ValueError, match="prediction-head capacity"):
        load_checkpoint_strictly(model, str(legacy_ckpt), config=m_cfg)

    # New checkpoint loads cleanly into SynergyPredictor and predicts finite (4, 4) matrix
    valid_ckpt = tmp_path / "valid_compact.ckpt"
    scaler_p = tmp_path / "descriptor_scaler.npz"
    scaler = DescriptorScaler()
    scaler.fit([np.random.randn(200).astype(np.float32) for _ in range(8)])
    save_descriptor_scaler(scaler, str(scaler_p), train_nsc_ids=["10"])
    torch.save({"state_dict": model.state_dict(), **meta}, valid_ckpt)
    predictor = SynergyPredictor(checkpoint_path=str(valid_ckpt), config=m_cfg, scaler_path=str(scaler_p), train_nsc_ids=["10"])
    out = predictor.predict(
        smiles_a="CCO", smiles_b="CC(=O)O",
        cell_line_gene_expr=np.zeros(976, dtype=np.float32),
        doses_a=[0.0, 0.1, 1.0, 10.0], doses_b=[0.0, 0.1, 1.0, 10.0], cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM",
        drug_name_a="DrugA", drug_name_b="DrugB",
        drug_a_dti=np.zeros(2048, dtype=np.float32), drug_a_pathway=np.zeros(16, dtype=np.float32),
        drug_b_dti=np.zeros(2048, dtype=np.float32), drug_b_pathway=np.zeros(16, dtype=np.float32),
        drug_a_m_dti=0.0, drug_a_m_pathway=0.0, drug_b_m_dti=0.0, drug_b_m_pathway=0.0,
    )
    mat = np.asarray(out["predicted_viability_matrix"])
    assert mat.shape == (4, 4) and np.all(np.isfinite(mat))


def test_prediction_head_emb_size_config_validation_and_isolation(tmp_path):
    """Verify canonical prediction_head_emb_size loading, legacy emb_size deprecation/conflict checks, and architecture isolation."""
    import dataclasses
    with open(os.path.join(ROOT_DIR, "config.yaml"), "r", encoding="utf-8") as f:
        orig_yaml = f.read()

    # 1. Only prediction_head_emb_size supplied
    p_canon = tmp_path / "canon.yaml"
    p_canon.write_text(orig_yaml.replace("prediction_head_emb_size: 256", "prediction_head_emb_size: 128"), encoding="utf-8")
    mc_128, _ = load_config(str(p_canon))
    assert mc_128.prediction_head_emb_size == 128
    assert not hasattr(mc_128, "emb_size")

    # 2. Only legacy emb_size supplied -> DeprecationWarning + canonical field populated
    p_leg = tmp_path / "legacy.yaml"
    p_leg.write_text(orig_yaml.replace("prediction_head_emb_size: 256", "emb_size: 128"), encoding="utf-8")
    with pytest.warns(DeprecationWarning, match="emb_size"):
        mc_leg, _ = load_config(str(p_leg))
    assert mc_leg.prediction_head_emb_size == 128

    # 3. Both keys supplied with identical values -> DeprecationWarning + loads canonical
    p_same = tmp_path / "same.yaml"
    p_same.write_text(orig_yaml.replace("prediction_head_emb_size: 256", "prediction_head_emb_size: 256\n  emb_size: 256"), encoding="utf-8")
    with pytest.warns(DeprecationWarning, match="emb_size"):
        mc_same, _ = load_config(str(p_same))
    assert mc_same.prediction_head_emb_size == 256

    # 4. Both keys supplied with different values -> ValueError
    p_diff = tmp_path / "diff.yaml"
    p_diff.write_text(orig_yaml.replace("prediction_head_emb_size: 256", "prediction_head_emb_size: 256\n  emb_size: 128"), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting configuration keys"):
        load_config(str(p_diff))

    # 5. Neither key supplied -> defaults to 256
    p_none = tmp_path / "none.yaml"
    p_none.write_text(orig_yaml.replace("prediction_head_emb_size: 256", "# omitted"), encoding="utf-8")
    mc_none, _ = load_config(str(p_none))
    assert mc_none.prediction_head_emb_size == 256

    # 6. Invalid values (0, negative, non-multiple of 4)
    for bad_val in ("0", "-64", "250"):
        p_bad = tmp_path / f"bad_{bad_val}.yaml"
        p_bad.write_text(orig_yaml.replace("prediction_head_emb_size: 256", f"prediction_head_emb_size: {bad_val}"), encoding="utf-8")
        with pytest.raises(ValueError, match="prediction_head_emb_size"):
            load_config(str(p_bad))

    # Architecture isolation: changing prediction_head_emb_size (256 -> 128) leaves all encoders & attention unchanged
    mc_256, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    m_256 = CancerCombo(mc_256)
    m_128 = CancerCombo(dataclasses.replace(mc_256, prediction_head_emb_size=128))
    assert sum(p.numel() for p in m_256.drug_encoder.parameters()) == sum(p.numel() for p in m_128.drug_encoder.parameters())
    assert sum(p.numel() for p in m_256.cell_enc.parameters()) == sum(p.numel() for p in m_128.cell_enc.parameters())
    assert sum(p.numel() for p in m_256.drug_cell_attn.parameters()) == sum(p.numel() for p in m_128.drug_cell_attn.parameters())
    assert m_128.config.d_model == 256 and m_128.config.drug_emb_dim == 256 and m_128.config.n_cell_tokens == 300
    assert m_128.heads.head_e1.prediction_head[0].block[0].out_features == 128
