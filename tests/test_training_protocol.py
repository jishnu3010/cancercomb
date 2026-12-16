"""Tests for validation-RMSE selection, scheduler monitoring, early stopping, RNG isolation, and reproducibility."""

import os
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from gene_schema import get_authoritative_gene_names
from config import load_config
from helpers import set_seed
from losses import CancerComboLoss
from predictor import SynergyPredictor
import train as train_mod
from train import EarlyStopping

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_training_config_defaults_and_reproducibility_settings():
    """Verify updated training protocol config defaults and deterministic cuDNN settings."""
    _, t_cfg = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    assert t_cfg.epochs == 500
    assert t_cfg.scheduler_monitor == "val_rmse"
    assert t_cfg.scheduler_patience == 10
    assert t_cfg.scheduler_factor == 0.5
    assert t_cfg.min_lr == 1.0e-6
    assert t_cfg.early_stopping_enabled is True
    assert t_cfg.early_stopping_monitor == "val_rmse"
    assert t_cfg.early_stopping_mode == "min"
    assert t_cfg.early_stopping_patience == 40
    assert t_cfg.early_stopping_min_delta == 1.0e-4
    assert t_cfg.cudnn_deterministic is True

    set_seed(42, deterministic_cudnn=True)
    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True


def test_early_stopping_patience_and_min_delta():
    """Verify EarlyStopping min_delta threshold, patience reset, and stopping trigger."""
    es = EarlyStopping(monitor="val_rmse", mode="min", patience=3, min_delta=1.0e-4, enabled=True)

    # Epoch 1: initializes best_score
    assert es.step(10.0, epoch=1) is False
    assert es.best_score == 10.0 and es.best_epoch == 1 and es.counter == 0

    # Epoch 2: improvement smaller than min_delta (5e-5 < 1e-4) -> does NOT reset patience
    assert es.step(9.99995, epoch=2) is False
    assert es.counter == 1 and es.best_epoch == 1

    # Epoch 3: improvement >= min_delta (2e-4 > 1e-4) -> resets patience
    assert es.step(9.9998, epoch=3) is False
    assert es.counter == 0 and es.best_epoch == 3

    # Epochs 4, 5, 6: no sufficient improvement -> triggers stop at patience=3
    assert es.step(9.9998, epoch=4) is False and es.counter == 1
    assert es.step(10.1, epoch=5) is False and es.counter == 2
    assert es.step(10.2, epoch=6) is True and es.counter == 3 and es.should_stop is True


def test_combined_loss_preserved_and_isolated_ranking_rng():
    """Verify CancerComboLoss preserves MSE + lambda*rank and isolates ranking RNG from DataLoader/global RNG."""
    y_pred = torch.randn(4, 4, 4, requires_grad=True)
    y_true = torch.rand(4, 4, 4) * 100.0

    # Combined loss formula preserved
    loss_fn = CancerComboLoss(rank_lambda=1.0, num_ranking_pairs=256, ranking_seed=1042)
    loss_fn.train()
    total, mse_part, rank_part = loss_fn.compute_components(y_pred, y_true)
    assert torch.allclose(total, mse_part + 1.0 * rank_part, atol=1e-6, rtol=1e-6)

    # Ranking RNG isolation: calling loss_fn must not alter DataLoader or global torch RNG state
    torch.manual_seed(42)
    dl_gen_a = torch.Generator().manual_seed(2042)
    dl_gen_b = torch.Generator().manual_seed(2042)
    ds = TensorDataset(torch.arange(16))
    batches_a = [b[0].tolist() for b in DataLoader(ds, batch_size=4, shuffle=True, generator=dl_gen_a)]

    global_state_before = torch.get_rng_state()
    _ = loss_fn(y_pred, y_true)
    global_state_after = torch.get_rng_state()
    assert torch.equal(global_state_before, global_state_after)

    batches_b = [b[0].tolist() for b in DataLoader(ds, batch_size=4, shuffle=True, generator=dl_gen_b)]
    assert batches_a == batches_b


def test_val_rmse_checkpoint_selection_scheduler_early_stopping_and_inference(tmp_path):
    """End-to-end synthetic check of val_rmse checkpointing, scheduler stepping, early stopping, restoration, and SynergyPredictor compatibility."""
    m_cfg, _ = load_config(os.path.join(ROOT_DIR, "config.yaml"))
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    cfg_path = tmp_path / "test_cfg.yaml"
    with open(os.path.join(ROOT_DIR, "config.yaml"), "r", encoding="utf-8") as f:
        yaml_text = f.read()
    yaml_text = (
        yaml_text
        .replace("epochs: 500", "epochs: 5")
        .replace("early_stopping_patience: 40", "early_stopping_patience: 2")
        .replace('checkpoint_dir: "checkpoints/drugcell_crossattention"', f'checkpoint_dir: "{str(ckpt_dir).replace(os.sep, "/")}"')
    )
    cfg_path.write_text(yaml_text, encoding="utf-8")

    # Mock _evaluate_validation to supply deterministic val_rmse sequence:
    # Epoch 1: val_rmse=12.0 (best), Epoch 2: val_rmse=10.0 (best), Epoch 3: val_rmse=10.5, Epoch 4: val_rmse=10.6 -> early stop!
    eval_seq = [
        {"val_loss": 200.0, "val_mse_loss": 144.0, "val_rank_loss": 56.0, "metrics": {"mse": 144.0, "rmse": 12.0, "pearson": 0.5, "spearman": 0.5}, "param_records": {}},
        {"val_loss": 180.0, "val_mse_loss": 100.0, "val_rank_loss": 80.0, "metrics": {"mse": 100.0, "rmse": 10.0, "pearson": 0.6, "spearman": 0.6}, "param_records": {}},
        # Lower val_loss (120.0) but WORSE val_rmse (10.5) -> must NOT overwrite best checkpoint
        {"val_loss": 120.0, "val_mse_loss": 110.25, "val_rank_loss": 9.75, "metrics": {"mse": 110.25, "rmse": 10.5, "pearson": 0.58, "spearman": 0.58}, "param_records": {}},
        {"val_loss": 125.0, "val_mse_loss": 112.36, "val_rank_loss": 12.64, "metrics": {"mse": 112.36, "rmse": 10.6, "pearson": 0.57, "spearman": 0.57}, "param_records": {}},
        # Epoch 5 (restored checkpoint check)
        {"val_loss": 180.0, "val_mse_loss": 100.0, "val_rank_loss": 80.0, "metrics": {"mse": 100.0, "rmse": 10.0, "pearson": 0.6, "spearman": 0.6}, "param_records": {}},
    ]
    eval_idx = {"i": 0}
    sched_inputs = []
    orig_step = torch.optim.lr_scheduler.ReduceLROnPlateau.step

    def _mock_eval(*args, **kwargs):
        res = eval_seq[min(eval_idx["i"], len(eval_seq) - 1)]
        eval_idx["i"] += 1
        return res

    def _spy_sched_step(self, metrics, epoch=None):
        sched_inputs.append(float(metrics))
        return orig_step(self, metrics)

    with (
        patch.object(train_mod, "_evaluate_validation", side_effect=_mock_eval),
        patch.object(torch.optim.lr_scheduler.ReduceLROnPlateau, "step", _spy_sched_step),
    ):
        train_mod.run_training(config_path=str(cfg_path), max_samples=4, scenario=3, seed=42)

    # Scheduler received val_rmse values (12.0, 10.0, 10.5, 10.6), NOT val_loss
    assert sched_inputs == [12.0, 10.0, 10.5, 10.6]

    # Best checkpoint selected by val_rmse at epoch 2 (even though epoch 3 had lower val_loss)
    best_ckpt = torch.load(ckpt_dir / "cancercombo_best.ckpt", weights_only=False)
    assert best_ckpt["best_epoch"] == 2
    assert best_ckpt["best_val_rmse"] == 10.0
    assert best_ckpt["val_rmse"] == 10.0
    assert best_ckpt["seed"] == 42

    # Inference compatibility with saved checkpoint
    predictor = SynergyPredictor(
        checkpoint_path=str(ckpt_dir / "cancercombo_best.ckpt"),
        config=m_cfg,
        scaler_path=str(ckpt_dir / "descriptor_scaler_s3.npz"),
    )
    out = predictor.predict(
        smiles_a="CCO",
        smiles_b="CC(=O)O",
        cell_line_gene_expr=np.zeros(976, dtype=np.float32),
        doses_a=[0.0, 0.1, 1.0, 10.0],
        doses_b=[0.0, 0.1, 1.0, 10.0],
        cell_line_expression_convention="nci60_landmark_training_scale", cell_line_gene_names=get_authoritative_gene_names(), doses_unit="uM",
        drug_name_a="DrugA",
        drug_name_b="DrugB",
        drug_a_dti=np.zeros(2048, dtype=np.float32),
        drug_a_pathway=np.zeros(16, dtype=np.float32),
        drug_b_dti=np.zeros(2048, dtype=np.float32),
        drug_b_pathway=np.zeros(16, dtype=np.float32),
        drug_a_m_dti=0.0,
        drug_a_m_pathway=0.0,
        drug_b_m_dti=0.0,
        drug_b_m_pathway=0.0,
    )
    mat = np.asarray(out["predicted_viability_matrix"])
    assert mat.shape == (4, 4)
    assert np.all(np.isfinite(mat))
