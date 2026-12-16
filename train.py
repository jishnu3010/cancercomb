import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread
enforce_single_thread()

import numpy as np
import torch
from torch.utils.data import DataLoader
if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

from typing import Optional
from config import load_config, RAW_FEATURE_STORE_PATH, get_scenario_split_path, get_scenario_scaler_path
from dataset import DrugComboDataset, load_nci60_gex, load_precomputed_drug_features
from cancercombo import CancerCombo
from evaluate import build_artifact_context, build_checkpoint_metadata, validate_checkpoint_compatibility
from losses import CancerComboLoss
from helpers import resolve_artifact_path, resolve_device, set_seed
from logger import setup_logger

import argparse


class EarlyStopping:
    """Monitors a validation metric and triggers stopping when improvement stalls."""

    def __init__(
        self,
        monitor: str = "val_rmse",
        mode: str = "min",
        patience: int = 40,
        min_delta: float = 1.0e-4,
        enabled: bool = True,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"EarlyStopping mode must be 'min' or 'max', got {mode!r}")
        if patience < 1:
            raise ValueError(f"EarlyStopping patience must be >= 1, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"EarlyStopping min_delta must be >= 0.0, got {min_delta}")
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.enabled = bool(enabled)
        self.best_score: float = float("inf") if mode == "min" else float("-inf")
        self.best_epoch: int = 0
        self.counter: int = 0
        self.should_stop: bool = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_epoch == 0:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, score: float, epoch: int) -> bool:
        """Update early-stopping state with current epoch metric and return whether to stop."""
        if not np.isfinite(score):
            self.counter += 1
            if self.enabled and self.counter >= self.patience:
                self.should_stop = True
            return self.should_stop

        if self._is_improvement(score):
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0
        else:
            self.counter += 1
            if self.enabled and self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def _evaluate_validation(net, loss_fn, val_loader, device, calculate_metrics):
    """Run deterministic validation evaluation and return metrics, losses, and parameter records."""
    import numpy as np

    net.eval()
    loss_fn.eval()
    val_loss_sum = 0.0
    val_mse_sum = 0.0
    val_rank_sum = 0.0
    val_samples = 0
    val_preds_list, val_trues_list = [], []
    val_param_records = {k: [] for k in ["e1", "e2", "e3", "log_c1", "log_c2", "h1", "h2", "alpha"]}

    with torch.no_grad():
        for batch in val_loader:
            b_gpu = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            target_val = b_gpu.get("viability", b_gpu.get("viability_matrix"))
            if target_val is None:
                continue

            y_pred, params = net(
                drug_a_morgan=b_gpu.get("drug_a_morgan"),
                drug_a_desc=b_gpu.get("drug_a_desc"),
                drug_a_dti=b_gpu.get("drug_a_dti"),
                drug_a_pathway=b_gpu.get("drug_a_pathway"),
                drug_a_m_dti=b_gpu.get("drug_a_m_dti"),
                drug_a_m_pathway=b_gpu.get("drug_a_m_pathway"),
                drug_b_morgan=b_gpu.get("drug_b_morgan"),
                drug_b_desc=b_gpu.get("drug_b_desc"),
                drug_b_dti=b_gpu.get("drug_b_dti"),
                drug_b_pathway=b_gpu.get("drug_b_pathway"),
                drug_b_m_dti=b_gpu.get("drug_b_m_dti"),
                drug_b_m_pathway=b_gpu.get("drug_b_m_pathway"),
                cell_line=b_gpu.get("cell_line"),
                doses_a=b_gpu.get("doses_a"),
                doses_b=b_gpu.get("doses_b"),
            )

            v_total, v_mse, v_rank = loss_fn.compute_components(y_pred, target_val)
            batch_n = int(target_val.size(0))
            val_loss_sum += v_total.item() * batch_n
            val_mse_sum += v_mse.item() * batch_n
            val_rank_sum += v_rank.item() * batch_n
            val_samples += batch_n

            val_preds_list.append(y_pred.detach().cpu().numpy())
            val_trues_list.append(target_val.detach().cpu().numpy())

            e1_v, e2_v, e3_v, log_c1_v, log_c2_v, h1_v, h2_v, alpha_v = params
            val_param_records["e1"].append(e1_v.detach().cpu().numpy())
            val_param_records["e2"].append(e2_v.detach().cpu().numpy())
            val_param_records["e3"].append(e3_v.detach().cpu().numpy())
            val_param_records["log_c1"].append(log_c1_v.detach().cpu().numpy())
            val_param_records["log_c2"].append(log_c2_v.detach().cpu().numpy())
            val_param_records["h1"].append(h1_v.detach().cpu().numpy())
            val_param_records["h2"].append(h2_v.detach().cpu().numpy())
            val_param_records["alpha"].append(alpha_v.detach().cpu().numpy())

    denom = max(val_samples, 1)
    val_loss = val_loss_sum / denom
    val_mse_loss = val_mse_sum / denom
    val_rank_loss = val_rank_sum / denom

    if val_preds_list:
        v_preds = np.concatenate(val_preds_list, axis=0)
        v_trues = np.concatenate(val_trues_list, axis=0)
        val_metrics = calculate_metrics(v_preds, v_trues)
    else:
        val_metrics = {"mse": 0.0, "rmse": 0.0, "pearson": 0.0, "spearman": 0.0}

    return {
        "val_loss": val_loss,
        "val_mse_loss": val_mse_loss,
        "val_rank_loss": val_rank_loss,
        "metrics": val_metrics,
        "param_records": val_param_records,
    }


def run_training(
    config_path: str = "config.yaml",
    epochs: Optional[int] = None,
    max_samples: Optional[int] = None,
    scenario: int = 1,
    resume: Optional[str] = None,
    seed: Optional[int] = None,
):
    """Initializes dataset generators and executes native PyTorch model training.

    Args:
        config_path: Path to configuration file.
        epochs: Optional epoch override.
        max_samples: Optional maximum dataset samples limit.
        scenario: The split scenario to use (1, 2, or 3).
        resume: Optional path to checkpoint to resume training from.
        seed: Optional random seed override.
    """
    import numpy as np

    m_config, t_config = load_config(config_path)
    if m_config.pooling_mode == "mean":
        # Reserve the output directory before the trainer writes the scenario scaler.
        if not t_config.checkpoint_dir or os.path.realpath(t_config.checkpoint_dir) == os.path.realpath(
            "checkpoints/drugcell_crossattention"
        ):
            raise ValueError("Mean pooling needs a separate checkpoint_dir. Use run_pooling_study.py.")
        if resume is None:
            os.makedirs(t_config.checkpoint_dir, exist_ok=False)
        elif os.path.dirname(os.path.realpath(resume)) != os.path.realpath(t_config.checkpoint_dir):
            raise ValueError("Resume a mean-pooling checkpoint in its own checkpoint_dir.")
    logger = setup_logger("CancerCombo Train")
    logger.info("Loading configs and setting seed...")
    if epochs is not None:
        t_config.epochs = epochs
    if seed is not None:
        t_config.seed = int(seed)
    set_seed(t_config.seed, deterministic_cudnn=t_config.cudnn_deterministic)

    ranking_seed = t_config.ranking_seed if t_config.ranking_seed is not None else (t_config.seed + 1000)
    dataloader_seed = t_config.dataloader_seed if t_config.dataloader_seed is not None else (t_config.seed + 2000)
    cudnn_bench = torch.backends.cudnn.benchmark if hasattr(torch.backends, "cudnn") else None
    cudnn_det = torch.backends.cudnn.deterministic if hasattr(torch.backends, "cudnn") else None
    logger.info(
        f"Reproducibility Settings | seed={t_config.seed} | dataloader_seed={dataloader_seed} | "
        f"ranking_seed={ranking_seed} | cudnn.benchmark={cudnn_bench} | cudnn.deterministic={cudnn_det} | "
        f"strict_deterministic_algorithms=False (not forced to preserve CUDA op compatibility)"
    )
    
    # Configure compute device and CUDA backends honoring TrainingConfig.device
    device = resolve_device(getattr(t_config, "device", None))
    if device.type == "cuda":
        logger.info("Configuring PyTorch CUDA settings...")
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            logger.info("  [SUCCESS] Disabled FlashAttention and MemEfficient Attention SDP backends (preventing CUDA compiler & padding mask hangs).")
        except Exception as e:
            logger.warning(f"  [WARNING] Failed to configure SDPA kernels: {e}")
    
    logger.info("Attempting to load real dataset archives...")
    real_gex = load_nci60_gex("data/features/NCI-60_landmark_gex.csv", target_dim=m_config.cell_in_dim)
    
    # Map scenario number to split file path
    split_path = get_scenario_split_path(scenario)
    logger.info(f"Loading split scenario from {split_path}...")
    if scenario == 3:
        print(f"Scenario 3 split file: {split_path}")
        logger.info(f"Scenario 3 split file: {split_path}")

    import pandas as pd
    split_df = pd.read_csv(split_path)
    
    if "split" not in split_df.columns:
        logger.error(f"Split file missing 'split' column: {split_path}")
        return
        
    train_df = split_df[split_df["split"] == 1].copy()
    val_df = split_df[split_df["split"] == 2].copy()
    
    if not hasattr(t_config, "checkpoint_dir") or not t_config.checkpoint_dir:
        t_config.checkpoint_dir = "checkpoints/drugcell_crossattention"
    os.makedirs(t_config.checkpoint_dir, exist_ok=True)

    feature_store_path = RAW_FEATURE_STORE_PATH
    drug_features = load_precomputed_drug_features(feature_path=feature_store_path, config=m_config)
    if not drug_features:
        raise FileNotFoundError(f"Required ECFP4 (1024-bit, r=2) feature store missing at '{feature_store_path}'. Fail loudly.")
    logger.info(f"Loaded ECFP4 (1024-dim, r=2) + RDKit (200-dim) precomputed features for {len(drug_features)} keys from {feature_store_path}.")

    # Extract scenario-specific TRAIN, VAL, and TEST NSC IDs strictly from existing split artifact
    from dataset import extract_scenario_nscs, save_preprocessing_artifacts
    scenario_train_nscs, scenario_val_nscs, scenario_test_nscs = extract_scenario_nscs(split_df)
    logger.info(
        f"Scenario {scenario} unique drugs: "
        f"TRAIN={len(scenario_train_nscs)}, VAL={len(scenario_val_nscs)}, TEST={len(scenario_test_nscs)}"
    )

    if scenario == 3:
        # Informational unseen-drug partition check
        is_disjoint = not (set(scenario_train_nscs) & set(scenario_val_nscs)) and not (set(scenario_train_nscs) & set(scenario_test_nscs))
        if is_disjoint:
            logger.info("  [VERIFIED] Scenario 3 drug sets are strictly disjoint.")
        else:
            logger.info(
                f"  [INFO] Scenario 3 using notebook-compatible cumulative split (TRAIN={len(scenario_train_nscs)}, "
                f"VAL={len(scenario_val_nscs)}, TEST={len(scenario_test_nscs)})."
            )

    from dataset import load_dti_embeddings, load_pathway_embeddings
    dti_path = resolve_artifact_path(
        getattr(m_config, "dti_path", "data/drug_target_embeddings_2048.xlsx"),
        ("data/drug_target_embeddings_2048.xlsx", "data/drug_target_embeddings_2048.csv"),
    )
    dti_store = load_dti_embeddings(dti_path)
    pathway_path = resolve_artifact_path(
        getattr(m_config, "pathway_path", "data/drug_pathway_embeddings.xlsx"),
        (
            "data/drug_pathway_embeddings.xlsx",
            "data/drug_pathway_embeddings.csv",
            "data/drug_pathway_embeddings_16.xlsx",
            "data/drug_pathway_embeddings_16.csv",
        ),
    )
    pathway_store = load_pathway_embeddings(pathway_path)
    logger.info(f"Loaded DTI embeddings for {len(dti_store)} keys from {dti_path}.")
    logger.info(f"Loaded Pathway embeddings for {len(pathway_store)} keys from {pathway_path}.")

    # Fit DescriptorScaler + Pathway scaler strictly on TRAIN drugs using common fit_scenario_scaler
    from precompute_molecular_features import fit_scenario_scaler
    scaler_save_path = get_scenario_scaler_path(t_config.checkpoint_dir, scenario)
    desc_scaler = fit_scenario_scaler(
        split_csv=split_df,
        feature_store_or_path=drug_features,
        scaler_output=scaler_save_path,
        pathway_store=pathway_store,
    )
    prep_config = save_preprocessing_artifacts(
        checkpoint_dir=t_config.checkpoint_dir,
        scaler=desc_scaler,
        train_nsc_ids=scenario_train_nscs,
        model_config=m_config,
        scenario=scenario,
        scaler_npz_path=scaler_save_path,
        checkpoint_path=os.path.join(t_config.checkpoint_dir, "cancercombo_best.ckpt"),
    )
    logger.info(
        f"Fitted DescriptorScaler on ALL {len(scenario_train_nscs)} unique TRAIN-drug descriptor vectors for Scenario {scenario} "
        f"-> '{scaler_save_path}' (+ descriptor_scaler.pkl & preprocessing_config.json)."
    )

    artifact_context = build_artifact_context(
        m_config,
        scenario=scenario,
        split_path=split_path,
        train_nsc_ids=scenario_train_nscs,
        feature_store_path=feature_store_path,
        scaler_path=scaler_save_path,
        dti_path=dti_path,
        pathway_path=pathway_path,
        gex_path="data/features/NCI-60_landmark_gex.csv",
        seed=t_config.seed,
        fold=getattr(t_config, "fold", None),
    )

    if max_samples is not None:
        train_df = train_df.head(max_samples)
        val_df = val_df.head(max(1, max_samples // 4))
        
    from dataset import parse_dataframe_to_records
    train_data = parse_dataframe_to_records(train_df, known_gex_dict=real_gex)
    val_data = parse_dataframe_to_records(val_df, known_gex_dict=real_gex)
    cell_features = real_gex

    import re
    def log_split_bio_availability(split_name: str, records: list, dti_s: dict, pw_s: dict):
        dti_missing_cnt = 0
        pw_missing_cnt = 0
        missing_dti_nscs = set()
        missing_pw_nscs = set()
        for rec in records:
            for key_nsc in ['nsc_a', 'nsc_b']:
                nsc_val = str(rec.get(key_nsc, '')).strip()
                clean_nsc = re.sub(r'^(NSC[-_]?)', '', nsc_val, flags=re.IGNORECASE).strip()
                keys_to_try = [nsc_val, clean_nsc, f"NSC-{clean_nsc}"]
                if not any(k in dti_s for k in keys_to_try):
                    dti_missing_cnt += 1
                    missing_dti_nscs.add(clean_nsc)
                if not any(k in pw_s for k in keys_to_try):
                    pw_missing_cnt += 1
                    missing_pw_nscs.add(clean_nsc)
        logger.info(
            f"Split '{split_name}' Bio Availability Audit ({len(records)} records) | "
            f"DTI-missing drug instances: {dti_missing_cnt} (NSCs: {sorted(list(missing_dti_nscs))}) | "
            f"Pathway-missing drug instances: {pw_missing_cnt} (NSCs: {sorted(list(missing_pw_nscs))})"
        )

    log_split_bio_availability("train", train_data, dti_store, pathway_store)
    log_split_bio_availability("val", val_data, dti_store, pathway_store)

    train_dataset = DrugComboDataset(
        train_data, cell_features, drug_feature_store=drug_features, descriptor_scaler=desc_scaler,
        feature_store_path=feature_store_path,
        dti_store=dti_store, pathway_store=pathway_store,
    )
    val_dataset = DrugComboDataset(
        val_data, cell_features, drug_feature_store=drug_features, descriptor_scaler=desc_scaler,
        feature_store_path=feature_store_path,
        dti_store=dti_store, pathway_store=pathway_store,
    )


    logger.info(
        "Dataset sizes | "
        f"train_records={len(train_data)} train_dataset={len(train_dataset)} "
        f"val_records={len(val_data)} val_dataset={len(val_dataset)}"
    )
    
    num_workers = getattr(t_config, "num_workers", 0)
    pin_mem = False
    
    loader_kwargs = {
        "batch_size": t_config.batch_size,
        "pin_memory": pin_mem,
        "num_workers": num_workers
    }
    if num_workers > 0 and os.name != 'nt':
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
        import torch.multiprocessing as mp
        try:
            mp.set_start_method('spawn', force=True)
            logger.info("  Set multiprocessing start method to 'spawn' for safe CUDA training with multiple workers.")
        except RuntimeError as e:
            logger.warning(f"  [WARNING] Could not set multiprocessing start method to 'spawn': {e}")
        
    dl_generator = torch.Generator()
    dl_generator.manual_seed(int(dataloader_seed))
    train_loader = DataLoader(train_dataset, shuffle=True, generator=dl_generator, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    logger.info(
        "DataLoader sizes | "
        f"train_batches={len(train_loader)} val_batches={len(val_loader)} "
        f"batch_size={t_config.batch_size} num_workers={num_workers}"
    )
    
    accelerator = "gpu" if device.type == "cuda" else "cpu"
    logger.info(f"Starting Native PyTorch Training Engine on {accelerator.upper()} for {t_config.epochs} epochs...")
    if len(train_loader) == 0:
        logger.error(
            "Training DataLoader is empty. Epoch loop will not run. "
            "Check split parsing, cell-line matching, and filter conditions in dataset.py."
        )
        return
    from tqdm import tqdm
    from metrics import calculate_metrics
    import numpy as np
    import time

    net = CancerCombo(m_config).to(device)
    loss_fn = CancerComboLoss(ranking_seed=ranking_seed)
    opt_name = getattr(t_config, "optimizer_name", "AdamW").lower()
    if opt_name == "sgd":
        optimizer = torch.optim.SGD(net.parameters(), lr=t_config.lr, weight_decay=t_config.weight_decay, momentum=0.9)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=t_config.lr, weight_decay=t_config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=t_config.lr, weight_decay=t_config.weight_decay)
    
    sched_name = getattr(t_config, "scheduler_name", "ReduceLROnPlateau")
    if sched_name == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=t_config.scheduler_factor,
            patience=t_config.scheduler_patience,
            min_lr=getattr(t_config, "min_lr", 1.0e-6)
        )
    elif sched_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_config.epochs, eta_min=getattr(t_config, "min_lr", 1.0e-6)
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=t_config.scheduler_factor, patience=t_config.scheduler_patience, min_lr=getattr(t_config, "min_lr", 1.0e-6)
        )

    best_val_rmse = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    start_epoch = 1
    early_stopper = EarlyStopping(
        monitor=getattr(t_config, "early_stopping_monitor", "val_rmse"),
        mode=getattr(t_config, "early_stopping_mode", "min"),
        patience=getattr(t_config, "early_stopping_patience", 40),
        min_delta=getattr(t_config, "early_stopping_min_delta", 1.0e-4),
        enabled=getattr(t_config, "early_stopping_enabled", True),
    )

    # Checkpoint Resume Support
    if resume:
        if not os.path.exists(resume):
            raise FileNotFoundError(f"Resume checkpoint not found at '{resume}'. Fail loudly.")
        logger.info(f"Resuming checkpoint state from '{resume}'...")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        validate_checkpoint_compatibility(
            ckpt,
            m_config,
            checkpoint_path=resume,
            expected_context=artifact_context,
        )
        if "state_dict" in ckpt:
            s_dict = ckpt["state_dict"]
            pw_key = "drug_encoder.pathway_enc.net.0.weight"
            if pw_key in s_dict:
                ckpt_pw_dim = s_dict[pw_key].shape[1]
                if ckpt_pw_dim != m_config.pathway_in_dim:
                    raise ValueError(
                        f"Incompatible checkpoint detected in '{resume}': checkpoint has pathway input dimension {ckpt_pw_dim} "
                        f"(e.g., legacy 1152-D pathway architecture), but current model requires {m_config.pathway_in_dim}-D. "
                        "Please train a new model or provide a checkpoint matching the 16-D pathway architecture."
                    )
            net.load_state_dict(s_dict)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_val_rmse = ckpt.get("best_val_rmse", ckpt.get("val_rmse", float("inf")))
        best_epoch = ckpt.get("best_epoch", ckpt.get("epoch", 0))
        logger.info(
            f"Resumed successfully at Epoch {start_epoch} "
            f"(Best Val RMSE: {best_val_rmse:.6f} at Epoch {best_epoch})."
        )

    os.makedirs(t_config.checkpoint_dir, exist_ok=True)
    run_start_time = time.time()
    best_ckpt_path = os.path.join(t_config.checkpoint_dir, "cancercombo_best.ckpt")
    epochs_executed = 0
    stopped_early = False
    stopping_reason = f"Reached max_epochs ({t_config.epochs})"

    for epoch in range(start_epoch, t_config.epochs + 1):
        epochs_executed += 1
        epoch_start_time = time.time()
        net.train()
        loss_fn.train()
        train_loss_sum = 0.0
        train_mse_sum = 0.0
        train_rank_sum = 0.0
        train_samples = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{t_config.epochs}", leave=True)

        last_grad_norm = 0.0
        last_pct_with_grad = 0.0
        last_pct_zero_grad = 0.0
        total_trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            b_gpu = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            target = b_gpu.get("viability", b_gpu.get("viability_matrix"))
            if target is None:
                logger.warning(f"Batch {batch_idx} is missing target keys. Skipping.")
                continue

            if batch_idx == 0 and epoch == 1:
                d_a_t = b_gpu.get("doses_a")
                d_b_t = b_gpu.get("doses_b")
                logger.info("=" * 60)
                logger.info("FIRST BATCH TENSOR SHAPE VERIFICATION:")
                logger.info(f"  doses_a shape         : {list(d_a_t.shape) if d_a_t is not None else None}")
                logger.info(f"  doses_b shape         : {list(d_b_t.shape) if d_b_t is not None else None}")
                logger.info(f"  viability_matrix shape: {list(target.shape) if target is not None else None}")
                logger.info("=" * 60)

            y_pred, params = net(
                drug_a_morgan=b_gpu.get("drug_a_morgan"),
                drug_a_desc=b_gpu.get("drug_a_desc"),
                drug_a_dti=b_gpu.get("drug_a_dti"),
                drug_a_pathway=b_gpu.get("drug_a_pathway"),
                drug_a_m_dti=b_gpu.get("drug_a_m_dti"),
                drug_a_m_pathway=b_gpu.get("drug_a_m_pathway"),
                drug_b_morgan=b_gpu.get("drug_b_morgan"),
                drug_b_desc=b_gpu.get("drug_b_desc"),
                drug_b_dti=b_gpu.get("drug_b_dti"),
                drug_b_pathway=b_gpu.get("drug_b_pathway"),
                drug_b_m_dti=b_gpu.get("drug_b_m_dti"),
                drug_b_m_pathway=b_gpu.get("drug_b_m_pathway"),
                cell_line=b_gpu.get("cell_line"),
                doses_a=b_gpu.get("doses_a"),
                doses_b=b_gpu.get("doses_b")
            )

            loss, loss_mse, loss_rank = loss_fn.compute_components(y_pred, target)

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0).item()
            optimizer.step()

            if batch_idx == 0 or batch_idx == len(train_loader) - 1:
                grads = [p.grad.detach() for p in net.parameters() if p.requires_grad and p.grad is not None]
                if grads:
                    params_with_grad_count = sum(p.numel() for p in net.parameters() if p.requires_grad and p.grad is not None)
                    zero_grad_count = sum((g == 0).sum().item() for g in grads)
                    last_pct_with_grad = (params_with_grad_count / max(1, total_trainable_params)) * 100.0
                    last_pct_zero_grad = (zero_grad_count / max(1, total_trainable_params)) * 100.0
                last_grad_norm = grad_norm

            batch_n = int(target.size(0))
            train_loss_sum += loss.item() * batch_n
            train_mse_sum += loss_mse.item() * batch_n
            train_rank_sum += loss_rank.item() * batch_n
            train_samples += batch_n
            pbar.set_postfix({"train_loss": f"{loss.item():.4f}", "grad_norm": f"{grad_norm:.2f}"})

        train_denom = max(train_samples, 1)
        train_loss = train_loss_sum / train_denom
        train_mse = train_mse_sum / train_denom
        train_rank = train_rank_sum / train_denom

        # Validation step (separated from combined training loss)
        val_eval = _evaluate_validation(net, loss_fn, val_loader, device, calculate_metrics)
        val_loss = val_eval["val_loss"]
        val_metrics = val_eval["metrics"]
        val_param_records = val_eval["param_records"]
        v_mse = val_metrics["mse"]
        v_rmse = val_metrics["rmse"]
        v_pearson = val_metrics["pearson"]
        v_spearman = val_metrics["spearman"]

        sched_monitor = getattr(t_config, "scheduler_monitor", "val_rmse")
        sched_metric = v_mse if sched_monitor == "val_mse" else v_rmse
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(sched_metric)
        else:
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        lr_str = f"{current_lr:.12e}"

        epoch_time = time.time() - epoch_start_time
        gpu_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

        ckpt_meta = build_checkpoint_metadata(m_config, prep_config, artifact_context=artifact_context)
        if v_rmse < best_val_rmse:
            best_val_rmse = v_rmse
            best_val_loss = min(best_val_loss, val_loss)
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "best_epoch": best_epoch,
                "state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_rmse": best_val_rmse,
                "best_val_loss": best_val_loss,
                "val_loss": val_loss,
                "val_mse": v_mse,
                "val_rmse": v_rmse,
                "val_pearson": v_pearson,
                "val_spearman": v_spearman,
                "current_lr": current_lr,
                "seed": t_config.seed,
                "ranking_seed": ranking_seed,
                "dataloader_seed": dataloader_seed,
                "config": m_config,
                "scenario": scenario,
                "scaler_path": scaler_save_path,
                "preprocessing_config": prep_config,
                **ckpt_meta,
            }, best_ckpt_path)
            logger.info(
                f"Saved BEST checkpoint -> {best_ckpt_path} "
                f"(Epoch {epoch}, Best Val RMSE: {best_val_rmse:.4f}, Val MSE: {v_mse:.4f})"
            )

        es_monitor = getattr(t_config, "early_stopping_monitor", "val_rmse")
        es_metric = v_mse if es_monitor == "val_mse" else v_rmse
        should_stop = early_stopper.step(es_metric, epoch)

        logger.info(
            f"Epoch [{epoch}/{t_config.epochs}] Complete | Time: {epoch_time:.2f}s | "
            f"Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f}, Rank: {train_rank:.4f}) | "
            f"Val Loss: {val_loss:.4f} | Val MSE: {v_mse:.4f} | Val RMSE: {v_rmse:.4f} | Val Pearson: {v_pearson:.4f} | "
            f"Val Spearman: {v_spearman:.4f} | Best Val RMSE: {best_val_rmse:.4f} (Ep {best_epoch}) | "
            f"ES Patience: {early_stopper.counter}/{early_stopper.patience} | LR = {lr_str}"
        )
        logger.info(
            f"  [Gradient Diagnostics] Global Norm: {last_grad_norm:.6f} | Trainable Params: {total_trainable_params} | "
            f"Params w/ Grad: {last_pct_with_grad:.2f}% | Zero Grads: {last_pct_zero_grad:.2f}% | GPU Mem: {gpu_mem_mb:.1f} MB"
        )

        param_stats_lines = []
        for p_name, p_list in val_param_records.items():
            if p_list:
                arr = np.concatenate(p_list, axis=0).flatten()
                param_stats_lines.append(
                    f"{p_name:6s} -> mean: {arr.mean():.4f}, std: {arr.std():.4f}, min: {arr.min():.4f}, max: {arr.max():.4f}"
                )
        logger.info("  [Pharmacological Parameters Val Stats]:\n    " + "\n    ".join(param_stats_lines))

        if epoch % 200 == 0:
            ckpt_path = os.path.join(t_config.checkpoint_dir, f"epoch_{epoch}.ckpt")
            torch.save({
                "epoch": epoch,
                "best_epoch": best_epoch,
                "state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": train_loss,
                "train_mse": train_mse,
                "train_rank": train_rank,
                "best_val_rmse": best_val_rmse,
                "val_loss": val_loss,
                "val_mse": v_mse,
                "val_rmse": v_rmse,
                "val_pearson": v_pearson,
                "val_spearman": v_spearman,
                "current_lr": current_lr,
                "seed": t_config.seed,
                "config": m_config,
                "scenario": scenario,
                "scaler_path": scaler_save_path,
                "preprocessing_config": prep_config,
                **ckpt_meta,
            }, ckpt_path)
            logger.info(f"Saved periodic checkpoint -> {ckpt_path}")

        if should_stop:
            stopped_early = True
            stopping_reason = (
                f"Early stopping triggered at epoch {epoch} "
                f"(no {es_monitor} improvement >= {early_stopper.min_delta} for {early_stopper.patience} epochs)"
            )
            logger.info(stopping_reason)
            break

    # Restore best checkpoint after training or early stopping
    restored_metrics = {}
    if os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        validate_checkpoint_compatibility(
            best_ckpt,
            m_config,
            checkpoint_path=best_ckpt_path,
            expected_context=artifact_context,
        )
        net.load_state_dict(best_ckpt["state_dict"])
        restored_eval = _evaluate_validation(net, loss_fn, val_loader, device, calculate_metrics)
        restored_metrics = restored_eval["metrics"]
        logger.info(
            f"Restored best checkpoint from '{best_ckpt_path}' (Epoch {best_epoch}, Best Val RMSE: {best_val_rmse:.4f}) | "
            f"Restored Val MSE: {restored_metrics['mse']:.4f}, RMSE: {restored_metrics['rmse']:.4f}, "
            f"Pearson: {restored_metrics['pearson']:.4f}, Spearman: {restored_metrics['spearman']:.4f}"
        )

    total_duration = time.time() - run_start_time
    logger.info(
        "Training Summary | "
        f"Seed: {t_config.seed} | Best Epoch: {best_epoch} | Best Val RMSE: {best_val_rmse:.4f} | "
        f"Total Epochs Executed: {epochs_executed} | Early Stopped: {stopped_early} | "
        f"Stopping Reason: {stopping_reason} | Duration: {total_duration:.2f}s | "
        f"Final Restored Val Metrics: {restored_metrics}"
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CancerCombo")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--scenario", type=int, default=1, help="Split scenario (1, 2, or 3)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file to resume training")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override")
    args = parser.parse_args()
    
    run_training(
        config_path=args.config,
        epochs=args.epochs,
        max_samples=args.max_samples,
        scenario=args.scenario,
        resume=args.resume,
        seed=args.seed,
    )

