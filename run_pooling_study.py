"""Run one arm of the paired C1 stream-pooling study in a fresh directory."""
import argparse
import json
from pathlib import Path
import time

import torch
import yaml

from cancercombo import CancerCombo
from config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("attention", "mean"))
    parser.add_argument("--scenario", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("experiments"))
    parser.add_argument("--prepare-only", action="store_true",
                        help="Save configuration and counts without training.")
    args = parser.parse_args()

    variant = "cancercombo_candidate_c1"
    if args.mode == "mean":
        variant += "_ablation_mean_pooling"
    run = args.output_root / variant / f"scenario{args.scenario}" / f"seed{args.seed}"
    run.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8-sig"))
    config["model"]["pooling_mode"] = args.mode
    checkpoints = run / "checkpoints"
    config["training"].update(seed=args.seed, checkpoint_dir=checkpoints.as_posix())
    snapshot = run / "config.yaml"
    snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    model_config, training_config = load_config(str(snapshot))
    model = CancerCombo(model_config)
    pools = (model.drug_encoder.chem_attn, model.drug_encoder.bio_attn)
    counts = {
        "total_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "pooling_trainable": sum(p.numel() for pool in pools for p in pool.parameters() if p.requires_grad),
    }
    (run / "parameters.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    del model
    if args.prepare_only:
        return

    from train import run_training
    from evaluate import run_evaluation
    from export_scenario_predictions import export_predictions
    from logger import setup_logger

    for name, filename in (("CancerCombo Train", "train.log"), ("CancerCombo Eval", "evaluation.log"),
                           ("PredictionExporter", "export.log")):
        setup_logger(name, str(run / filename))
    start = time.perf_counter()
    run_training(config_path=str(snapshot), scenario=args.scenario)
    training_seconds = time.perf_counter() - start
    checkpoint = checkpoints / "cancercombo_best.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    options = dict(config_path=str(snapshot), scenario=args.scenario, checkpoint_path=str(checkpoint))
    results = run_evaluation(**options)
    results.update(training_seconds=training_seconds, seed=args.seed, scenario=args.scenario,
                   pooling_mode=args.mode, torch_version=torch.__version__)
    (run / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    export_predictions(**options, batch_size=training_config.batch_size,
                       output_csv=str(run / "predictions.csv"), output_excel=str(run / "predictions.xlsx"))


if __name__ == "__main__":
    main()
