"""Command-line interface for running Yukawa-modified gravity PINN experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from yukawa_pinn.config import ExperimentConfig, load_config
from yukawa_pinn.galaxy import GalaxyRotationTrainer
from yukawa_pinn.trainer import PINNTrainer
from yukawa_pinn.visualization import plot_galaxy_diagnostics, plot_point_mass_diagnostics


def run_experiment_from_config(
    config: ExperimentConfig,
    save_artifacts: bool = True,
    verbose: bool = True,
) -> dict:
    """Dispatch experiment based on config.task and optionally save plots/metrics/weights."""
    out_dir = Path(config.output_dir) / config.name

    if config.task == "point_mass":
        result = PINNTrainer(config).train(verbose=verbose)
        if save_artifacts:
            out_dir.mkdir(parents=True, exist_ok=True)
            plot_point_mass_diagnostics(result, config, out_dir)
            torch.save(result.model.state_dict(), out_dir / "model_weights.pt")
            (out_dir / "metrics.json").write_text(
                json.dumps(result.metrics, indent=2), encoding="utf-8"
            )
        return result.metrics

    if config.task == "galaxy_rotation":
        result = GalaxyRotationTrainer(config).train(verbose=verbose)
        if save_artifacts:
            out_dir.mkdir(parents=True, exist_ok=True)
            plot_galaxy_diagnostics(result, config, out_dir)
            torch.save(result.model.state_dict(), out_dir / "model_weights.pt")
            (out_dir / "metrics.json").write_text(
                json.dumps(result.metrics, indent=2), encoding="utf-8"
            )
        return result.metrics

    raise ValueError(f"Unsupported task '{config.task}'. Use 'point_mass' or 'galaxy_rotation'.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yukawa-pinn",
        description="Physics-Informed Neural Network for Repulsive/Yukawa-Modified Gravity",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML experiment config file.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["point_mass", "galaxy_rotation"],
        default="point_mass",
        help="Experiment task when --config is omitted.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--learn-lambda",
        action="store_true",
        help="Enable simultaneous inversion of screening length lambda.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for plots, weights, and metrics.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving plots, model weights, and metrics JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config is not None:
        config = load_config(args.config)
    else:
        config = ExperimentConfig(task=args.task)

    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.learn_lambda:
        config.model.learn_lambda = True
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    run_experiment_from_config(config, save_artifacts=not args.no_save, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
