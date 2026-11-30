"""Configuration schema and YAML loader for Yukawa PINN experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PhysicsConfig:
    """Physical ground-truth parameters."""

    gm: float = 1.0
    true_alpha: float = -0.4
    true_lambda: float = 2.0
    # Optional galaxy disk parameters (used when task == "galaxy_rotation")
    disk_sigma0: float = 1.0
    disk_rd: float = 1.5
    disk_g: float = 1.0


@dataclass
class DataConfig:
    """Sampling and noise configuration for observations and PDE collocation."""

    n_obs: int = 1000
    r_obs_min: float = 0.8
    r_obs_max: float = 4.0
    noise_std: float = 0.01
    n_pde: int = 2000
    r_pde_min: float = 0.5
    r_pde_max: float = 5.0
    n_bc: int = 128
    r_outer: float = 8.0
    seed: int = 42


@dataclass
class ModelConfig:
    """Neural architecture and trainable parameter settings."""

    hidden_dim: int = 64
    num_hidden_layers: int = 3
    activation: str = "tanh"
    initial_alpha_guess: float = 0.0
    initial_lambda_guess: float = 2.0
    learn_alpha: bool = True
    learn_lambda: bool = False


@dataclass
class LossWeightsConfig:
    """Relative weights for composite PINN loss."""

    data: float = 1.0
    pde: float = 0.05
    bc_inner: float = 1.0
    bc_outer: float = 0.05
    alpha_reg: float = 0.0


@dataclass
class TrainingConfig:
    """Optimization hyperparameters."""

    epochs: int = 1500
    learning_rate: float = 1e-3
    alpha_lr: float = 5e-3
    lambda_lr: float = 5e-3
    use_scheduler: bool = True
    scheduler_min_lr: float = 1e-5
    use_lbfgs_refine: bool = False
    lbfgs_steps: int = 50
    log_interval: int = 200
    device: str = "auto"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "yukawa_alpha_discovery"
    task: str = "point_mass"  # "point_mass" or "galaxy_rotation"
    output_dir: str = "outputs"
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(dc_cls: type[Any], values: dict[str, Any] | None) -> Any:
    if not values:
        return dc_cls()
    valid_fields = {f_name for f_name in dc_cls.__dataclass_fields__}
    unknown = set(values.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys for {dc_cls.__name__}: {sorted(unknown)}")
    return dc_cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ExperimentConfig(
        name=raw.get("name", "yukawa_alpha_discovery"),
        task=raw.get("task", "point_mass"),
        output_dir=raw.get("output_dir", "outputs"),
        physics=_merge_dataclass(PhysicsConfig, raw.get("physics")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        loss_weights=_merge_dataclass(LossWeightsConfig, raw.get("loss_weights")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
    )
