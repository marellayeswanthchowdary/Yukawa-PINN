"""Physics-Informed Neural Networks for Repulsive/Yukawa-Modified Gravity."""

from yukawa_pinn.config import ExperimentConfig, load_config
from yukawa_pinn.models import RepulsiveGravityPINN
from yukawa_pinn.operators import acceleration_from_potential, gradient, laplacian, laplacian_from_acceleration
from yukawa_pinn.physics import ExponentialDiskYukawaField, YukawaField
from yukawa_pinn.trainer import PINNTrainer, TrainingResult

__all__ = [
    "ExperimentConfig",
    "load_config",
    "YukawaField",
    "ExponentialDiskYukawaField",
    "RepulsiveGravityPINN",
    "gradient",
    "acceleration_from_potential",
    "laplacian_from_acceleration",
    "laplacian",
    "PINNTrainer",
    "TrainingResult",
]
