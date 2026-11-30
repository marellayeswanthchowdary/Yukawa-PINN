"""End-to-end PINN training and inverse parameter discovery integration tests."""

from __future__ import annotations

import unittest

from yukawa_pinn.config import (
    DataConfig,
    ExperimentConfig,
    LossWeightsConfig,
    ModelConfig,
    PhysicsConfig,
    TrainingConfig,
)
from yukawa_pinn.galaxy import GalaxyRotationTrainer
from yukawa_pinn.trainer import PINNTrainer


class TestPINNTraining(unittest.TestCase):
    def test_alpha_discovery_point_mass(self) -> None:
        cfg = ExperimentConfig(
            name="test_alpha_only",
            physics=PhysicsConfig(gm=1.0, true_alpha=-0.4, true_lambda=2.0),
            data=DataConfig(n_obs=256, n_pde=256, r_pde_min=0.15, n_bc=64, seed=7),
            model=ModelConfig(
                hidden_dim=32,
                num_hidden_layers=3,
                initial_alpha_guess=0.0,
                initial_lambda_guess=2.0,
                learn_alpha=True,
                learn_lambda=False,
            ),
            loss_weights=LossWeightsConfig(data=1.0, pde=0.1, bc_inner=0.0, bc_outer=0.05),
            training=TrainingConfig(epochs=300, alpha_lr=8e-3, log_interval=300),
        )
        result = PINNTrainer(cfg).train(verbose=False)
        self.assertLess(result.metrics["alpha_rel_error_pct"], 5.0)
        self.assertLess(result.metrics["potential_rel_l2"], 0.02)
        self.assertLess(result.metrics["acceleration_rel_l2"], 0.03)

    def test_joint_alpha_and_lambda_discovery(self) -> None:
        cfg = ExperimentConfig(
            name="test_joint",
            physics=PhysicsConfig(gm=1.0, true_alpha=-0.4, true_lambda=2.0),
            data=DataConfig(n_obs=256, n_pde=256, r_pde_min=0.15, n_bc=64, seed=11),
            model=ModelConfig(
                hidden_dim=32,
                num_hidden_layers=3,
                initial_alpha_guess=0.0,
                initial_lambda_guess=1.3,
                learn_alpha=True,
                learn_lambda=True,
            ),
            loss_weights=LossWeightsConfig(data=1.0, pde=0.2, bc_inner=0.0, bc_outer=0.1),
            training=TrainingConfig(
                epochs=500,
                alpha_lr=1e-2,
                lambda_lr=2e-2,
                scheduler_min_lr=1e-4,
                log_interval=500,
            ),
        )
        result = PINNTrainer(cfg).train(verbose=False)
        self.assertLess(result.metrics["alpha_rel_error_pct"], 8.0)
        self.assertLess(result.metrics["lambda_rel_error_pct"], 12.0)

    def test_galaxy_rotation_curve_inversion(self) -> None:
        cfg = ExperimentConfig(
            name="test_galaxy",
            task="galaxy_rotation",
            physics=PhysicsConfig(
                true_alpha=-0.35,
                true_lambda=4.0,
                disk_sigma0=1.0,
                disk_rd=1.5,
                disk_g=1.0,
            ),
            data=DataConfig(
                n_obs=25,
                r_obs_min=0.8,
                r_obs_max=7.0,
                noise_std=0.01,
                n_pde=200,
                r_pde_max=8.0,
                n_bc=64,
                r_outer=10.0,
                seed=5,
            ),
            model=ModelConfig(
                hidden_dim=48,
                num_hidden_layers=3,
                initial_alpha_guess=0.0,
                initial_lambda_guess=4.0,
                learn_alpha=True,
                learn_lambda=False,
            ),
            loss_weights=LossWeightsConfig(data=1.0, pde=2.0, bc_inner=5.0, bc_outer=0.5),
            training=TrainingConfig(epochs=700, learning_rate=2e-3, alpha_lr=3e-2, log_interval=700),
        )
        result = GalaxyRotationTrainer(cfg).train(verbose=False)
        self.assertLess(result.metrics["alpha_rel_error_pct"], 15.0)
        self.assertLess(result.metrics["velocity_rmse"], 0.05)


if __name__ == "__main__":
    unittest.main()
