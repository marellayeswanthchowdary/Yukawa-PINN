"""Training loop, parameter inversion, and evaluation for Yukawa PINNs."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import torch

from yukawa_pinn.config import ExperimentConfig
from yukawa_pinn.losses import compute_pinn_losses
from yukawa_pinn.models import RepulsiveGravityPINN
from yukawa_pinn.operators import acceleration_from_potential, laplacian_from_acceleration
from yukawa_pinn.physics import YukawaField, sample_spherical_shell


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


@dataclass
class TrainingHistory:
    epochs: list[int] = field(default_factory=list)
    total_loss: list[float] = field(default_factory=list)
    data_loss: list[float] = field(default_factory=list)
    pde_loss: list[float] = field(default_factory=list)
    bc_loss: list[float] = field(default_factory=list)
    alpha: list[float] = field(default_factory=list)
    lambda_scale: list[float] = field(default_factory=list)


@dataclass
class TrainingResult:
    model: RepulsiveGravityPINN
    history: TrainingHistory
    metrics: dict[str, Any]
    obs_coords: np.ndarray
    obs_g: np.ndarray
    pde_coords: np.ndarray
    device: torch.device


class PINNTrainer:
    """Trains RepulsiveGravityPINN to recover field potential and Yukawa parameters."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = resolve_device(config.training.device)

    def _build_datasets(self) -> tuple[torch.Tensor, ...]:
        cfg = self.config
        rng = np.random.default_rng(cfg.data.seed)

        field = YukawaField(
            GM=cfg.physics.gm,
            alpha=cfg.physics.true_alpha,
            lambda_scale=cfg.physics.true_lambda,
        )

        # 1. Observational acceleration data with Gaussian sensor noise
        obs_coords_np = sample_spherical_shell(
            cfg.data.n_obs, cfg.data.r_obs_min, cfg.data.r_obs_max, rng
        )
        _, obs_g_clean = field.compute_field(obs_coords_np)
        obs_g_np = obs_g_clean + cfg.data.noise_std * rng.normal(size=obs_g_clean.shape)

        # 2. Exterior PDE collocation points (log-uniform + uniform blend for radial coverage)
        n_pde = cfg.data.n_pde
        n_inner = n_pde // 3
        n_outer = n_pde - n_inner
        r_inner = np.exp(
            rng.uniform(
                np.log(max(cfg.data.r_pde_min, 0.05)),
                np.log(max(cfg.data.r_obs_max, cfg.data.r_pde_min + 0.1)),
                size=(n_inner, 1),
            )
        )
        dirs_inner = rng.normal(size=(n_inner, 3))
        dirs_inner /= np.maximum(np.linalg.norm(dirs_inner, axis=1, keepdims=True), 1e-12)
        pde_inner = r_inner * dirs_inner
        pde_outer = sample_spherical_shell(
            n_outer, cfg.data.r_pde_min, cfg.data.r_pde_max, rng
        )
        pde_coords_np = np.vstack([pde_inner, pde_outer])

        # 3. Outer Robin boundary shell
        outer_coords_np = sample_spherical_shell(
            cfg.data.n_bc, cfg.data.r_outer, cfg.data.r_outer, rng
        )

        obs_coords = torch.tensor(
            obs_coords_np, dtype=torch.float32, device=self.device, requires_grad=True
        )
        obs_g = torch.tensor(obs_g_np, dtype=torch.float32, device=self.device)
        pde_coords = torch.tensor(
            pde_coords_np, dtype=torch.float32, device=self.device, requires_grad=True
        )
        origin_coord = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
        outer_coords = torch.tensor(
            outer_coords_np, dtype=torch.float32, device=self.device, requires_grad=True
        )
        return (
            obs_coords,
            obs_g,
            pde_coords,
            origin_coord,
            outer_coords,
            obs_coords_np,
            obs_g_np,
            pde_coords_np,
        )

    def _build_model(self) -> RepulsiveGravityPINN:
        mcfg = self.config.model
        pcfg = self.config.physics
        model = RepulsiveGravityPINN(
            hidden_dim=mcfg.hidden_dim,
            num_hidden_layers=mcfg.num_hidden_layers,
            activation=mcfg.activation,
            GM=pcfg.gm,
            lambda_scale=mcfg.initial_lambda_guess,
            initial_alpha_guess=mcfg.initial_alpha_guess,
            learn_alpha=mcfg.learn_alpha,
            learn_lambda=mcfg.learn_lambda,
        )
        return model.to(self.device)

    def _build_optimizer(
        self, model: RepulsiveGravityPINN
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
        tcfg = self.config.training
        param_groups: list[dict[str, Any]] = [
            {"params": list(model.net.parameters()), "lr": tcfg.learning_rate}
        ]
        if model.learn_alpha:
            param_groups.append({"params": [model.alpha], "lr": tcfg.alpha_lr})
        if model.learn_lambda:
            param_groups.append({"params": [model.log_lambda], "lr": tcfg.lambda_lr})

        optimizer = torch.optim.Adam(param_groups)
        scheduler = None
        if tcfg.use_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(tcfg.epochs, 1),
                eta_min=tcfg.scheduler_min_lr,
            )
        return optimizer, scheduler

    def evaluate(
        self,
        model: RepulsiveGravityPINN,
        n_test: int = 1000,
    ) -> dict[str, float]:
        """Evaluate potential, acceleration, PDE residual, and parameter errors."""
        cfg = self.config
        rng = np.random.default_rng(cfg.data.seed + 999)
        field = YukawaField(
            GM=cfg.physics.gm,
            alpha=cfg.physics.true_alpha,
            lambda_scale=cfg.physics.true_lambda,
        )

        test_coords_np = sample_spherical_shell(
            n_test, cfg.data.r_obs_min, cfg.data.r_obs_max, rng
        )
        phi_true_np, g_true_np = field.compute_field(test_coords_np)

        test_coords = torch.tensor(
            test_coords_np, dtype=torch.float32, device=self.device, requires_grad=True
        )
        phi_pred = model(test_coords)
        g_pred = acceleration_from_potential(phi_pred, test_coords)

        phi_y1 = model.unit_yukawa_potential(test_coords)
        g_y1 = acceleration_from_potential(phi_y1, test_coords)
        lap_y1 = laplacian_from_acceleration(g_y1, test_coords)
        pde_res = lap_y1 - (1.0 / (model.lambda_scale ** 2)) * phi_y1

        phi_pred_np = phi_pred.detach().cpu().numpy()
        g_pred_np = g_pred.detach().cpu().numpy()
        pde_rmse = float(torch.sqrt(torch.mean(pde_res ** 2)).item())

        phi_rmse = float(np.sqrt(np.mean((phi_pred_np - phi_true_np) ** 2)))
        phi_rel_l2 = float(
            np.linalg.norm(phi_pred_np - phi_true_np)
            / max(np.linalg.norm(phi_true_np), 1e-12)
        )
        g_rmse = float(np.sqrt(np.mean((g_pred_np - g_true_np) ** 2)))
        g_rel_l2 = float(
            np.linalg.norm(g_pred_np - g_true_np)
            / max(np.linalg.norm(g_true_np), 1e-12)
        )

        est_alpha = float(model.alpha.item())
        est_lambda = float(model.lambda_scale.item())
        alpha_abs_err = abs(est_alpha - cfg.physics.true_alpha)
        alpha_rel_pct = (
            alpha_abs_err / max(abs(cfg.physics.true_alpha), 1e-12)
        ) * 100.0
        lambda_abs_err = abs(est_lambda - cfg.physics.true_lambda)
        lambda_rel_pct = (
            lambda_abs_err / max(abs(cfg.physics.true_lambda), 1e-12)
        ) * 100.0

        return {
            "true_alpha": float(cfg.physics.true_alpha),
            "estimated_alpha": est_alpha,
            "alpha_abs_error": alpha_abs_err,
            "alpha_rel_error_pct": alpha_rel_pct,
            "true_lambda": float(cfg.physics.true_lambda),
            "estimated_lambda": est_lambda,
            "lambda_abs_error": lambda_abs_err,
            "lambda_rel_error_pct": lambda_rel_pct,
            "potential_rmse": phi_rmse,
            "potential_rel_l2": phi_rel_l2,
            "acceleration_rmse": g_rmse,
            "acceleration_rel_l2": g_rel_l2,
            "pde_residual_rmse": pde_rmse,
        }

    def train(self, verbose: bool = True) -> TrainingResult:
        """Run full training and parameter discovery."""
        torch.manual_seed(self.config.data.seed)
        np.random.seed(self.config.data.seed)

        (
            obs_coords,
            obs_g,
            pde_coords,
            origin_coord,
            outer_coords,
            obs_coords_np,
            obs_g_np,
            pde_coords_np,
        ) = self._build_datasets()

        model = self._build_model()
        optimizer, scheduler = self._build_optimizer(model)
        tcfg = self.config.training
        wcfg = self.config.loss_weights

        history = TrainingHistory()
        t_start = time.perf_counter()

        if verbose:
            print(
                f"[{self.config.name}] Device={self.device} | "
                f"True alpha={self.config.physics.true_alpha:.4f}, "
                f"lambda={self.config.physics.true_lambda:.4f}"
            )
            print(
                f"Initial alpha={model.alpha.item():.4f}, "
                f"lambda={model.lambda_scale.item():.4f}\n"
            )
            print("Epoch | Total Loss | Data MSE   | PDE Res    | BC Loss    | Alpha    | Lambda")
            print("-" * 82)

        for epoch in range(1, tcfg.epochs + 1):
            optimizer.zero_grad()
            losses = compute_pinn_losses(
                model=model,
                obs_coords=obs_coords,
                obs_g=obs_g,
                pde_coords=pde_coords,
                origin_coord=origin_coord,
                outer_coords=outer_coords,
                weights=wcfg,
            )
            losses.total.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            bc_total = float((losses.bc_inner + losses.bc_outer).item())
            history.epochs.append(epoch)
            history.total_loss.append(float(losses.total.item()))
            history.data_loss.append(float(losses.data.item()))
            history.pde_loss.append(float(losses.pde.item()))
            history.bc_loss.append(bc_total)
            history.alpha.append(float(model.alpha.item()))
            history.lambda_scale.append(float(model.lambda_scale.item()))

            if verbose and (epoch == 1 or epoch % tcfg.log_interval == 0 or epoch == tcfg.epochs):
                print(
                    f"{epoch:5d} | {losses.total.item():.4e} | {losses.data.item():.4e} | "
                    f"{losses.pde.item():.4e} | {bc_total:.4e} | "
                    f"{model.alpha.item():8.5f} | {model.lambda_scale.item():7.4f}"
                )

        if tcfg.use_lbfgs_refine and tcfg.lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS(
                [p for p in model.parameters() if p.requires_grad],
                lr=0.5,
                max_iter=tcfg.lbfgs_steps,
                line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                lbfgs.zero_grad()
                losses_l = compute_pinn_losses(
                    model=model,
                    obs_coords=obs_coords,
                    obs_g=obs_g,
                    pde_coords=pde_coords,
                    origin_coord=origin_coord,
                    outer_coords=outer_coords,
                    weights=wcfg,
                )
                losses_l.total.backward()
                return losses_l.total

            lbfgs.step(_closure)

        elapsed = time.perf_counter() - t_start
        metrics = self.evaluate(model)
        metrics["elapsed_seconds"] = elapsed

        if verbose:
            print("\nInversion Completed.")
            print(f"Elapsed Time:     {elapsed:.2f}s")
            print(
                f"Alpha:  true={metrics['true_alpha']:.5f}, "
                f"est={metrics['estimated_alpha']:.5f} "
                f"(err={metrics['alpha_rel_error_pct']:.2f}%)"
            )
            print(
                f"Lambda: true={metrics['true_lambda']:.5f}, "
                f"est={metrics['estimated_lambda']:.5f} "
                f"(err={metrics['lambda_rel_error_pct']:.2f}%)"
            )
            print(
                f"Potential Rel L2: {metrics['potential_rel_l2']:.4e} | "
                f"Accel Rel L2: {metrics['acceleration_rel_l2']:.4e}"
            )

        return TrainingResult(
            model=model,
            history=history,
            metrics=metrics,
            obs_coords=obs_coords_np,
            obs_g=obs_g_np,
            pde_coords=pde_coords_np,
            device=self.device,
        )
