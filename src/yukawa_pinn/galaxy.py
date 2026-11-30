"""Galaxy rotation curve PINN extension (exponential baryonic disk + Yukawa fifth force)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from yukawa_pinn.config import ExperimentConfig
from yukawa_pinn.physics import ExponentialDiskYukawaField
from yukawa_pinn.trainer import resolve_device


class GalaxyDiskYukawaPINN(nn.Module):
    """Axisymmetric (R, z) PINN solving the 3D screened Poisson PDE for a thin exponential disk.

    In the upper half-space (R >= 0, z > 0), the unit Yukawa perturbation Phi_{Y,1}(R, z)
    satisfies:
        d^2 Phi_{Y,1}/dR^2 + (1/R) dPhi_{Y,1}/dR + d^2 Phi_{Y,1}/dz^2 - (1/lambda^2) Phi_{Y,1} = 0

    subject to the exact Gauss surface-density Neumann condition on the disk plane (z = 0+):
        dPhi_{Y,1}/dz (R, 0+) = 2 * pi * G * Sigma_0 * exp(-R / R_d).

    Total circular velocity at midplane z = 0 combines the known Newtonian baryonic
    Freeman disk velocity with the learned Yukawa radial acceleration:
        v_c^2(R) = v_Newt^2(R) + alpha * R * (dPhi_{Y,1}/dR)(R, 0).
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 3,
        lambda_scale: float = 4.0,
        initial_alpha_guess: float = 0.0,
        learn_alpha: bool = True,
        learn_lambda: bool = False,
        r_scale: float = 3.0,
        phi_scale: float = 1.0,
    ):
        super().__init__()
        if lambda_scale <= 0.0:
            raise ValueError("lambda_scale must be strictly positive.")
        self.learn_alpha = bool(learn_alpha)
        self.learn_lambda = bool(learn_lambda)
        self.r_scale = float(r_scale)
        self.phi_scale = float(phi_scale)

        alpha_t = torch.tensor([float(initial_alpha_guess)], dtype=torch.float32)
        if self.learn_alpha:
            self.alpha = nn.Parameter(alpha_t)
        else:
            self.register_buffer("alpha", alpha_t)

        log_lam_t = torch.tensor([math.log(float(lambda_scale))], dtype=torch.float32)
        if self.learn_lambda:
            self.log_lambda = nn.Parameter(log_lam_t)
        else:
            self.register_buffer("log_lambda", log_lam_t)

        layers: list[nn.Module] = [nn.Linear(3, hidden_dim), nn.Tanh()]
        for _ in range(max(num_hidden_layers - 1, 0)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    @property
    def lambda_scale(self) -> torch.Tensor:
        return torch.exp(self.log_lambda)

    def forward(self, rz: torch.Tensor) -> torch.Tensor:
        """Predict unit Yukawa potential Phi_{Y,1}(R, z) from cylindrical (R, z)."""
        R = rz[:, 0:1]
        z = rz[:, 1:2]
        sph_r = torch.sqrt(R * R + z * z + 1e-10)
        feats = torch.cat([R / self.r_scale, z / self.r_scale, sph_r / self.r_scale], dim=1)
        return self.phi_scale * self.net(feats)


@dataclass
class GalaxyTrainingHistory:
    epochs: list[int] = field(default_factory=list)
    total_loss: list[float] = field(default_factory=list)
    vel_loss: list[float] = field(default_factory=list)
    pde_loss: list[float] = field(default_factory=list)
    bc_loss: list[float] = field(default_factory=list)
    alpha: list[float] = field(default_factory=list)
    lambda_scale: list[float] = field(default_factory=list)


@dataclass
class GalaxyTrainingResult:
    model: GalaxyDiskYukawaPINN
    history: GalaxyTrainingHistory
    metrics: dict[str, Any]
    r_obs: np.ndarray
    v_obs: np.ndarray
    v_newt_obs: np.ndarray
    r_eval: np.ndarray
    v_true_eval: np.ndarray
    v_newt_eval: np.ndarray
    v_pred_eval: np.ndarray


class GalaxyRotationTrainer:
    """Fits synthetic SPARC-like galaxy rotation curves with GalaxyDiskYukawaPINN."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = resolve_device(config.training.device)

    def train(self, verbose: bool = True) -> GalaxyTrainingResult:
        cfg = self.config
        torch.manual_seed(cfg.data.seed)
        rng = np.random.default_rng(cfg.data.seed)

        disk_field = ExponentialDiskYukawaField(
            sigma0=cfg.physics.disk_sigma0,
            r_d=cfg.physics.disk_rd,
            G=cfg.physics.disk_g,
            alpha=cfg.physics.true_alpha,
            lambda_scale=cfg.physics.true_lambda,
        )

        # Synthetic Doppler rotation curve observations along the midplane
        r_obs_np = np.linspace(cfg.data.r_obs_min, cfg.data.r_obs_max, cfg.data.n_obs)
        v_true_obs, v_newt_obs = disk_field.circular_velocity_components(r_obs_np)
        v_obs_np = np.maximum(
            v_true_obs + cfg.data.noise_std * rng.normal(size=v_true_obs.shape), 0.0
        )

        # Natural potential scale Phi_0 = 2 * pi * G * Sigma_0 * R_d
        phi_scale = 2.0 * np.pi * cfg.physics.disk_g * cfg.physics.disk_sigma0 * cfg.physics.disk_rd
        r_scale = max(2.0 * cfg.physics.disk_rd, 1.0)

        # Collocation points in upper half-space (R > 0, z > 0)
        n_pde = cfg.data.n_pde
        r_pde = rng.uniform(0.05, cfg.data.r_outer, size=(n_pde, 1))
        z_pde = rng.uniform(0.05, cfg.data.r_outer, size=(n_pde, 1))
        rz_pde = torch.tensor(
            np.hstack([r_pde, z_pde]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        # Midplane disk Neumann BC points (z = 0+)
        n_disk_bc = max(256, cfg.data.n_bc)
        r_disk = np.linspace(0.05, cfg.data.r_outer, n_disk_bc).reshape(-1, 1)
        z_disk = np.zeros_like(r_disk)
        rz_disk = torch.tensor(
            np.hstack([r_disk, z_disk]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        sigma_disk = (
            2.0
            * np.pi
            * cfg.physics.disk_g
            * cfg.physics.disk_sigma0
            * np.exp(-r_disk / cfg.physics.disk_rd)
        )
        target_dphi_dz = torch.tensor(sigma_disk, dtype=torch.float32, device=self.device)

        # Symmetry axis BC points (R = 0, z > 0): dPhi/dR = 0
        z_axis = np.linspace(0.1, cfg.data.r_outer, 64).reshape(-1, 1)
        rz_axis = torch.tensor(
            np.hstack([np.zeros_like(z_axis), z_axis]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        # Outer Sommerfeld decay boundary (quarter-circle arc in R >= 0, z >= 0)
        theta_out = rng.uniform(0.05, 0.5 * np.pi - 0.05, size=(cfg.data.n_bc, 1))
        r_out = cfg.data.r_outer * np.cos(theta_out)
        z_out = cfg.data.r_outer * np.sin(theta_out)
        rz_outer = torch.tensor(
            np.hstack([r_out, z_out]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        # Observation tensors
        rz_obs = torch.tensor(
            np.column_stack([r_obs_np, np.zeros_like(r_obs_np)]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        v2_obs_t = torch.tensor(
            (v_obs_np ** 2).reshape(-1, 1), dtype=torch.float32, device=self.device
        )
        v2_newt_t = torch.tensor(
            (v_newt_obs ** 2).reshape(-1, 1), dtype=torch.float32, device=self.device
        )

        model = GalaxyDiskYukawaPINN(
            hidden_dim=cfg.model.hidden_dim,
            num_hidden_layers=cfg.model.num_hidden_layers,
            lambda_scale=cfg.model.initial_lambda_guess,
            initial_alpha_guess=cfg.model.initial_alpha_guess,
            learn_alpha=cfg.model.learn_alpha,
            learn_lambda=cfg.model.learn_lambda,
            r_scale=r_scale,
            phi_scale=phi_scale,
        ).to(self.device)

        net_optimizer = torch.optim.Adam(model.net.parameters(), lr=cfg.training.learning_rate)
        param_list = []
        if model.learn_alpha:
            param_list.append({"params": [model.alpha], "lr": cfg.training.alpha_lr})
        if model.learn_lambda:
            param_list.append({"params": [model.log_lambda], "lr": cfg.training.lambda_lr})
        phys_optimizer = torch.optim.Adam(param_list) if param_list else None

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                net_optimizer,
                T_max=max(cfg.training.epochs, 1),
                eta_min=cfg.training.scheduler_min_lr,
            )
            if cfg.training.use_scheduler
            else None
        )

        warmup_epochs = min(150, max(cfg.training.epochs // 4, 50))
        history = GalaxyTrainingHistory()
        t_start = time.perf_counter()

        if verbose:
            print(
                f"[{cfg.name}] Galaxy Disk PINN | True alpha={cfg.physics.true_alpha:.4f}, "
                f"lambda={cfg.physics.true_lambda:.4f}"
            )
            print("Epoch | Total Loss | Vel MSE    | PDE Res    | BC Loss    | Alpha    | Lambda")
            print("-" * 82)

        for epoch in range(1, cfg.training.epochs + 1):
            net_optimizer.zero_grad()
            if phys_optimizer is not None:
                phys_optimizer.zero_grad()

            # 1. Rotation curve velocity squared loss: v_c^2 = v_Newt^2 + alpha * R * dPhi_{Y,1}/dR
            phi_obs = model(rz_obs)
            grad_obs = torch.autograd.grad(
                phi_obs, rz_obs, grad_outputs=torch.ones_like(phi_obs), create_graph=True
            )[0]
            dphi_dr_obs = grad_obs[:, 0:1]
            r_col = rz_obs[:, 0:1]
            v2_pred = v2_newt_t + model.alpha * r_col * dphi_dr_obs
            loss_vel = torch.mean((v2_pred - v2_obs_t) ** 2)

            # 2. Axisymmetric 3D Helmholtz PDE in z > 0 (normalized by phi_scale)
            phi_pde = model(rz_pde)
            grad_pde = torch.autograd.grad(
                phi_pde, rz_pde, grad_outputs=torch.ones_like(phi_pde), create_graph=True
            )[0]
            dphi_dr = grad_pde[:, 0:1]
            dphi_dz = grad_pde[:, 1:2]
            d2phi_dr2 = torch.autograd.grad(
                dphi_dr, rz_pde, grad_outputs=torch.ones_like(dphi_dr), create_graph=True
            )[0][:, 0:1]
            d2phi_dz2 = torch.autograd.grad(
                dphi_dz, rz_pde, grad_outputs=torch.ones_like(dphi_dz), create_graph=True
            )[0][:, 1:2]

            r_pde_t = rz_pde[:, 0:1]
            inv_lam2 = 1.0 / (model.lambda_scale ** 2)
            pde_res = (
                r_pde_t * (d2phi_dr2 + d2phi_dz2 - inv_lam2 * phi_pde) + dphi_dr
            ) / phi_scale
            loss_pde = torch.mean(pde_res ** 2)

            # 3. Disk midplane Neumann jump BC: dPhi_{Y,1}/dz(R, 0+) = 2 * pi * G * Sigma(R)
            phi_disk = model(rz_disk)
            grad_disk = torch.autograd.grad(
                phi_disk, rz_disk, grad_outputs=torch.ones_like(phi_disk), create_graph=True
            )[0]
            loss_disk_bc = torch.mean(((grad_disk[:, 1:2] - target_dphi_dz) / phi_scale) ** 2)

            # 4. Axis symmetry BC: dPhi/dR(0, z) = 0
            phi_axis = model(rz_axis)
            grad_axis = torch.autograd.grad(
                phi_axis, rz_axis, grad_outputs=torch.ones_like(phi_axis), create_graph=True
            )[0]
            loss_axis_bc = torch.mean((grad_axis[:, 0:1] / phi_scale) ** 2)

            # 5. Outer spherical Sommerfeld decay BC: dPhi/dr_sph + (1/r_sph + 1/lam)*Phi = 0
            phi_out = model(rz_outer)
            grad_out = torch.autograd.grad(
                phi_out, rz_outer, grad_outputs=torch.ones_like(phi_out), create_graph=True
            )[0]
            r_sph_out = torch.sqrt(torch.sum(rz_outer ** 2, dim=1, keepdim=True) + 1e-10)
            radial_deriv = torch.sum(grad_out * (rz_outer / r_sph_out), dim=1, keepdim=True)
            outer_res = (
                radial_deriv + (1.0 / r_sph_out + 1.0 / model.lambda_scale) * phi_out
            ) / phi_scale
            loss_outer_bc = torch.mean(outer_res ** 2)

            loss_bc = loss_disk_bc + 0.5 * loss_axis_bc + 0.5 * loss_outer_bc
            # During warmup, solve the linear Yukawa Helmholtz PDE + disk BC before fitting alpha
            vel_weight = 0.0 if epoch <= warmup_epochs else cfg.loss_weights.data
            total_loss = (
                vel_weight * loss_vel
                + cfg.loss_weights.pde * loss_pde
                + cfg.loss_weights.bc_inner * loss_bc
            )
            total_loss.backward()
            net_optimizer.step()
            if phys_optimizer is not None and epoch > warmup_epochs:
                phys_optimizer.step()
            if scheduler is not None:
                scheduler.step()

            history.epochs.append(epoch)
            history.total_loss.append(float(total_loss.item()))
            history.vel_loss.append(float(loss_vel.item()))
            history.pde_loss.append(float(loss_pde.item()))
            history.bc_loss.append(float(loss_bc.item()))
            history.alpha.append(float(model.alpha.item()))
            history.lambda_scale.append(float(model.lambda_scale.item()))

            if verbose and (epoch == 1 or epoch % cfg.training.log_interval == 0 or epoch == cfg.training.epochs):
                print(
                    f"{epoch:5d} | {total_loss.item():.4e} | {loss_vel.item():.4e} | "
                    f"{loss_pde.item():.4e} | {loss_bc.item():.4e} | "
                    f"{model.alpha.item():8.5f} | {model.lambda_scale.item():7.4f}"
                )

        elapsed = time.perf_counter() - t_start

        # Evaluate on dense radial grid
        r_eval = np.linspace(cfg.data.r_obs_min, cfg.data.r_obs_max, 120)
        v_true_eval, v_newt_eval = disk_field.circular_velocity_components(r_eval)
        rz_eval = torch.tensor(
            np.column_stack([r_eval, np.zeros_like(r_eval)]),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        phi_eval = model(rz_eval)
        dphi_dr_eval = torch.autograd.grad(
            phi_eval, rz_eval, grad_outputs=torch.ones_like(phi_eval)
        )[0][:, 0:1]
        v2_pred_eval = (v_newt_eval.reshape(-1, 1) ** 2) + (
            model.alpha.item() * r_eval.reshape(-1, 1) * dphi_dr_eval.detach().cpu().numpy()
        )
        v_pred_eval = np.sqrt(np.maximum(v2_pred_eval.ravel(), 0.0))

        v_rmse = float(np.sqrt(np.mean((v_pred_eval - v_true_eval) ** 2)))
        est_alpha = float(model.alpha.item())
        est_lambda = float(model.lambda_scale.item())
        alpha_err_pct = abs((est_alpha - cfg.physics.true_alpha) / cfg.physics.true_alpha) * 100.0
        lam_err_pct = abs((est_lambda - cfg.physics.true_lambda) / cfg.physics.true_lambda) * 100.0

        metrics = {
            "true_alpha": float(cfg.physics.true_alpha),
            "estimated_alpha": est_alpha,
            "alpha_rel_error_pct": alpha_err_pct,
            "true_lambda": float(cfg.physics.true_lambda),
            "estimated_lambda": est_lambda,
            "lambda_rel_error_pct": lam_err_pct,
            "velocity_rmse": v_rmse,
            "elapsed_seconds": elapsed,
        }

        if verbose:
            print("\nGalaxy Rotation Curve Inversion Completed.")
            print(f"Elapsed Time: {elapsed:.2f}s | Velocity RMSE: {v_rmse:.4e}")
            print(
                f"Alpha: true={cfg.physics.true_alpha:.4f}, est={est_alpha:.4f} "
                f"(err={alpha_err_pct:.2f}%)"
            )

        return GalaxyTrainingResult(
            model=model,
            history=history,
            metrics=metrics,
            r_obs=r_obs_np,
            v_obs=v_obs_np,
            v_newt_obs=v_newt_obs,
            r_eval=r_eval,
            v_true_eval=v_true_eval,
            v_newt_eval=v_newt_eval,
            v_pred_eval=v_pred_eval,
        )
