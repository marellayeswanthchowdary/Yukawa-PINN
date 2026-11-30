"""Diagnostic and publication-quality plots for Yukawa-modified gravity PINNs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from yukawa_pinn.config import ExperimentConfig
from yukawa_pinn.galaxy import GalaxyTrainingResult
from yukawa_pinn.operators import acceleration_from_potential, laplacian_from_acceleration
from yukawa_pinn.physics import YukawaField
from yukawa_pinn.trainer import TrainingResult


def plot_point_mass_diagnostics(
    result: TrainingResult,
    config: ExperimentConfig,
    output_dir: str | Path,
) -> list[Path]:
    """Generate training convergence and radial field comparison plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    hist = result.history
    model = result.model
    field_true = YukawaField(
        GM=config.physics.gm,
        alpha=config.physics.true_alpha,
        lambda_scale=config.physics.true_lambda,
    )
    field_newt = YukawaField(GM=config.physics.gm, alpha=0.0, lambda_scale=config.physics.true_lambda)

    # 1. Training Loss & Parameter Discovery Convergence
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=140)

    ax = axes[0]
    ax.semilogy(hist.epochs, hist.total_loss, label="Total", lw=1.8)
    ax.semilogy(hist.epochs, hist.data_loss, label="Data MSE", lw=1.4)
    ax.semilogy(hist.epochs, hist.pde_loss, label="PDE Residual", lw=1.4)
    ax.semilogy(hist.epochs, hist.bc_loss, label="Boundary", lw=1.2, ls="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("PINN Loss Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(hist.epochs, hist.alpha, label="Estimated alpha", color="#d62728", lw=2.0)
    ax.axhline(
        config.physics.true_alpha,
        color="black",
        ls="--",
        lw=1.5,
        label=f"True alpha ({config.physics.true_alpha:.3f})",
    )
    ax.axhline(0.0, color="gray", ls=":", lw=1.2, label="Newtonian (0.0)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Coupling alpha")
    ax.set_title("Repulsive Coupling Discovery")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(hist.epochs, hist.lambda_scale, label="Estimated lambda", color="#1f77b4", lw=2.0)
    ax.axhline(
        config.physics.true_lambda,
        color="black",
        ls="--",
        lw=1.5,
        label=f"True lambda ({config.physics.true_lambda:.3f})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Screening Scale lambda")
    ax.set_title("Screening Scale Discovery")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    conv_path = out_dir / f"{config.name}_convergence.png"
    fig.savefig(conv_path)
    plt.close(fig)
    saved.append(conv_path)

    # 2. Radial Profile Comparison: Potential, Acceleration Magnitude, Yukawa Envelope, PDE Residual
    r_grid = np.linspace(max(0.35, config.data.r_pde_min), config.data.r_pde_max, 250)
    coords_np = np.zeros((r_grid.size, 3), dtype=np.float32)
    coords_np[:, 0] = r_grid.astype(np.float32)

    coords_t = torch.tensor(coords_np, dtype=torch.float32, device=result.device, requires_grad=True)
    phi_pred_t = model(coords_t)
    g_pred_t = acceleration_from_potential(phi_pred_t, coords_t)
    u_pred_t = model.yukawa_envelope(coords_t)
    phi_y1_t = model.unit_yukawa_potential(coords_t)
    g_y1_t = acceleration_from_potential(phi_y1_t, coords_t)
    lap_y1_t = laplacian_from_acceleration(g_y1_t, coords_t)
    pde_res_t = lap_y1_t - (1.0 / (model.lambda_scale ** 2)) * phi_y1_t

    phi_pred = phi_pred_t.detach().cpu().numpy().ravel()
    g_mag_pred = np.linalg.norm(g_pred_t.detach().cpu().numpy(), axis=1)
    u_pred = u_pred_t.detach().cpu().numpy().ravel()
    pde_res = np.abs(pde_res_t.detach().cpu().numpy().ravel())

    phi_true = field_true.potential(coords_np).ravel()
    g_mag_true = np.linalg.norm(field_true.acceleration(coords_np), axis=1)
    phi_newt = field_newt.potential(coords_np).ravel()
    g_mag_newt = np.linalg.norm(field_newt.acceleration(coords_np), axis=1)
    u_true = np.exp(-r_grid / config.physics.true_lambda)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)

    ax = axes[0, 0]
    ax.plot(r_grid, phi_true, "k-", lw=2.0, label="True Yukawa Potential")
    ax.plot(r_grid, phi_pred, "r--", lw=1.8, label="PINN Predicted")
    ax.plot(r_grid, phi_newt, "b:", lw=1.5, label="Pure Newtonian (alpha=0)")
    ax.set_xlabel("Radius r")
    ax.set_ylabel("Potential Phi(r)")
    ax.set_title("Gravitational Potential Profile")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(r_grid, g_mag_true, "k-", lw=2.0, label="True ||g(r)||")
    ax.plot(r_grid, g_mag_pred, "r--", lw=1.8, label="PINN ||g_theta(r)||")
    ax.plot(r_grid, g_mag_newt, "b:", lw=1.5, label="Pure Newtonian")
    ax.set_xlabel("Radius r")
    ax.set_ylabel("Acceleration Magnitude ||g||")
    ax.set_title("Repulsive Screening Effect on Field Strength")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(r_grid, u_true, "k-", lw=2.0, label="Analytic exp(-r / lambda)")
    ax.plot(r_grid, u_pred, "g--", lw=1.8, label="Learned Envelope u_theta(r)")
    ax.set_xlabel("Radius r")
    ax.set_ylabel("u(r)")
    ax.set_title("Learned Yukawa Screening Profile (No Exponential Hardcoded)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.semilogy(r_grid, np.maximum(pde_res, 1e-10), color="#9467bd", lw=1.8)
    ax.set_xlabel("Radius r")
    ax.set_ylabel("|nabla^2 Phi_{Y,1} - lambda^-2 Phi_{Y,1}|")
    ax.set_title("Exterior Helmholtz PDE Residual")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    prof_path = out_dir / f"{config.name}_profiles.png"
    fig.savefig(prof_path)
    plt.close(fig)
    saved.append(prof_path)
    return saved


def plot_galaxy_diagnostics(
    result: GalaxyTrainingResult,
    config: ExperimentConfig,
    output_dir: str | Path,
) -> list[Path]:
    """Generate galaxy rotation curve fit and parameter convergence plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)

    ax = axes[0]
    ax.errorbar(
        result.r_obs,
        result.v_obs,
        yerr=config.data.noise_std,
        fmt="o",
        ms=4,
        alpha=0.65,
        color="#555555",
        label="Synthetic Doppler Observations",
    )
    ax.plot(result.r_eval, result.v_true_eval, "k-", lw=2.0, label="True Yukawa Disk Curve")
    ax.plot(result.r_eval, result.v_pred_eval, "r--", lw=2.0, label="PINN Fit")
    ax.plot(result.r_eval, result.v_newt_eval, "b:", lw=1.6, label="Newtonian Baryonic Disk")
    ax.set_xlabel("Galactocentric Radius R")
    ax.set_ylabel("Circular Velocity v_c(R)")
    ax.set_title("Exponential Disk Galaxy Rotation Curve")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(result.history.epochs, result.history.alpha, color="#d62728", lw=2.0, label="Estimated alpha")
    ax.axhline(
        config.physics.true_alpha,
        color="black",
        ls="--",
        lw=1.5,
        label=f"True alpha ({config.physics.true_alpha:.3f})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Coupling alpha")
    ax.set_title("Galaxy Coupling Parameter Discovery")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    path = out_dir / f"{config.name}_rotation_curve.png"
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)
    return saved
