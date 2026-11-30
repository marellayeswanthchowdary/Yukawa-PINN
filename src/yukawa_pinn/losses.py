"""Physics-informed loss terms for Yukawa-modified gravity PINNs."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from yukawa_pinn.config import LossWeightsConfig
from yukawa_pinn.models import RepulsiveGravityPINN
from yukawa_pinn.operators import (
    acceleration_from_potential,
    gradient,
    laplacian_from_acceleration,
)


@dataclass
class LossBreakdown:
    """Scalar loss components for logging and diagnostics."""

    total: torch.Tensor
    data: torch.Tensor
    pde: torch.Tensor
    bc_inner: torch.Tensor
    bc_outer: torch.Tensor
    reg: torch.Tensor


def compute_pinn_losses(
    model: RepulsiveGravityPINN,
    obs_coords: torch.Tensor,
    obs_g: torch.Tensor,
    pde_coords: torch.Tensor,
    origin_coord: torch.Tensor,
    outer_coords: torch.Tensor,
    weights: LossWeightsConfig,
) -> LossBreakdown:
    """Compute composite PINN loss (data + Helmholtz PDE + boundary conditions).

    All coordinate tensors requiring spatial derivatives must have
    ``requires_grad=True`` before calling this function.
    """
    # 1. Trajectory / observational acceleration MSE
    phi_obs = model(obs_coords)
    g_pred = acceleration_from_potential(phi_obs, obs_coords)
    loss_data = torch.mean((g_pred - obs_g) ** 2)

    # 2. Exterior Yukawa-Helmholtz PDE residual on unit Yukawa mode Phi_{Y,1}:
    #    nabla^2 Phi_{Y,1} - (1 / lambda^2) * Phi_{Y,1} = 0
    #    Multiplied by r for uniform conditioning across small and large radii.
    phi_y1 = model.unit_yukawa_potential(pde_coords)
    g_y1 = acceleration_from_potential(phi_y1, pde_coords)
    laplace_phi_y1 = laplacian_from_acceleration(g_y1, pde_coords)

    inv_lam2 = 1.0 / (model.lambda_scale ** 2)
    r_pde = RepulsiveGravityPINN._safe_radius(pde_coords)
    pde_residual = r_pde * (laplace_phi_y1 - inv_lam2 * phi_y1)
    loss_pde = torch.mean(pde_residual ** 2)

    # 3. Inner normalization BC: u_theta(0) = 1
    u_origin = model.yukawa_envelope(origin_coord)
    loss_bc_inner = torch.mean((u_origin - 1.0) ** 2)

    # 4. Outer Robin/Sommerfeld decay BC: du/dr + (1 / lambda) * u = 0
    u_outer = model.yukawa_envelope(outer_coords)
    grad_u_outer = gradient(u_outer, outer_coords)
    r_outer = RepulsiveGravityPINN._safe_radius(outer_coords)
    r_hat_outer = outer_coords / r_outer
    du_dr_outer = torch.sum(grad_u_outer * r_hat_outer, dim=1, keepdim=True)
    robin_residual = du_dr_outer + (1.0 / model.lambda_scale) * u_outer
    loss_bc_outer = torch.mean(robin_residual ** 2)

    # 5. Optional coupling regularization
    loss_reg = torch.mean(model.alpha ** 2)

    total = (
        weights.data * loss_data
        + weights.pde * loss_pde
        + weights.bc_inner * loss_bc_inner
        + weights.bc_outer * loss_bc_outer
        + weights.alpha_reg * loss_reg
    )

    return LossBreakdown(
        total=total,
        data=loss_data,
        pde=loss_pde,
        bc_inner=loss_bc_inner,
        bc_outer=loss_bc_outer,
        reg=loss_reg,
    )
