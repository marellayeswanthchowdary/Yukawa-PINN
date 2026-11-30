"""Automatic-differentiation vector calculus operators for 3D PINNs."""

from __future__ import annotations

import torch


def gradient(scalar_field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute nabla(scalar_field) with respect to coords of shape (N, D)."""
    grad = torch.autograd.grad(
        outputs=scalar_field,
        inputs=coords,
        grad_outputs=torch.ones_like(scalar_field),
        create_graph=True,
        retain_graph=True,
    )[0]
    return grad


def acceleration_from_potential(phi: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute gravitational acceleration g = -nabla(Phi)."""
    return -gradient(phi, coords)


def divergence(vector_field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute divergence nabla . vector_field of shape (N, 1)."""
    div = torch.zeros((coords.shape[0], 1), dtype=coords.dtype, device=coords.device)
    dim = vector_field.shape[1]
    for i in range(dim):
        comp = vector_field[:, i : i + 1]
        dcomp = torch.autograd.grad(
            outputs=comp,
            inputs=coords,
            grad_outputs=torch.ones_like(comp),
            create_graph=True,
            retain_graph=True,
        )[0]
        div = div + dcomp[:, i : i + 1]
    return div


def laplacian_from_acceleration(g: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute laplacian(Phi) = -div(g) where g = -grad(Phi)."""
    return -divergence(g, coords)


def laplacian(scalar_field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Compute nabla^2(scalar_field) directly via nested autograd."""
    grad = gradient(scalar_field, coords)
    return divergence(grad, coords)
