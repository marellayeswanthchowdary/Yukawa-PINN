"""Verification of PyTorch autograd differential operators."""

from __future__ import annotations

import unittest

import torch

from yukawa_pinn.operators import (
    acceleration_from_potential,
    laplacian,
    laplacian_from_acceleration,
)


class TestAutogradOperators(unittest.TestCase):
    def test_gradient_and_laplacian_of_harmonic_newtonian_potential(self) -> None:
        coords = torch.tensor(
            [[1.2, -0.8, 0.5], [0.7, 1.5, -1.1], [-2.0, 0.3, 0.9]],
            dtype=torch.float64,
            requires_grad=True,
        )
        r = torch.norm(coords, dim=1, keepdim=True)
        phi = -1.0 / r

        g = acceleration_from_potential(phi, coords)
        expected_g = -coords / (r**3)
        self.assertTrue(torch.allclose(g, expected_g, rtol=1e-10, atol=1e-10))

        lap = laplacian_from_acceleration(g, coords)
        self.assertTrue(torch.allclose(lap, torch.zeros_like(lap), atol=1e-10))

    def test_laplacian_of_yukawa_potential_satisfies_helmholtz(self) -> None:
        coords = torch.tensor(
            [[1.0, 0.5, -0.5], [-1.3, 0.9, 1.2]],
            dtype=torch.float64,
            requires_grad=True,
        )
        lam = 2.0
        r = torch.norm(coords, dim=1, keepdim=True)
        phi_y = -(1.0 / r) * torch.exp(-r / lam)

        lap_phi = laplacian(phi_y, coords)
        expected = phi_y / (lam**2)
        self.assertTrue(torch.allclose(lap_phi, expected, rtol=1e-10, atol=1e-10))


if __name__ == "__main__":
    unittest.main()
