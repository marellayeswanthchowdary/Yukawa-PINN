"""Analytical and finite-difference verification of physics ground-truth models."""

from __future__ import annotations

import unittest

import numpy as np

from yukawa_pinn.physics import ExponentialDiskYukawaField, YukawaField


class TestPhysicsFields(unittest.TestCase):
    def test_yukawa_reduces_to_newton_at_zero_alpha(self) -> None:
        rng = np.random.default_rng(0)
        coords = rng.uniform(0.5, 4.0, size=(50, 3))
        newt = YukawaField(GM=1.5, alpha=0.0, lambda_scale=2.0)
        phi, g = newt.compute_field(coords)

        r = np.linalg.norm(coords, axis=1, keepdims=True)
        expected_phi = -1.5 / r
        expected_g = -1.5 * coords / (r**3)
        np.testing.assert_allclose(phi, expected_phi, rtol=1e-12)
        np.testing.assert_allclose(g, expected_g, rtol=1e-12)

    def test_yukawa_repulsive_reduces_inward_pull(self) -> None:
        coords = np.array([[1.5, 0.0, 0.0], [2.5, 0.0, 0.0]])
        f_newt = YukawaField(GM=1.0, alpha=0.0, lambda_scale=2.0)
        f_rep = YukawaField(GM=1.0, alpha=-0.4, lambda_scale=2.0)

        g_newt = np.linalg.norm(f_newt.acceleration(coords), axis=1)
        g_rep = np.linalg.norm(f_rep.acceleration(coords), axis=1)
        self.assertTrue(np.all(g_rep < g_newt))

    def test_yukawa_acceleration_matches_finite_difference(self) -> None:
        field = YukawaField(GM=1.2, alpha=-0.4, lambda_scale=2.0)
        pts = np.array([[1.2, -0.7, 0.9], [-2.1, 1.4, 0.5]])
        g_analytic = field.acceleration(pts)

        eps = 1e-6
        g_fd = np.zeros_like(pts)
        for d in range(3):
            shift = np.zeros_like(pts)
            shift[:, d] = eps
            phi_plus = field.potential(pts + shift)[:, 0]
            phi_minus = field.potential(pts - shift)[:, 0]
            g_fd[:, d] = -(phi_plus - phi_minus) / (2.0 * eps)

        np.testing.assert_allclose(g_analytic, g_fd, rtol=1e-6, atol=1e-7)

    def test_yukawa_exterior_laplacian_satisfies_helmholtz(self) -> None:
        field = YukawaField(GM=1.0, alpha=-0.4, lambda_scale=2.0)
        pts = np.array([[1.3, 0.8, -0.6], [-1.8, 1.1, 1.7]])

        eps = 1e-4
        lap_fd = np.zeros((pts.shape[0], 1))
        phi_y0 = field.potential(pts) - field.newtonian_potential(pts)
        for d in range(3):
            shift = np.zeros_like(pts)
            shift[:, d] = eps
            phi_p = field.potential(pts + shift) - field.newtonian_potential(pts + shift)
            phi_m = field.potential(pts - shift) - field.newtonian_potential(pts - shift)
            lap_fd += (phi_p - 2.0 * phi_y0 + phi_m) / (eps**2)

        lap_analytic = field.laplacian(pts)
        np.testing.assert_allclose(lap_analytic, lap_fd, rtol=1e-5, atol=1e-6)

    def test_exponential_disk_reduces_to_freeman_at_zero_alpha(self) -> None:
        disk = ExponentialDiskYukawaField(
            sigma0=1.0, r_d=1.5, G=1.0, alpha=0.0, lambda_scale=4.0
        )
        radii = np.linspace(0.5, 6.0, 10)
        v_tot, v_newt = disk.circular_velocity_components(radii)
        np.testing.assert_allclose(v_tot, v_newt, rtol=1e-12)

    def test_exponential_disk_repulsive_reduces_circular_velocity(self) -> None:
        disk_rep = ExponentialDiskYukawaField(
            sigma0=1.0, r_d=1.5, G=1.0, alpha=-0.35, lambda_scale=4.0
        )
        radii = np.linspace(0.8, 6.0, 8)
        v_tot, v_newt = disk_rep.circular_velocity_components(radii)
        self.assertTrue(np.all(v_tot < v_newt))


if __name__ == "__main__":
    unittest.main()
