"""Analytical ground-truth fields for Yukawa-modified gravity."""

from __future__ import annotations

import numpy as np
from scipy import integrate, special


def sample_spherical_shell(
    n_points: int,
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniformly sample 3D directions with radii in [r_min, r_max]."""
    radii = rng.uniform(r_min, r_max, size=(n_points, 1))
    directions = rng.normal(size=(n_points, 3))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(norms, 1e-12)
    return radii * directions


class YukawaField:
    """Point-mass gravitational field with Yukawa fifth-force modification.

    Potential:
        Phi(r) = -(GM / r) * (1 + alpha * exp(-r / lambda))

    When alpha < 0, the Yukawa term acts repulsively ("anti-gravity" screening)
    at scales r <= lambda.
    """

    def __init__(self, GM: float = 1.0, alpha: float = -0.4, lambda_scale: float = 2.0):
        if lambda_scale <= 0.0:
            raise ValueError("lambda_scale must be strictly positive.")
        self.GM = float(GM)
        self.alpha = float(alpha)
        self.lambda_scale = float(lambda_scale)

    def potential(self, r_coords: np.ndarray) -> np.ndarray:
        """Compute scalar gravitational potential Phi(r) of shape (N, 1)."""
        r = np.maximum(np.linalg.norm(r_coords, axis=1, keepdims=True), 1e-6)
        exp_term = np.exp(-r / self.lambda_scale)
        return -(self.GM / r) * (1.0 + self.alpha * exp_term)

    def newtonian_potential(self, r_coords: np.ndarray) -> np.ndarray:
        """Compute baseline Newtonian potential -(GM / r) of shape (N, 1)."""
        r = np.maximum(np.linalg.norm(r_coords, axis=1, keepdims=True), 1e-6)
        return -(self.GM / r)

    def acceleration(self, r_coords: np.ndarray) -> np.ndarray:
        """Compute gravitational acceleration vector g = -grad(Phi) of shape (N, 3)."""
        r = np.maximum(np.linalg.norm(r_coords, axis=1, keepdims=True), 1e-6)
        exp_term = np.exp(-r / self.lambda_scale)
        dphi_dr = (self.GM / (r**2)) * (
            1.0 + self.alpha * (1.0 + r / self.lambda_scale) * exp_term
        )
        return -dphi_dr * (r_coords / r)

    def laplacian(self, r_coords: np.ndarray) -> np.ndarray:
        """Analytic exterior Laplacian nabla^2 Phi(r) for r > 0, shape (N, 1)."""
        r = np.maximum(np.linalg.norm(r_coords, axis=1, keepdims=True), 1e-6)
        phi_yukawa = -(self.alpha * self.GM / r) * np.exp(-r / self.lambda_scale)
        return phi_yukawa / (self.lambda_scale**2)

    def compute_field(self, r_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (Phi, g) at 3D coordinates r_coords of shape (N, 3)."""
        return self.potential(r_coords), self.acceleration(r_coords)

    def circular_velocity(self, radii: np.ndarray) -> np.ndarray:
        """Compute circular orbital speed v_c(r) = sqrt(max(r * |g_r|, 0))."""
        radii = np.asarray(radii, dtype=np.float64)
        coords = np.zeros((radii.size, 3), dtype=np.float64)
        coords[:, 0] = np.maximum(radii.ravel(), 1e-6)
        g = self.acceleration(coords)
        # Inward radial acceleration is -g_x for points along +x
        inward_accel = -g[:, 0]
        return np.sqrt(np.maximum(coords[:, 0] * inward_accel, 0.0)).reshape(radii.shape)


class ExponentialDiskYukawaField:
    """Thin exponential disk galaxy model with Yukawa-modified gravity.

    Surface mass density: Sigma(R) = Sigma_0 * exp(-R / R_d),
    total baryonic mass M_d = 2 * pi * Sigma_0 * R_d^2.

    The Newtonian circular velocity uses Freeman's (1970) exact Bessel solution,
    and the Yukawa modification uses the exact Hankel transform of the screened
    Green's function in the galactic midplane (z = 0).
    """

    def __init__(
        self,
        sigma0: float = 1.0,
        r_d: float = 1.5,
        G: float = 1.0,
        alpha: float = -0.4,
        lambda_scale: float = 4.0,
    ):
        if r_d <= 0.0 or lambda_scale <= 0.0:
            raise ValueError("r_d and lambda_scale must be strictly positive.")
        self.sigma0 = float(sigma0)
        self.r_d = float(r_d)
        self.G = float(G)
        self.alpha = float(alpha)
        self.lambda_scale = float(lambda_scale)

    @property
    def total_mass(self) -> float:
        return 2.0 * np.pi * self.sigma0 * (self.r_d**2)

    def newtonian_circular_velocity(self, radii: np.ndarray) -> np.ndarray:
        """Freeman (1970) analytical Newtonian circular velocity for an exponential disk."""
        radii = np.asarray(radii, dtype=np.float64)
        y = np.maximum(radii, 1e-8) / (2.0 * self.r_d)
        bessel = special.i0(y) * special.k0(y) - special.i1(y) * special.k1(y)
        v_sq = 4.0 * np.pi * self.G * self.sigma0 * self.r_d * (y**2) * bessel
        return np.sqrt(np.maximum(v_sq, 0.0))

    def circular_velocity_components(
        self, radii: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (v_c_total, v_c_newtonian) at midplane galactocentric radii."""
        radii_arr = np.asarray(radii, dtype=np.float64)
        v_newt = self.newtonian_circular_velocity(radii_arr)

        inv_lam2 = 1.0 / (self.lambda_scale**2)
        prefactor = 2.0 * np.pi * self.G * self.sigma0 * (self.r_d**2)

        def _yukawa_radial_accel(r_val: float) -> float:
            # Integral of k * J1(k * R) / (1 + (k * R_d)^2)^(3/2) * (k / sqrt(k^2 + lam^-2)) dk
            def integrand(k: float) -> float:
                k_rd2 = (k * self.r_d) ** 2
                denom = (1.0 + k_rd2) ** 1.5
                yukawa_kernel = k / np.sqrt(k * k + inv_lam2)
                return k * special.j1(k * r_val) * yukawa_kernel / denom

            k_max = max(300.0 / self.r_d, 300.0 / max(r_val, 1e-2))
            val, _ = integrate.quad(
                integrand,
                0.0,
                k_max,
                limit=500,
                epsabs=1e-8,
                epsrel=1e-6,
            )
            return prefactor * val

        flat_r = np.maximum(radii_arr.ravel(), 1e-6)
        inward_y = np.array([_yukawa_radial_accel(float(rv)) for rv in flat_r])
        v_sq_total = v_newt.ravel() ** 2 + self.alpha * flat_r * inward_y
        v_total = np.sqrt(np.maximum(v_sq_total, 0.0)).reshape(radii_arr.shape)
        return v_total, v_newt

    def circular_velocity(self, radii: np.ndarray) -> np.ndarray:
        """Compute total Yukawa-modified circular orbital velocity v_c(R)."""
        v_total, _ = self.circular_velocity_components(radii)
        return v_total
