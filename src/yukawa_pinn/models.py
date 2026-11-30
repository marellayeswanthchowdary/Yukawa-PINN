"""Physics-Informed Neural Network architectures for Yukawa-modified gravity."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


class RepulsiveGravityPINN(nn.Module):
    """PINN for repulsive/Yukawa-modified gravitational potential and parameter discovery.

    Models the total gravitational potential via Newtonian + Yukawa decomposition:
        Phi_theta(r) = -(GM / ||r||) * (1 + alpha * u_theta(r))

    where:
    - alpha is a trainable coupling parameter (negative => repulsive screening force).
    - lambda_scale is either fixed or parameterized as exp(log_lambda) > 0 for
      simultaneous range discovery.
    - u_theta(r) is a neural network representing the dimensionless Yukawa mode,
      trained to satisfy the 3D screened Poisson / Helmholtz PDE:
          nabla^2 Phi_{Y,1} - (1 / lambda^2) * Phi_{Y,1} = 0,
      where Phi_{Y,1}(r) = -(GM / ||r||) * u_theta(r), with u_theta(0) = 1.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_hidden_layers: int = 3,
        activation: str = "tanh",
        GM: float = 1.0,
        lambda_scale: float = 2.0,
        initial_alpha_guess: float = 0.0,
        learn_alpha: bool = True,
        learn_lambda: bool = False,
    ):
        super().__init__()
        if lambda_scale <= 0.0:
            raise ValueError("lambda_scale must be strictly positive.")
        act_key = activation.lower()
        if act_key not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(_ACTIVATIONS)}.")

        self.GM = float(GM)
        self.learn_alpha = bool(learn_alpha)
        self.learn_lambda = bool(learn_lambda)

        alpha_tensor = torch.tensor([float(initial_alpha_guess)], dtype=torch.float32)
        if self.learn_alpha:
            self.alpha = nn.Parameter(alpha_tensor)
        else:
            self.register_buffer("alpha", alpha_tensor)

        log_lam_tensor = torch.tensor([math.log(float(lambda_scale))], dtype=torch.float32)
        if self.learn_lambda:
            self.log_lambda = nn.Parameter(log_lam_tensor)
        else:
            self.register_buffer("log_lambda", log_lam_tensor)

        # Input features: (x, y, z, r) so smooth MLPs can represent radial cusps cleanly
        act_cls = _ACTIVATIONS[act_key]
        layers: list[nn.Module] = [nn.Linear(4, hidden_dim), act_cls()]
        for _ in range(max(num_hidden_layers - 1, 0)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    @property
    def lambda_scale(self) -> torch.Tensor:
        """Strictly positive Yukawa screening length scale lambda."""
        return torch.exp(self.log_lambda)

    @staticmethod
    def _safe_radius(coords: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return torch.sqrt(torch.sum(coords * coords, dim=1, keepdim=True) + eps)

    def yukawa_envelope(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless Yukawa screening profile u_theta(r) with u_theta(0) = 1."""
        r = self._safe_radius(coords)
        features = torch.cat([coords, r], dim=1)
        origin = torch.zeros((1, 4), dtype=coords.dtype, device=coords.device)
        return 1.0 + self.net(features) - self.net(origin)

    def newtonian_potential(self, coords: torch.Tensor) -> torch.Tensor:
        """Baseline Newtonian potential Phi_Newt(r) = -GM / r."""
        r = self._safe_radius(coords, eps=1e-10)
        return -(self.GM / r)

    def unit_yukawa_potential(self, coords: torch.Tensor) -> torch.Tensor:
        """Unit-amplitude Yukawa potential Phi_{Y,1}(r) = -(GM / r) * u_theta(r)."""
        return self.newtonian_potential(coords) * self.yukawa_envelope(coords)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict total gravitational potential Phi_theta(r)."""
        phi_newt = self.newtonian_potential(coords)
        u_val = self.yukawa_envelope(coords)
        return phi_newt * (1.0 + self.alpha * u_val)
