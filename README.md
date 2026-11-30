# Yukawa-PINN: Physics-Informed Neural Network for Repulsive / Yukawa-Modified Gravity

A PyTorch Physics-Informed Neural Network (PINN) project for modeling **Yukawa-modified gravitational potentials**, solving the **exterior 3D screened Poisson / Helmholtz PDE**, and performing **inverse parameter discovery** of repulsive ("anti-gravity" fifth-force) coupling strength $\alpha$ and screening length scale $\lambda$ from noisy acceleration observations and galaxy rotation curves.

---

## Mathematical Formulation

### 1. Potential & Acceleration Field

The modified gravitational potential around a central mass $M$ is:

$$\Phi(r) = -\frac{GM}{r}\left(1 + \alpha e^{-r/\lambda}\right), \quad r = \|\mathbf{r}\|$$

* $\alpha = 0$: pure Newtonian gravity.
* $\alpha < 0$: repulsive fifth-force screening that weakens inward attraction at scales $r \lesssim \lambda$.

The acceleration vector field $\mathbf{g}(\mathbf{r}) = -\nabla \Phi(\mathbf{r})$ is:

$$\mathbf{g}(\mathbf{r}) = -\frac{GM}{r^2}\left[1 + \alpha\left(1 + \frac{r}{\lambda}\right)e^{-r/\lambda}\right]\hat{\mathbf{r}}$$

### 2. Physics-Informed Architecture & Helmholtz PDE

The model `RepulsiveGravityPINN` decomposes the potential into the Newtonian baseline and a learned dimensionless Yukawa screening envelope $u_\theta(\mathbf{r})$ with exact origin normalization $u_\theta(\mathbf{0}) = 1$:

$$\Phi_\theta(\mathbf{r}) = -\frac{GM}{r}\left(1 + \alpha \, u_\theta(\mathbf{r})\right), \qquad \Phi_{Y,1}(\mathbf{r}) = -\frac{GM}{r} u_\theta(\mathbf{r})$$

No exponential $e^{-r/\lambda}$ is hardcoded in the network. Instead, $u_\theta(\mathbf{r})$ discovers the exponential screening profile directly by minimizing:

1. **Observational Acceleration Loss ($\mathcal{L}_{\text{data}}$):**
   $$\mathcal{L}_{\text{data}} = \frac{1}{N}\sum_{i=1}^N \left\|-\nabla \Phi_\theta(\mathbf{r}_i) - \mathbf{g}_i\right\|^2$$
2. **Exterior Yukawa-Helmholtz PDE Residual ($\mathcal{L}_{\text{PDE}}$):**
   $$\nabla^2 \Phi_{Y,1}(\mathbf{r}) - \frac{1}{\lambda^2}\Phi_{Y,1}(\mathbf{r}) = 0$$
3. **Outer Sommerfeld / Robin Decay Condition ($\mathcal{L}_{\text{bc,outer}}$):**
   $$\hat{\mathbf{r}} \cdot \nabla u_\theta(\mathbf{r}) + \frac{1}{\lambda} u_\theta(\mathbf{r}) = 0 \quad \text{on } r = r_{\text{outer}}$$

### 3. Practical Extensions Included

* **Simultaneous $(\alpha, \lambda)$ Inversion:** Parameterizes $\lambda = \exp(\text{log\_lambda}) > 0$ so both interaction strength $\alpha$ and screening range $\lambda$ are jointly recovered from trajectory accelerations.
* **Exponential Disk Galaxy Rotation Curves (`GalaxyDiskYukawaPINN`):** Solves the 3D axisymmetric screened Poisson PDE $\nabla^2 \Phi_{Y,1} - \lambda^{-2}\Phi_{Y,1} = 0$ above a thin Freeman exponential disk $\Sigma(R) = \Sigma_0 e^{-R/R_d}$ with the exact Gauss surface-density Neumann jump condition $\partial_z \Phi_{Y,1}(R, 0^+) = 2\pi G \Sigma(R)$, fitting Doppler circular velocities $v_c(R)$.

---

## Project Structure

```text
gravitational ml model/
├── pyproject.toml
├── requirements.txt
├── README.md
├── configs/
│   ├── point_mass_alpha.yaml       # Fixed lambda=2.0, discover alpha=-0.4
│   ├── joint_alpha_lambda.yaml     # Simultaneous (alpha, lambda) inversion
│   └── galaxy_rotation.yaml        # Exponential disk galaxy rotation curve fit
├── src/yukawa_pinn/
│   ├── config.py                   # Experiment dataclasses & YAML loader
│   ├── physics.py                  # YukawaField & ExponentialDiskYukawaField ground truth
│   ├── operators.py                # Autograd gradient, acceleration, divergence, Laplacian
│   ├── models.py                   # RepulsiveGravityPINN
│   ├── losses.py                   # Composite PINN losses
│   ├── trainer.py                  # Training, evaluation, and diagnostics
│   ├── galaxy.py                   # Axisymmetric disk galaxy PINN & trainer
│   ├── visualization.py            # Convergence, radial profile, and rotation-curve plots
│   └── cli.py                      # CLI entrypoint (`yukawa-pinn`)
├── scripts/
│   └── run_all_experiments.py      # Runs all 3 experiments & saves outputs/
└── tests/
    ├── test_physics.py             # Analytical vs finite-difference verification
    ├── test_operators.py           # Autograd calculus tests
    └── test_training.py            # End-to-end inversion tests
```

---

## Quickstart

### Install Dependencies (or run directly with `PYTHONPATH=src`)

```powershell
pip install -e .
```

### Run Individual Experiments

```powershell
# 1. Discover repulsive alpha (point-mass Yukawa field)
python -m yukawa_pinn.cli --config configs/point_mass_alpha.yaml

# 2. Jointly discover (alpha, lambda)
python -m yukawa_pinn.cli --config configs/joint_alpha_lambda.yaml

# 3. Fit exponential disk galaxy rotation curve
python -m yukawa_pinn.cli --config configs/galaxy_rotation.yaml
```

### Run All Experiments & Generate Plots

```powershell
python scripts/run_all_experiments.py
```

Artifacts (convergence plots, radial profile comparisons, rotation curve plots, `metrics.json`, and `model_weights.pt`) are written under `outputs/`.

### Run Unit & Integration Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Verified Experimental Results

| Experiment | True $\alpha$ | Estimated $\alpha$ ($\text{Rel Err}$) | True $\lambda$ | Estimated $\lambda$ ($\text{Rel Err}$) | Field / Curve Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `point_mass_alpha` | `-0.4000` | `-0.3993` (`0.18%`) | `2.0000` (fixed) | `2.0000` (`0.00%`) | $\Phi$ Rel $L_2$: `1.45e-3`, $\mathbf{g}$ Rel $L_2$: `3.35e-3` |
| `joint_alpha_lambda` | `-0.4000` | `-0.3987` (`0.32%`) | `2.0000` (init `1.20`) | `2.0098` (`0.49%`) | $\Phi$ Rel $L_2$: `1.12e-3`, $\mathbf{g}$ Rel $L_2$: `2.69e-3` |
| `galaxy_rotation` | `-0.3500` | `-0.3442` (`1.65%`) | `4.0000` (fixed) | `4.0000` (`0.00%`) | $v_c(R)$ RMSE: `4.19e-3` |

