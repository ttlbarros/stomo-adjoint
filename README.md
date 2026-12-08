# stomo-adjoint

[![DOI](https://zenodo.org/badge/github/801599573.svg)](https://doi.org/10.5281/zenodo.24902731)

**Adjoint-state gradient for 2D ray-based stereotomography — explicit implementation, verification tests and inversion examples.**

This repository contains Python code that computes the gradient of the stereotomographic misfit function with the adjoint-state method, with respect to **all** model parameters:

- the scatterer position $\mathbf{x}_0 = (x_0, z_0)$, shared by the source and receiver rays;
- the take-off angles $\theta_0^{\mathrm{s}}$ and $\theta_0^{\mathrm{r}}$;
- the one-way traveltimes $t_{\mathrm{s}}$ and $t_{\mathrm{r}}$;
- the cubic B-spline coefficients $w_{kl}$ of the velocity model.

Every expression is implemented explicitly and verified numerically (Taylor tests, finite differences and continuous vs. discrete adjoint).

---

## Contents

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [Repository structure](#repository-structure)
4. [Verification tests](#verification-tests)
5. [Inversion example](#inversion-example)
6. [Reproducing the figures](#reproducing-the-figures)
7. [Using the library](#using-the-library)
8. [Conventions](#conventions)
9. [Citation](#citation)
10. [License](#license)

---

## Installation

The code is pure Python and requires Python 3.8 or later.

```bash
git clone https://github.com/ttlbarros/stomo-adjoint.git
cd stomo-adjoint
pip install -r requirements.txt     # numpy, matplotlib, scipy
```

SciPy is needed only for the inversion scripts (`example_inversion.py`, `compare_gn_lbfgs.py`).

## Quick start

Run the main verification tests (each takes a few seconds and exits with code 0 on success):

```bash
python test_taylor.py       # single ray, model with curvature
python test_two_rays.py     # two rays per event, N events, with regularisation
python test_boundary_coeffs.py  # every velocity coefficient, including the boundary ones
python test_outside_box.py      # ray that ends above the surface, with a p_z residual
```

Run a short synthetic inversion:

```bash
python example_inversion.py --quick
```

All scripts save their figures as PNG files. Add `--show` to open them interactively.

## Repository structure

| File | Description |
|---|---|
| `adjointlib.py` | Core library: cubic B-spline velocity model and derivatives, RK2 ray tracing, backward adjoint integration, gradient with respect to the B-spline coefficients, single-ray misfit and gradient, Fréchet rows of the end-point residuals. |
| `stereotomo.py` | Two-ray stereotomography for $N$ events: misfit, adjoint-state gradient (with summation at the shared scatterer), Laplacian regularisation, sparse sensitivity matrix, synthetic data generation and initialisation of the ray parameters. |
| `synthetic_problem.py` | Synthetic problem (models, events, picking noise, initial model) shared by the inversion scripts. |
| `test_taylor.py` | Quantitative verification of the single-ray gradient in a model with curvature. |
| `test_two_rays.py` | Quantitative verification of the two-ray, $N$-event gradient. |
| `test_boundary_coeffs.py` | Finite-difference check of the gradient with respect to every velocity coefficient, including those at the grid boundary (mirrored ghost nodes). |
| `test_outside_box.py` | Finite-difference check of the single-ray gradient when the ray leaves the model box (ends above the surface) and the misfit includes $p_z$. |
| `test_dx0_rk2.py`, `test_dz0_rk2.py`, `test_dtheta0_rk2.py`, `test_dtf_rk2.py`, `test_dwkl_rk2.py` | Visual one-parameter tests (misfit curve vs. first-order prediction) for $x_0$, $z_0$, $\theta_0$, $t_{\mathrm{f}}$ and $w_{kl}$. |
| `make_figures_visual.py` | Multi-panel figures of the visual tests (visual tests). |
| `example_inversion.py` | Synthetic two-ray stereotomographic inversion with L-BFGS-B. |
| `compare_gn_lbfgs.py` | Supplementary example: Gauss–Newton with the sensitivity matrix vs. L-BFGS with the adjoint gradient. |

## Verification tests

### `test_taylor.py` — single ray

Uses a velocity model with a linear trend and a Gaussian anomaly, so that the second-derivative terms of the adjoint equations are non-zero. The script

1. compares every gradient component ($x_0$, $z_0$, $\theta_0$, $t_{\mathrm{f}}$ and the largest $w_{kl}$) with central finite differences;
2. performs a Taylor test along a random direction in the full parameter space: $r_2(h) = |J(\mathbf{m}+h\,\delta\mathbf{m}) - J(\mathbf{m}) - h\,\nabla J\cdot\delta\mathbf{m}|$ must decrease as $O(h^2)$;
3. optionally (`--dt-study`) shows that the difference between the continuous adjoint and the RK2-discretised misfit decreases as about $O(\Delta t^2)$.

Expected output (Δt = 1 ms): relative errors between 1e-7 and 2e-4, and $r_2 \propto h^{1.99}$.

```bash
python test_taylor.py               # saves taylor_test.png
python test_taylor.py --dt-study
python test_taylor.py --pz          # also includes a p_z residual (C4 = 1)
```

### `test_two_rays.py` — two rays, N events

Three events, each with a source ray and a receiver ray starting at a common scatterer and reaching the surface, with Laplacian regularisation (721 unknowns). The script checks the gradient against finite differences and runs a Taylor test in the full parameter space. It also shows that the derivative with respect to the shared scatterer position must be the **sum** of the contributions of both rays: using only one branch gives errors of up to 60%.

```bash
python test_two_rays.py             # saves taylor_two_rays.png
```

### `test_boundary_coeffs.py` — all velocity coefficients

The velocity is evaluated with mirrored B-spline coefficients: the ghost nodes outside the grid repeat the second and second-to-last rows and columns, so the derivative with respect to those coefficients has two contributions. Since every ray ends at the surface, the first rows are always involved. This script checks the gradient with respect to every non-negligible coefficient against finite differences (about 1 min).

```bash
python test_boundary_coeffs.py
```

### Visual tests

The scripts `test_d*_rk2.py` plot the misfit along a single-parameter perturbation together with its first-order prediction. They detect sign errors and gross mistakes, but they are qualitative; use the two tests above for quantitative verification. `make_figures_visual.py` produces the same information as two multi-panel figures.

## Inversion example

`example_inversion.py` inverts synthetic data generated in a model with a lateral gradient and a Gaussian anomaly (52 events, 502 unknowns), starting from a 1D vertical-gradient model. The ray parameters are initialised by shooting rays downwards from the picked positions with the picked slopes. The objective is minimised with L-BFGS-B on scaled variables, with Laplacian regularisation of the velocity coefficients.

```bash
python example_inversion.py --quick        # smoke test (~15 s)
python example_inversion.py                # full example (~4 min), saves inversion_result.png
python example_inversion.py --lam=50       # regularisation weight (default 300)
python example_inversion.py --maxiter=100  # number of L-BFGS-B iterations (default 200)
```

With the default settings, position residuals decrease from 51 m to 1.4 m, slope and traveltime residuals reach the noise level, and the RMS velocity error in the illuminated region decreases from 175 to 66 m/s.

## Reproducing the figures

| Result | Script |
|---|---|
| Visual tests | `python make_figures_visual.py` |
| Single-ray verification (Taylor test, time-step study) | `python test_taylor.py --dt-study` |
| Two-ray verification | `python test_two_rays.py` |
| Synthetic inversion | `python example_inversion.py` |

All scripts are pure Python and run on a single CPU core.

## Using the library

Single ray: misfit and gradient with respect to $(x_0, z_0, \theta_0, t_{\mathrm{f}})$ and all B-spline coefficients.

```python
import numpy as np
import adjointlib as adj

# B-spline coefficients from velocity samples on a regular grid (spacing dg, in km)
dg = 0.1
x = np.arange(0, 3.6 + 1e-9, dg)
z = np.arange(0, 1.8 + 1e-9, dg)
X, Z = np.meshgrid(x, z)
coeffs = adj.coeffs_bsplines_2d(1.5 + Z + 0.3 * X)

dt = 1e-3
grid = (dt, dg, [x[0], x[-1]], [z[0], z[-1]])

m = (1.6, 1.55, np.deg2rad(150.0), 0.28)      # x0, z0, theta0, tf
d = (2.0, 0.8, 0.25, 0.0, 0.25)               # x*, z*, px*, pz*, tf*
C = (1.0, 1.0, 1.0, 0.0, 1.0)                 # weights C1..C5 (C4 = 0: no p_z residual)

J, g_ray, g_w = adj.single_ray_gradient(m, d, coeffs, grid, x, z, C)
# g_ray = dJ/d(x0, z0, theta0, tf);  g_w = dJ/dw, same shape as coeffs
```

Two rays, $N$ events, with regularisation:

```python
import stereotomo as st

setup = st.Setup(dt=1e-3, dg=dg, x_nodes=x, z_nodes=z)
# events: array (N, 6) with (x0, z0, theta_s, theta_r, t_s, t_r)
# D:      array (N, 7) with (x_s*, z_s*, px_s*, x_r*, z_r*, px_r*, t_sr*)
m = st.pack(events, coeffs)
J, grad = st.total_gradient(m, D, setup, C, lam=300.0)
ev_grad, w_grad = st.unpack(grad, len(D), setup.shape)
```

`st.make_event_data` generates synthetic events by tracing a ray pair from a scatterer to the surface, and `st.initial_event_params` initialises the ray parameters of an event in a given velocity model.

## Conventions

- Units: km, s, km/s and s/km.
- $z$ points downward. The take-off angle $\theta_0$ is measured from the $+z$ axis, with $\mathbf{p}(0) = (\sin\theta_0, \cos\theta_0)/v(\mathbf{x}_0)$, so $\theta_0 > 90^\circ$ corresponds to an up-going ray. The visual test scripts define `theta0 = pi*(180 - angle)/180`; for example, `angle = 40` gives $\theta_0 = 140^\circ$.
- The rays follow the reduced kinematic system $\mathrm{d}\mathbf{x}/\mathrm{d}t = v^2\mathbf{p}$, $\mathrm{d}\mathbf{p}/\mathrm{d}t = -\nabla v/v$, integrated with the RK2 (midpoint) scheme with a fixed time step plus a shorter final step.
- B-spline coefficients are stored as arrays of shape $(N_z, N_x)$. Index $[l, k]$ is the node at $(x_k, z_l)$.
- In stereotomography, only the horizontal slowness is picked, so $C_4 = 0$ (no $p_z$ residual).
- The gradient with respect to $w_{kl}$ includes the term $I_0 = A\,B_k(x_0)B_l(z_0)/v_0^2$, which arises because the initial slowness depends on $v(\mathbf{x}_0)$.

## Citation

If you use this code, please cite the archived software:

```bibtex
@software{barros_stomo_adjoint,
  author    = {Barros, Tiago},
  title     = {stomo-adjoint: adjoint-state gradient for ray-based stereotomography},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24902731},
  url       = {https://doi.org/10.5281/zenodo.24902731}
}
```

## License

Copyright (c) 2026 ttlbarros.

This software is distributed under the MIT License. See [LICENSE](./LICENSE) for details.

**Contact:** Tiago Barros — tbarros@dca.ufrn.br — Department of Computer Engineering and Automation (DCA), UFRN. ORCID: [0000-0001-9665-2238](https://orcid.org/0000-0001-9665-2238)
