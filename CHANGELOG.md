# Changelog

## Unreleased

### Added
- `stereotomo.py`: two-ray stereotomography for N events (misfit and adjoint-state gradient with summation at the shared scatterer, Laplacian regularisation, sparse sensitivity matrix, synthetic data and initialisation helpers).
- `test_taylor.py`: quantitative verification of the single-ray gradient in a velocity model with curvature (finite differences, Taylor test, time-step study).
- `test_two_rays.py`: quantitative verification of the two-ray, N-event gradient.
- `example_inversion.py` and `synthetic_problem.py`: synthetic inversion with L-BFGS-B.
- `compare_gn_lbfgs.py`: supplementary comparison of Gauss–Newton and L-BFGS.
- `make_figures_visual.py`: multi-panel figures of the visual tests.
- `adjointlib`: `time_grid`, `initial_state`, `single_ray_misfit`, `single_ray_gradient`, `single_ray_residual_jacobian`, `trapezoid_weights`.
- `requirements.txt`, `CHANGELOG.md`.

### Fixed
- Gradient with respect to the B-spline coefficients at the grid boundary (first/last two rows and columns): `mirrorW2d` repeats them in ghost nodes outside the grid, and their contribution was missing from `derivative_bsplines_coeffs` (integrals and I0 term). Rays end at the surface, so the first rows were always affected. Interior coefficients, and the results of the inversion example, are unchanged. New test: `test_boundary_coeffs.py`.
- `derivative_bsplines_coeffs` now adds the initial-condition term I0 to the gradient with respect to the B-spline coefficients (it was computed but not used). `test_dwkl_rk2.py` recomputes v0 for each perturbed coefficient; with v0 fixed, the test verified a different problem and hid the missing term.
- Time integration uses a fixed step plus a shorter final step. Previously the step was `tmax/ceil(tmax/dt)`, which changed with the traveltime and made the discrete misfit non-smooth.
- `adjoint_state_solver_rk2_t` returns the velocity at the back-propagated x(0) (it returned the value at the last RK2 midpoint).
- Raw strings in plot labels (SyntaxWarning).

### Changed
- Trapezoidal quadrature on the actual time nodes for the B-spline integrals (was a rectangle sum including both end points); vectorised evaluation.
- `defvel` uses closed-form B-spline weights: about 18 times faster, identical results (the original is kept as `defvel_reference`).
- README rewritten.
