"""Gradient with respect to ALL B-spline coefficients, including the boundary ones.

The velocity is evaluated with mirrored coefficients (adjointlib.mirrorW2d):
the ghost nodes outside the grid repeat the coefficients of the second and
second-to-last rows and columns. The derivative with respect to those
coefficients therefore has two contributions (direct node + ghost node).
Rays in stereotomography end at the surface z = 0, so the coefficients of
the first rows are always involved.

This script compares the adjoint gradient of the two-ray, three-event problem
of test_two_rays.py with central finite differences for every coefficient
whose gradient is not negligible, for the L2 misfit and for the correntropy
misfit (mode='residual'), and reports the worst error (relative to the
largest velocity-gradient component) separately
for boundary (first/last two rows or columns) and interior coefficients.

Usage:  python test_boundary_coeffs.py        exit code 0 = PASS
"""
import sys
import numpy as np
import adjointlib as adj
import stereotomo as st
import correntropy as cr

dg_over = 0.01
xover = np.arange(0, 3.6 + dg_over, dg_over)
zover = np.arange(0, 1.8 + dg_over, dg_over)
X, Z = np.meshgrid(xover, zover)
v_fine = 1.5 + Z + 0.3 * X + 0.4 * np.exp(-((X - 1.9) ** 2 + (Z - 1.1) ** 2) / (2 * 0.25 ** 2))
f = 10
setup = st.Setup(dt=1e-3, dg=f * dg_over, x_nodes=xover[::f], z_nodes=zover[::f])
coeffs_true = adj.coeffs_bsplines_2d(v_fine[::f, ::f])
C = np.array([1 / 0.01 ** 2, 1 / 0.01 ** 2, 1 / 0.01 ** 2, 0.0, 1 / 0.004 ** 2])
true_events = [(1.4, 1.2, np.deg2rad(160), np.deg2rad(200)),
               (2.0, 1.0, np.deg2rad(150), np.deg2rad(195)),
               (0.5, 0.6, np.deg2rad(150), np.deg2rad(215))]   # rays close to the left edge
D, EV = [], []
for (x0, z0, ths, thr) in true_events:
    d, ev = st.make_event_data(x0, z0, ths, thr, coeffs_true, setup)
    D.append(d); EV.append(ev)
D, EV = np.array(D), np.array(EV)
n = len(D)
rng = np.random.default_rng(3)
ev_cur = EV + rng.standard_normal(EV.shape) * np.array([0.003, 0.003, 0.003, 0.003, 0.001, 0.001])
Xc, Zc = np.meshgrid(setup.xi, setup.zj)
w_cur = coeffs_true - 0.03 * np.exp(-((Xc - 1.9) ** 2 + (Zc - 1.1) ** 2) / (2 * 0.3 ** 2))
m = st.pack(ev_cur, w_cur)
Nz, Nx = setup.shape
boundary = np.zeros(setup.shape, bool)
boundary[:2, :] = boundary[-2:, :] = boundary[:, :2] = boundary[:, -2:] = True

ok = True
for label, J_fun, G_fun in [
        ('L2', lambda mm: st.total_misfit(mm, D, setup, C),
         lambda mm: st.total_gradient(mm, D, setup, C)),
        ('correntropy s=2', lambda mm: cr.total_misfit(mm, D, setup, C, 2.0, 'residual'),
         lambda mm: cr.total_gradient(mm, D, setup, C, 2.0, 'residual'))]:
    _, g = G_fun(m)
    gw = g[st.NPAR * n:].reshape(setup.shape)
    gmax = np.max(np.abs(gw))
    thr = 1e-3 * gmax
    err = np.zeros(setup.shape)
    for l in range(Nz):
        for k in range(Nx):
            if abs(gw[l, k]) < thr:
                continue
            j = st.NPAR * n + l * Nx + k
            h = 1e-6
            e = np.zeros_like(m); e[j] = h
            fd = (J_fun(m + e) - J_fun(m - e)) / (2 * h)
            err[l, k] = abs(gw[l, k] - fd) / gmax
    eb, ei = err[boundary].max(), err[~boundary].max()
    nb, ni = np.sum((np.abs(gw) >= thr) & boundary), np.sum((np.abs(gw) >= thr) & ~boundary)
    print(f"{label:>16s}: boundary coefficients ({nb:3d}) max error = {eb:.1e} | "
          f"interior ({ni:3d}) max error = {ei:.1e}   (relative to max|dJ/dw|)")
    ok &= max(eb, ei) < 1e-3   # interior error is O(dt) discretisation (halves with dt)
print("\nRESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
