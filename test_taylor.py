"""Quantitative verification of the single-ray adjoint-state gradient.

Unlike the visual tests (test_d*_rk2.py), this script

  1. uses a velocity model WITH CURVATURE (linear trend + Gaussian anomaly),
     so that the second-derivative terms v_xx, v_xz, v_zz of the adjoint
     equations (Eqs. 46-47) are actually exercised;
  2. checks every gradient component against central finite differences
     and reports relative errors;
  3. performs a Taylor test along a random direction in the FULL parameter
     space (x0, z0, theta0, tf and all B-spline coefficients):
         r1(h) = |J(m + h dm) - J(m)|                 -> O(h)
         r2(h) = |J(m + h dm) - J(m) - h g.dm|        -> O(h^2)
  4. (optional) studies the consistency error between the continuous adjoint
     and the RK2-discretised misfit as dt decreases (expected ~O(dt^2)).

Usage:
    python test_taylor.py            # runs checks, saves taylor_test.png
    python test_taylor.py --show     # also opens the figure
    python test_taylor.py --dt-study # adds the dt convergence study
    python test_taylor.py --pz       # includes the p_z residual (C4 = 1)

Exit code is 0 if all checks pass, 1 otherwise.
"""
import sys
import numpy as np
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adjointlib as adj

# ---------------------------------------------------------------------------
# Velocity model with curvature
# ---------------------------------------------------------------------------
dg_over = 10 / 1000
xover = np.arange(0, 3600 / 1000 + dg_over, dg_over)
zover = np.arange(0, 1800 / 1000 + dg_over, dg_over)
X, Z = np.meshgrid(xover, zover)
v_fine = 1.5 + Z + 0.3 * X + 0.4 * np.exp(-((X - 1.9) ** 2 + (Z - 1.1) ** 2) / (2 * 0.25 ** 2))

factor = 10
v = v_fine[::factor, ::factor]
x = xover[::factor]
z = zover[::factor]
dg = factor * dg_over
coeffs_true = adj.coeffs_bsplines_2d(v)

dt = 1e-3
xLim, zLim = [x[0], x[-1]], [z[0], z[-1]]
grid = (dt, dg, xLim, zLim)

# Weights C1..C5. p_z is not observed in stereotomography -> C4 = 0 by default.
C = np.array([1.0, 1.0, 1.0, 1.0 if '--pz' in sys.argv else 0.0, 1.0])

# ---------------------------------------------------------------------------
# Synthetic "observed" data from the true model
# (theta0 is measured from +z, z pointing down: 140 deg -> up-going ray)
# ---------------------------------------------------------------------------
m_true = np.array([1.5, 1.5, np.deg2rad(140.0), 0.25])
r0, _ = adj.initial_state(*m_true[:3], coeffs_true, dg)
_, rt_true, _ = adj.ray_tracer_rk2_t(dt, m_true[3], r0, xLim, zLim, coeffs_true, dg)
d_obs = np.r_[rt_true[-1], m_true[3]]

# ---------------------------------------------------------------------------
# Current model: perturbed ray parameters and a smooth velocity perturbation
# ---------------------------------------------------------------------------
m_cur = np.array([1.6, 1.55, np.deg2rad(150.0), 0.28])
Xc, Zc = np.meshgrid(x, z)
coeffs_cur = coeffs_true + 0.15 * np.exp(-((Xc - 1.6) ** 2 + (Zc - 1.2) ** 2) / (2 * 0.3 ** 2))


def misfit(m, c, grid_=grid):
    return adj.single_ray_misfit(m, d_obs, c, grid_, C)


def gradient(m, c, grid_=grid):
    return adj.single_ray_gradient(m, d_obs, c, grid_, x, z, C)


J0, g_ray, g_w = gradient(m_cur, coeffs_cur)
print(f"J(m) = {J0:.6e}")
ok = True

# ---------------------------------------------------------------------------
# 1) Component-wise check against central finite differences
# ---------------------------------------------------------------------------
print("\n1) Adjoint vs central finite differences")
print(f"{'parameter':>16s}{'adjoint':>15s}{'central FD':>15s}{'rel. error':>12s}")
names = ['x0', 'z0', 'theta0', 'tf']
h_ray = [1e-5, 1e-5, 1e-5, 1e-5]
rel_errs = []
for i in range(4):
    e = np.zeros(4); e[i] = h_ray[i]
    fd = (misfit(m_cur + e, coeffs_cur) - misfit(m_cur - e, coeffs_cur)) / (2 * h_ray[i])
    err = abs(g_ray[i] - fd) / max(abs(fd), 1e-14)
    rel_errs.append(err)
    print(f"{names[i]:>16s}{g_ray[i]:15.6e}{fd:15.6e}{err:12.2e}")

idx = np.dstack(np.unravel_index(np.argsort(-np.abs(g_w), axis=None), g_w.shape))[0][:6]
for (l, k) in idx:
    hw = 1e-5
    cp, cm = coeffs_cur.copy(), coeffs_cur.copy()
    cp[l, k] += hw; cm[l, k] -= hw
    fd = (misfit(m_cur, cp) - misfit(m_cur, cm)) / (2 * hw)
    err = abs(g_w[l, k] - fd) / max(abs(fd), 1e-14)
    rel_errs.append(err)
    print(f"{f'w[{l},{k}]':>16s}{g_w[l, k]:15.6e}{fd:15.6e}{err:12.2e}")

tol_fd = 1e-2
print(f"max relative error = {max(rel_errs):.2e}  (tolerance {tol_fd:.0e})")
ok &= max(rel_errs) < tol_fd

# ---------------------------------------------------------------------------
# 2) Taylor test along a random direction in the full parameter space
# ---------------------------------------------------------------------------
print("\n2) Taylor test (random direction, all parameters)")
rng = np.random.default_rng(42)
dm_ray = rng.standard_normal(4) * np.array([0.05, 0.05, 0.05, 0.01])   # km, km, rad, s
dm_w = rng.standard_normal(coeffs_cur.shape) * 0.05                       # km/s
gdm = g_ray @ dm_ray + np.sum(g_w * dm_w)

hs = 0.5 ** np.arange(0, 8)
r1, r2 = [], []
for h in hs:
    Jh = misfit(m_cur + h * dm_ray, coeffs_cur + h * dm_w)
    r1.append(abs(Jh - J0))
    r2.append(abs(Jh - J0 - h * gdm))
r1, r2 = np.array(r1), np.array(r2)
print(f"{'h':>10s}{'r1 = |dJ|':>14s}{'r2 = |dJ - h g.dm|':>20s}{'r2 ratio':>10s}")
for i, h in enumerate(hs):
    ratio = r2[i - 1] / r2[i] if i > 0 else np.nan
    print(f"{h:10.4f}{r1[i]:14.4e}{r2[i]:20.4e}{ratio:10.2f}")
slope2 = np.polyfit(np.log(hs[2:]), np.log(r2[2:]), 1)[0]
slope1 = np.polyfit(np.log(hs[2:]), np.log(r1[2:]), 1)[0]
print(f"observed order: r1 ~ h^{slope1:.2f}, r2 ~ h^{slope2:.2f}  (expected 1 and 2)")
ok &= slope2 > 1.8

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(hs, r1, 'o-', label=r'$|J(m+h\,\delta m)-J(m)|$')
ax[0].loglog(hs, r2, 's-', label=r'$|J(m+h\,\delta m)-J(m)-h\,\nabla J\cdot\delta m|$')
ax[0].loglog(hs, r1[0] * hs, 'k--', lw=1, label=r'$O(h)$')
ax[0].loglog(hs, r2[0] * hs ** 2, 'k:', lw=1, label=r'$O(h^2)$')
ax[0].set_xlabel('h'); ax[0].set_ylabel('remainder'); ax[0].legend(fontsize=8)
ax[0].set_title('Taylor test (all parameters)')
im = ax[1].imshow(v_fine, extent=[xover[0], xover[-1], zover[-1], zover[0]], cmap='viridis')
r0c, _ = adj.initial_state(*m_cur[:3], coeffs_cur, dg)
_, rt_cur, _ = adj.ray_tracer_rk2_t(dt, m_cur[3], r0c, xLim, zLim, coeffs_cur, dg)
ax[1].plot(rt_true[:, 0], rt_true[:, 1], 'k', lw=2, label='true ray (data)')
ax[1].plot(rt_cur[:, 0], rt_cur[:, 1], 'r', lw=2, label='current ray')
ax[1].set_xlabel('x (km)'); ax[1].set_ylabel('z (km)'); ax[1].legend(fontsize=8)
ax[1].set_title('True velocity model (km/s)')
plt.colorbar(im, ax=ax[1], shrink=0.8)
plt.tight_layout()
plt.savefig('taylor_test.png', dpi=150)
print("figure saved to taylor_test.png")

# ---------------------------------------------------------------------------
# 3) Optional: continuous-adjoint vs discrete-misfit consistency in dt
# ---------------------------------------------------------------------------
if '--dt-study' in sys.argv:
    print("\n3) Consistency error vs dt (adjoint gradient vs FD of the RK2 misfit)")
    (l, k) = idx[0]
    prev = None
    for dti in [4e-3, 2e-3, 1e-3, 5e-4]:
        gi = (dti, dg, xLim, zLim)
        _, gr, gw = gradient(m_cur, coeffs_cur, gi)
        errs = []
        for i in range(4):
            e = np.zeros(4); e[i] = 1e-5
            fd = (misfit(m_cur + e, coeffs_cur, gi) - misfit(m_cur - e, coeffs_cur, gi)) / 2e-5
            errs.append(abs(gr[i] - fd))
        cp, cm = coeffs_cur.copy(), coeffs_cur.copy(); cp[l, k] += 1e-5; cm[l, k] -= 1e-5
        fd = (misfit(m_cur, cp, gi) - misfit(m_cur, cm, gi)) / 2e-5
        errs.append(abs(gw[l, k] - fd))
        e_max = max(errs)
        rate = f"{np.log2(prev / e_max):.2f}" if prev else "  - "
        print(f"dt = {dti:.1e}   max abs error = {e_max:.3e}   observed order = {rate}")
        prev = e_max

print("\nRESULT:", "PASS" if ok else "FAIL")
if '--show' in sys.argv:
    plt.show()
sys.exit(0 if ok else 1)
