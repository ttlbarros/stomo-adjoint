"""Adjoint gradient when the ray leaves the model box (e.g. passes z = 0).

Outside the box the ray tracer evaluates the velocity at the clamped point,
so the right-hand side no longer depends on the clamped coordinate. The
adjoint equations must then drop the d/dx (or d/dz) terms for that
coordinate. Without this, the gradient is wrong whenever the end of the ray
is outside the box and the misfit uses p_z (or a clamped coordinate).

The test traces one ray 15% longer than needed to reach the surface, uses
all five residual weights (x, z, px, pz, t), and compares the adjoint
gradient with central finite differences for x0, z0, theta0 and tf.
Usage: python test_outside_box.py      exit code 0 = PASS
"""
import sys
import numpy as np
import adjointlib as adj

dg = 0.2
xn = np.arange(0, 3.6 + 1e-9, dg); zn = np.arange(0, 1.8 + 1e-9, dg)
X, Z = np.meshgrid(xn, zn)
w = adj.coeffs_bsplines_2d(1.5 + Z + 0.3 * X + 0.4 * np.exp(-((X - 1.9) ** 2 + (Z - 1.1) ** 2) / 0.125))
dt = 1e-3
grid = (dt, dg, xn, zn)
m = np.array([1.6, 1.0, np.deg2rad(165), 0.0])
# time to reach z = 0, then go 15% further
r0, _ = adj.initial_state(m[0], m[1], m[2], w, dg)
t, rt, _ = adj.ray_tracer_rk2_t(dt, 1.5, r0, xn, zn, w, dg)
t_surf = t[np.argmax(rt[:, 1] < 0)]
m[3] = 1.15 * t_surf
d = np.array([1.3, 0.0, 0.15, -0.5, 0.9 * m[3]])
W = (1.0, 1.0, 10.0, 10.0, 1.0)
J, g, _ = adj.single_ray_gradient(m, d, w, grid, xn, zn, weights=W)[:3]
h = np.array([1e-5, 1e-5, 1e-5, 1e-5])
gfd = np.zeros(4)
for i in range(4):
    mp, mm = m.copy(), m.copy(); mp[i] += h[i]; mm[i] -= h[i]
    gfd[i] = (adj.single_ray_misfit(mp, d, w, grid, W) - adj.single_ray_misfit(mm, d, w, grid, W)) / (2 * h[i])
err = np.abs(g - gfd) / np.maximum(np.abs(gfd), 1e-8)
for name, a, b, e in zip(['x0', 'z0', 'theta0', 'tf'], g, gfd, err):
    print(f'{name:7s} adjoint {a: .6e}   FD {b: .6e}   rel. error {e:.2e}')
ok = err.max() < 1e-2
print('RESULT:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
