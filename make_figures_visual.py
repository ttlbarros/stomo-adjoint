"""Multi-panel figures of the visual (one-parameter) gradient tests (Section 9.1).

Replaces the ten individual figures produced by test_d*_rk2.py with two
figures computed from the same configuration:

  fig_visual_rays.png   : velocity model, reference ray (data) and the fan of
                          rays obtained by perturbing each parameter
  fig_visual_curves.png : misfit J_n along each perturbation (rows: x0, z0,
                          theta0, tf, w_kl; columns: J_1..J_5) and the
                          first-order prediction J_n(m) + G dm

Configuration (as in the manuscript): linear velocity v = 1.5 + z + 0.3x,
B-spline coefficients every 200 m; observed data from the ray
(1.5 km, 1.5 km, 140 deg, 0.2 s); current model (1.6 km, 1.6 km, 160 deg,
0.3 s) with w_kl + 0.1 km/s at (l, k) = (7, 8).
"""
import sys
import numpy as np
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adjointlib as adj

dg_over = 0.01
xover = np.arange(0, 3.6 + dg_over, dg_over)
zover = np.arange(0, 1.8 + dg_over, dg_over)
X, Z = np.meshgrid(xover, zover)
v_fine = 1.5 + Z + 0.3 * X
f = 20
x, z = xover[::f], zover[::f]
dg = f * dg_over
coeffs_true = adj.coeffs_bsplines_2d(v_fine[::f, ::f])
dt = 1e-3
grid = (dt, dg, [x[0], x[-1]], [z[0], z[-1]])

# observed data
m_ref = np.array([1.5, 1.5, np.deg2rad(140.0), 0.2])
r0, _ = adj.initial_state(*m_ref[:3], coeffs_true, dg)
_, rt_ref, _ = adj.ray_tracer_rk2_t(dt, m_ref[3], r0, grid[2], grid[3], coeffs_true, dg)
d = np.r_[rt_ref[-1], m_ref[3]]

# current model
m_cur = np.array([1.6, 1.6, np.deg2rad(160.0), 0.3])
ll, kk = 7, 8
c_cur = coeffs_true.copy()
c_cur[ll, kk] += 0.1

params = [('x0', r'$\delta x_0$ (km)', np.linspace(-0.4, 0.4, 21)),
          ('z0', r'$\delta z_0$ (km)', np.linspace(-0.2, 0.2, 21)),
          ('theta0', r'$\delta\theta_0$ (rad)', np.linspace(-0.5, 0.5, 21)),
          ('tf', r'$\delta t_{\mathrm{f}}$ (s)', np.linspace(-0.2, 0.2, 21)),
          ('w', r'$\delta w_{kl}$ (km/s)', np.linspace(-3, 3, 21))]
Jnames = [r'$J_1$ ($x$)', r'$J_2$ ($z$)', r'$J_3$ ($p_x$)', r'$J_4$ ($p_z$)', r'$J_5$ ($t_{\mathrm{f}}$)']


def perturbed(pi, delta):
    m, c = m_cur.copy(), c_cur
    if pi < 4:
        m[pi] += delta
    else:
        c = c_cur.copy(); c[ll, kk] += delta
    return m, c


# gradients of each J_n (one adjoint solve per J_n gives all components)
G = np.zeros((5, 5))           # G[n, param]
J0 = np.zeros(5)
for n_ in range(5):
    W = np.zeros(5); W[n_] = 1.0
    J0[n_], g_ray, g_w = adj.single_ray_gradient(m_cur, d, c_cur, grid, x, z, W)
    G[n_, :4] = g_ray
    G[n_, 4] = g_w[ll, kk]

# curves and ray fans
curves = np.zeros((5, 5, 21))
fans = []
for pi, (_, _, deltas) in enumerate(params):
    fan = []
    for j, dl in enumerate(deltas):
        m, c = perturbed(pi, dl)
        r0, _ = adj.initial_state(*m[:3], c, dg)
        _, rt, _ = adj.ray_tracer_rk2_t(dt, m[3], r0, grid[2], grid[3], c, dg)
        fan.append(rt[:, :2])
        res = np.r_[rt[-1] - d[:4], m[3] - d[4]]
        curves[:, pi, j] = 0.5 * res ** 2
    fans.append(fan)

# ---------------- figure 1: ray fans ----------------
titles = ['(a) $x_0$', '(b) $z_0$', r'(c) $\theta_0$', r'(d) $t_{\mathrm{f}}$', '(e) $w_{kl}$']
fig, axs = plt.subplots(2, 3, figsize=(14, 6.4))
axs = axs.ravel()
for pi in range(5):
    ax = axs[pi]
    im = ax.imshow(v_fine, extent=[xover[0], xover[-1], zover[-1], zover[0]], cmap='viridis',
                   aspect='auto', vmin=1.5, vmax=v_fine.max())
    for rr in fans[pi]:
        ax.plot(rr[:, 0], rr[:, 1], 'r', lw=0.7, alpha=0.8)
    mid = fans[pi][10]
    ax.plot(mid[:, 0], mid[:, 1], color='orange', lw=2)
    ax.plot(rt_ref[:, 0], rt_ref[:, 1], 'k', lw=2)
    if pi == 4:
        ax.plot(x[kk], z[ll], 'ws', ms=7, mec='k')
    ax.set_xlim(0.6, 3.0); ax.set_ylim(1.8, 0.2)
    ax.set_title(titles[pi], fontsize=10); ax.set_xlabel('x (km)'); ax.set_ylabel('z (km)')
ax = axs[5]
ax.axis('off')
ax.plot([], [], 'k', lw=2, label='reference ray (observed data)')
ax.plot([], [], color='orange', lw=2, label='current model')
ax.plot([], [], 'r', lw=0.7, label='perturbed current model')
ax.plot([], [], 'ws', mec='k', label='perturbed coefficient $w_{kl}$')
ax.legend(loc='center', fontsize=10, frameon=False)
fig.colorbar(im, ax=axs[5], fraction=0.08, location='left', label='v (km/s)')
plt.tight_layout()
plt.savefig('fig_visual_rays.png', dpi=150)

# ---------------- figure 2: misfit curves ----------------
fig, axs = plt.subplots(5, 5, figsize=(15, 13))
for pi, (name, xlabel, deltas) in enumerate(params):
    for n_ in range(5):
        ax = axs[pi, n_]
        ax.plot(deltas, curves[n_, pi], 'C0', lw=2)
        ax.plot(deltas, J0[n_] + G[n_, pi] * deltas, 'r', lw=1.5)
        ax.plot([0], [J0[n_]], 'ko', ms=3)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3))
        ax.yaxis.get_offset_text().set_fontsize(7)
        if pi == 0:
            ax.set_title(Jnames[n_], fontsize=11)
        if pi == 4 or True:
            ax.set_xlabel(xlabel, fontsize=8)
        if n_ == 0:
            ax.set_ylabel('misfit', fontsize=8)
axs[0, 0].plot([], [], 'C0', lw=2, label=r'$J_n(\mathbf{m}+\delta m\,\mathbf{e}_i)$')
axs[0, 0].plot([], [], 'r', lw=1.5, label=r'$J_n(\mathbf{m})+G\,\delta m$')
axs[0, 0].legend(fontsize=7, loc='upper center')
plt.tight_layout()
plt.savefig('fig_visual_curves.png', dpi=130)
print("saved fig_visual_rays.png and fig_visual_curves.png")
print("gradient matrix G[n, param] (rows J1..J5; cols x0, z0, theta0, tf, w_kl):")
print(np.array2string(G, precision=4))
if '--show' in sys.argv:
    plt.show()
