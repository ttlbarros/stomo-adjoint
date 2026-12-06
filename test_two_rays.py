"""Verification of the two-ray / N-event stereotomographic gradient (Sections 7-8).

Velocity model with curvature (as in test_taylor.py). Three events, each with
a source ray and a receiver ray starting at a shared scatterer x0 and
reaching the surface z = 0. The script

  1. compares every gradient component of one event (x0, z0, theta_s,
     theta_r, t_s, t_r) and the largest velocity components with central
     finite differences of the full N-event misfit;
  2. shows the error obtained if the derivative w.r.t. the shared origin is
     taken from one branch only (instead of the sum of both branches);
  3. runs a Taylor test along a random direction in the full parameter space
     (6N ray parameters + all B-spline coefficients), including the
     Laplacian regularisation term.

Usage:  python test_two_rays.py [--show]      exit code 0 = PASS
"""
import sys
import numpy as np
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adjointlib as adj
import stereotomo as st

# ---------------- velocity model with curvature ----------------
dg_over = 0.01
xover = np.arange(0, 3.6 + dg_over, dg_over)
zover = np.arange(0, 1.8 + dg_over, dg_over)
X, Z = np.meshgrid(xover, zover)
v_fine = 1.5 + Z + 0.3 * X + 0.4 * np.exp(-((X - 1.9) ** 2 + (Z - 1.1) ** 2) / (2 * 0.25 ** 2))
f = 10
setup = st.Setup(dt=1e-3, dg=f * dg_over, x_nodes=xover[::f], z_nodes=zover[::f])
coeffs_true = adj.coeffs_bsplines_2d(v_fine[::f, ::f])

# weights: sigma_x = sigma_z = 10 m, sigma_p = 0.01 s/km, sigma_t = 4 ms
C = np.array([1 / 0.01 ** 2, 1 / 0.01 ** 2, 1 / 0.01 ** 2, 0.0, 1 / 0.004 ** 2])

# ---------------- synthetic events (true model) ----------------
true_events = [(1.4, 1.2, np.deg2rad(160), np.deg2rad(200)),
               (2.0, 1.0, np.deg2rad(150), np.deg2rad(195)),
               (2.4, 1.3, np.deg2rad(170), np.deg2rad(215))]
D, EV = [], []
for (x0, z0, ths, thr) in true_events:
    d, ev = st.make_event_data(x0, z0, ths, thr, coeffs_true, setup)
    D.append(d); EV.append(ev)
D, EV = np.array(D), np.array(EV)
n = len(D)

# ---------------- current model ----------------
rng = np.random.default_rng(7)
ev_cur = EV + rng.standard_normal(EV.shape) * np.array([0.03, 0.03, 0.03, 0.03, 0.01, 0.01])
Xc, Zc = np.meshgrid(setup.xi, setup.zj)
w_cur = coeffs_true - 0.15 * np.exp(-((Xc - 1.9) ** 2 + (Zc - 1.1) ** 2) / (2 * 0.3 ** 2))
m = st.pack(ev_cur, w_cur)
lam = 50.0
w_ref = coeffs_true * 0  # penalise roughness of w itself

J0, g = st.total_gradient(m, D, setup, C, lam, w_ref)
print(f"N = {n} events, {m.size} parameters, J(m) = {J0:.6e}")
ok = True


def Jm(mm):
    return st.total_misfit(mm, D, setup, C, lam, w_ref)


# ---------------- 1) component-wise check ----------------
print("\n1) Adjoint vs central finite differences (event 0 and largest w components)")
print(f"{'parameter':>14s}{'adjoint':>15s}{'central FD':>15s}{'rel. error':>12s}")
names = ['x0', 'z0', 'theta_s', 'theta_r', 't_s', 't_r']
errs = []
checks = [(i, names[i]) for i in range(6)]
gw = g[st.NPAR * n:]
top = np.argsort(-np.abs(gw))[:4]
checks += [(st.NPAR * n + j, f"w[{j // setup.shape[1]},{j % setup.shape[1]}]") for j in top]
for idx, name in checks:
    h = 1e-6
    e = np.zeros_like(m); e[idx] = h
    fd = (Jm(m + e) - Jm(m - e)) / (2 * h)
    err = abs(g[idx] - fd) / max(abs(fd), 1e-14)
    errs.append(err)
    print(f"{name:>14s}{g[idx]:15.6e}{fd:15.6e}{err:12.2e}")
print(f"max relative error = {max(errs):.2e}")
ok &= max(errs) < 1e-2

# ---------------- 2) shared origin: sum vs single branch ----------------
_, g_branch = st.total_gradient(m, D, setup, C, lam, w_ref, sum_origin=False)
print("\n2) Shared scatterer position: sum of both branches vs source branch only")
for k, name in enumerate(['x0', 'z0']):
    h = 1e-6
    e = np.zeros_like(m); e[k] = h
    fd = (Jm(m + e) - Jm(m - e)) / (2 * h)
    print(f"{name:>4s}: FD = {fd: .6e} | sum: rel.err = {abs(g[k] - fd) / abs(fd):.1e}"
          f" | source branch only: rel.err = {abs(g_branch[k] - fd) / abs(fd):.1e}")

# ---------------- 3) Taylor test ----------------
print("\n3) Taylor test (random direction, all parameters, with regularisation)")
scale = np.concatenate([np.tile([0.02, 0.02, 0.02, 0.02, 0.005, 0.005], n),
                        np.full(w_cur.size, 0.02)])
dm = rng.standard_normal(m.size) * scale
gdm = g @ dm
hs = 0.5 ** np.arange(0, 8)
r1, r2 = [], []
for h in hs:
    Jh = Jm(m + h * dm)
    r1.append(abs(Jh - J0)); r2.append(abs(Jh - J0 - h * gdm))
r1, r2 = np.array(r1), np.array(r2)
print(f"{'h':>10s}{'r1':>14s}{'r2':>14s}{'r2 ratio':>10s}")
for i, h in enumerate(hs):
    ratio = r2[i - 1] / r2[i] if i else np.nan
    print(f"{h:10.4f}{r1[i]:14.4e}{r2[i]:14.4e}{ratio:10.2f}")
s1 = np.polyfit(np.log(hs[2:]), np.log(r1[2:]), 1)[0]
s2 = np.polyfit(np.log(hs[2:]), np.log(r2[2:]), 1)[0]
print(f"observed order: r1 ~ h^{s1:.2f}, r2 ~ h^{s2:.2f}")
ok &= s2 > 1.8

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(hs, r1, 'o-', label=r'$|J(m+h\,\delta m)-J(m)|$')
ax[0].loglog(hs, r2, 's-', label=r'$|J(m+h\,\delta m)-J(m)-h\,\nabla J\cdot\delta m|$')
ax[0].loglog(hs, r1[0] * hs, 'k--', lw=1, label=r'$O(h)$')
ax[0].loglog(hs, r2[0] * hs ** 2, 'k:', lw=1, label=r'$O(h^2)$')
ax[0].set_xlabel('h'); ax[0].set_ylabel('remainder'); ax[0].legend(fontsize=8)
ax[0].set_title(f'Taylor test, {n} events (two rays each)')
im = ax[1].imshow(v_fine, extent=[xover[0], xover[-1], zover[-1], zover[0]], cmap='viridis')
for i in range(n):
    for (th, tt, col) in [(EV[i, 2], EV[i, 4], 'k'), (EV[i, 3], EV[i, 5], 'k'),
                          (ev_cur[i, 2], ev_cur[i, 4], 'r'), (ev_cur[i, 3], ev_cur[i, 5], 'r')]:
        evx = EV[i] if col == 'k' else ev_cur[i]
        wv = coeffs_true if col == 'k' else w_cur
        r0, _ = adj.initial_state(evx[0], evx[1], th, wv, setup.dg)
        _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tt, r0, setup.xLim, setup.zLim, wv, setup.dg)
        ax[1].plot(rt[:, 0], rt[:, 1], col, lw=1.5)
ax[1].plot([], [], 'k', label='true rays (data)'); ax[1].plot([], [], 'r', label='current rays')
ax[1].set_xlabel('x (km)'); ax[1].set_ylabel('z (km)'); ax[1].legend(fontsize=8, loc='lower left')
ax[1].set_ylim(1.8, 0)
plt.colorbar(im, ax=ax[1], shrink=0.8, label='km/s')
plt.tight_layout()
plt.savefig('taylor_two_rays.png', dpi=150)
print("figure saved to taylor_two_rays.png")

print("\nRESULT:", "PASS" if ok else "FAIL")
if '--show' in sys.argv:
    plt.show()
sys.exit(0 if ok else 1)
