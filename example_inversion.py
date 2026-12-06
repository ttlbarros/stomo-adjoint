"""Synthetic two-ray stereotomographic inversion with the adjoint-state gradient.

* True model: vertical gradient + lateral gradient + Gaussian low-velocity...
  (see V_TRUE below), B-spline coefficients every 200 m.
* Data: N events (scatterer + source and receiver rays reaching z = 0),
  with picking noise on slopes and traveltimes.
* Initial model: 1D vertical gradient; initial ray parameters obtained by
  shooting rays downwards from the picked positions with the picked slopes.
* Optimisation: L-BFGS-B (scipy) on scaled variables, Laplacian
  regularisation of the velocity coefficients.

Usage:
    python example_inversion.py            # runs and saves inversion_result.png
    python example_inversion.py --quick    # fewer events/iterations (smoke test)
"""
import sys
import time
import numpy as np
from scipy.optimize import minimize
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adjointlib as adj
import stereotomo as st

QUICK = '--quick' in sys.argv


def _arg(name, default):
    for a in sys.argv:
        if a.startswith(f'--{name}='):
            return type(default)(a.split('=', 1)[1])
    return default


LAM = _arg('lam', 300.0)
MAXITER = _arg('maxiter', 40 if QUICK else 200)
OUT = _arg('out', 'inversion_result')

import synthetic_problem as sp

xover, zover = sp.xover, sp.zover
X, Z = np.meshgrid(xover, zover)
V_TRUE = sp.V_TRUE
P = sp.build(quick=QUICK)
setup, D, EV, D_obs, EV0 = P['setup'], P['D'], P['EV'], P['D_obs'], P['EV0']
w_true, w_init, C, n = P['w_true'], P['w_init'], P['C'], P['n']
sig_p, sig_t = P['sig_p'], P['sig_t']
lam = LAM
m0 = st.pack(EV0, w_init)
m_true = st.pack(EV, w_true)

# variable scaling for the optimiser
scale = P['scale']
history = []


def fun(u):
    m = m0 + u * scale
    J, g = st.total_gradient(m, D_obs, setup, C, lam)
    history.append(J)
    return J, g * scale


print(f"{n} events, {m0.size} unknowns ({6 * n} ray parameters + {w_init.size} velocity coefficients)")
t0 = time.time()
J_init, _ = fun(np.zeros_like(m0))
print(f"initial misfit J = {J_init:.4e}   (one gradient: {time.time() - t0:.2f} s)")

t0 = time.time()
res = minimize(fun, np.zeros_like(m0), jac=True, method='L-BFGS-B',
               options={'maxiter': MAXITER, 'maxcor': 20, 'ftol': 1e-12, 'gtol': 1e-8})
elapsed = time.time() - t0
m_fin = m0 + res.x * scale
print(f"L-BFGS-B: {res.nit} iterations, {res.nfev} evaluations, {elapsed:.0f} s, message: {res.message}")

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
EVf, w_fin = st.unpack(m_fin, n, setup.shape)


def residuals(ev_all, w):
    R = []
    for i in range(n):
        x0, z0, ths, thr, ts, tr = ev_all[i]
        out = []
        for th, tt, k in [(ths, ts, 0), (thr, tr, 3)]:
            r0, _ = adj.initial_state(x0, z0, th, w, setup.dg)
            _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tt, r0, setup.xLim, setup.zLim, w, setup.dg)
            out.append(rt[-1, :3] - D_obs[i, k:k + 3])
        R.append(np.r_[out[0], out[1], ts + tr - D_obs[i, 6]])
    return np.array(R)


def rms_res(R):
    pos = 1e3 * np.sqrt(np.mean(R[:, [0, 1, 3, 4]] ** 2))       # m
    slo = np.sqrt(np.mean(R[:, [2, 5]] ** 2))                    # s/km
    tim = 1e3 * np.sqrt(np.mean(R[:, 6] ** 2))                   # ms
    return pos, slo, tim


R0, Rf = residuals(EV0, w_init), residuals(EVf, w_fin)
v_true_f = V_TRUE(X, Z)


def vfield(w):
    cm = adj.mirrorW2d(w)
    out = np.zeros((len(zover[::5]), len(xover[::5])))
    for a, zz in enumerate(zover[::5]):
        for b, xx in enumerate(xover[::5]):
            out[a, b] = adj.defvel(cm, xx, zz, setup.dg)[0]
    return out


Vt, V0, Vf = vfield(w_true), vfield(w_init), vfield(w_fin)
# illuminated region: within 150 m of any ray of the true model
mask = np.zeros_like(Vt, bool)
xg, zg = np.meshgrid(xover[::5], zover[::5])
rays_true, rays_fin, rays_ini = [], [], []
for EVx, w, store in [(EV, w_true, rays_true), (EVf, w_fin, rays_fin), (EV0, w_init, rays_ini)]:
    for i in range(n):
        for th, tt in [(EVx[i, 2], EVx[i, 4]), (EVx[i, 3], EVx[i, 5])]:
            r0, _ = adj.initial_state(EVx[i, 0], EVx[i, 1], th, w, setup.dg)
            _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tt, r0, setup.xLim, setup.zLim, w, setup.dg)
            store.append(rt[:, :2])
for rr in rays_true:
    for (xx, zz) in rr[::5]:
        mask |= (xg - xx) ** 2 + (zg - zz) ** 2 < 0.15 ** 2
err0 = np.sqrt(np.mean((V0 - Vt)[mask] ** 2))
errf = np.sqrt(np.mean((Vf - Vt)[mask] ** 2))
loc0 = 1e3 * np.mean(np.hypot(EV0[:, 0] - EV[:, 0], EV0[:, 1] - EV[:, 1]))
locf = 1e3 * np.mean(np.hypot(EVf[:, 0] - EV[:, 0], EVf[:, 1] - EV[:, 1]))

print("\n                         initial      final")
p0, s0, t0_ = rms_res(R0); pf, sf, tf_ = rms_res(Rf)
print(f"RMS position residual   {p0:9.2f}  {pf:9.2f}   m")
print(f"RMS slope residual      {s0:9.4f}  {sf:9.4f}   s/km   (noise {sig_p})")
print(f"RMS traveltime residual {t0_:9.2f}  {tf_:9.2f}   ms     (noise {1e3 * sig_t:.1f})")
print(f"RMS velocity error*     {1e3 * err0:9.1f}  {1e3 * errf:9.1f}   m/s   (*illuminated region)")
print(f"mean scatterer error    {loc0:9.1f}  {locf:9.1f}   m")
print(f"misfit J                {history[0]:9.3e}  {res.fun:9.3e}")

np.savez(OUT + '.npz', D=D, D_obs=D_obs, EV=EV, EV0=EV0, EVf=EVf, w_true=w_true,
         w_init=w_init, w_fin=w_fin, history=np.array(history), lam=lam, C=C)

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
ext = [xover[0], xover[-1], zover[-1], zover[0]]
vmin, vmax = Vt.min(), Vt.max()
fig, axs = plt.subplots(2, 3, figsize=(16, 7.4))
for ax, V, title, rays, E in [(axs[0, 0], Vt, '(a) True model, rays and scatterers', rays_true, EV),
                              (axs[0, 1], V0, '(b) Initial model', rays_ini, EV0),
                              (axs[0, 2], Vf, '(c) Inverted model', rays_fin, EVf)]:
    im = ax.imshow(V, extent=ext, vmin=vmin, vmax=vmax, cmap='viridis', aspect='auto')
    for rr in rays:
        ax.plot(rr[:, 0], rr[:, 1], 'w', lw=0.4, alpha=0.5)
    ax.plot(E[:, 0], E[:, 1], 'r.', ms=4)
    ax.contour(xover[::5], zover[::5], mask.astype(float), levels=[0.5], colors='k',
               linewidths=0.6, linestyles='--')
    ax.set_title(title, fontsize=10); ax.set_xlabel('x (km)'); ax.set_ylabel('z (km)')
    ax.set_ylim(1.8, 0)
    plt.colorbar(im, ax=ax, label='km/s')
emax = 1e3 * np.max(np.abs(V0 - Vt)[mask])
for ax, E, title in [(axs[1, 0], V0 - Vt, f'(d) Initial error (RMS {1e3 * err0:.0f} m/s)'),
                     (axs[1, 1], Vf - Vt, f'(e) Final error (RMS {1e3 * errf:.0f} m/s)')]:
    Em = np.where(mask, 1e3 * E, np.nan)
    im = ax.imshow(Em, extent=ext, vmin=-emax, vmax=emax, cmap='RdBu_r', aspect='auto')
    ax.set_title(title, fontsize=10); ax.set_xlabel('x (km)'); ax.set_ylabel('z (km)')
    ax.set_ylim(1.8, 0)
    plt.colorbar(im, ax=ax, label='m/s')
ax = axs[1, 2]
hist = np.array(history)
ax.semilogy(hist / hist[0], 'k-')
ax.set_xlabel('function evaluation'); ax.set_ylabel(r'$S/S_0$')
ax.set_title(f'(f) Convergence (L-BFGS-B, {res.nit} iterations)', fontsize=10)
ax.grid(True, which='both', alpha=0.3)
ib = int(np.argmin(np.abs(xover[::5] - 1.8)))
ins = ax.inset_axes([0.55, 0.42, 0.42, 0.53])
zz = zover[::5]
ins.plot(Vt[:, ib], zz, 'k', label='true'); ins.plot(V0[:, ib], zz, 'b--', label='initial')
ins.plot(Vf[:, ib], zz, 'r', label='inverted')
ins.set_ylim(1.6, 0); ins.set_xlabel('v (km/s) at x = 1.8 km', fontsize=7)
ins.set_ylabel('z (km)', fontsize=7); ins.tick_params(labelsize=7); ins.legend(fontsize=6)
plt.tight_layout()
plt.savefig(OUT + '.png', dpi=150)
print(f"figure saved to {OUT}.png")
if '--show' in sys.argv:
    plt.show()
