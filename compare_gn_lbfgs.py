"""Gauss-Newton (sparse Fréchet matrix + LSQR) vs L-BFGS (adjoint-state gradient).

Same synthetic problem as example_inversion.py (52 events, 502 unknowns,
Laplacian regularisation). For each method we record, after every misfit
evaluation, the objective S, the wall-clock time and the number of ray
integrations (one forward ray = 1; one backward adjoint integration = 1).

Cost units per evaluation (N events, 2N rays):
  misfit only           : 2N forward
  adjoint gradient      : 2N forward + 2N backward
  Fréchet matrix (rows) : 2N forward + 6N backward  (x, z, px residual per ray)

Also reported: consistency G^T r = adjoint gradient, memory of G vs L-BFGS,
and the cost of one gradient / one Jacobian for several N and coefficient
spacings.

Usage: python compare_gn_lbfgs.py [--quick]
"""
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize
import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adjointlib as adj
import stereotomo as st
import synthetic_problem as sp

QUICK = '--quick' in sys.argv
LAM = 300.0
P = sp.build(quick=QUICK)
setup, D, C, n, scale = P['setup'], P['D_obs'], P['C'], P['n'], P['scale']
shape = setup.shape
nev = st.NPAR * n
m0 = st.pack(P['EV0'], P['w_init'])
Dop = st.laplacian_operator(shape)
sl = np.sqrt(LAM)


class Log:
    def __init__(self):
        self.t0 = time.time(); self.S = []; self.t = []; self.cost = []; self.c = 0

    def add(self, S, cost):
        self.c += cost
        self.S.append(S); self.t.append(time.time() - self.t0); self.cost.append(self.c)


def objective(m):
    r = st.residual_vector(m, D, setup, C)
    w = m[nev:]
    rw = sl * (Dop @ w)
    return 0.5 * (r @ r + rw @ rw)


# ---------------------------------------------------------------------------
# 0) consistency of the Fréchet matrix with the adjoint gradient
# ---------------------------------------------------------------------------
t = time.time(); J, g = st.total_gradient(m0, D, setup, C, LAM); t_grad = time.time() - t
t = time.time(); r, G = st.sparse_jacobian(m0, D, setup, C); t_jac = time.time() - t
gG = G.T @ r
gG[nev:] += LAM * (Dop.T @ (Dop @ m0[nev:]))
print(f"{n} events, {m0.size} unknowns; G: {G.shape[0]} x {G.shape[1]}, nnz = {G.nnz} "
      f"({100 * G.nnz / np.prod(G.shape):.1f}% dense)")
print(f"consistency  max|G^T r - g_adjoint| / max|g| = {np.max(np.abs(gG - g)) / np.max(np.abs(g)):.1e}")
print(f"one adjoint gradient: {t_grad:.2f} s ; one Fréchet matrix: {t_jac:.2f} s "
      f"(ratio {t_jac / t_grad:.2f}; ray-integration ratio {8 / 4:.1f})")

# ---------------------------------------------------------------------------
# 1) Gauss-Newton with LSQR and backtracking line search
# ---------------------------------------------------------------------------
Sw = sparse.diags(scale)
Dfull = sparse.hstack([sparse.csr_matrix((Dop.shape[0], nev)), Dop]).tocsr()
logGN = Log()
m = m0.copy()
S_cur = objective(m); logGN.add(S_cur, 2 * n)
lsqr_its = []
for it in range(8 if QUICK else 20):
    r, G = st.sparse_jacobian(m, D, setup, C)
    logGN.c += 8 * n
    A = sparse.vstack([G @ Sw, sl * (Dfull @ Sw)]).tocsr()
    b = -np.concatenate([r, sl * (Dfull @ m)])
    sol = lsqr(A, b, atol=1e-10, btol=1e-10, iter_lim=2000)
    du, lsqr_its = sol[0], lsqr_its + [sol[2]]
    alpha, accepted = 1.0, False
    for _ in range(8):
        m_try = m + alpha * du * scale
        S_try = objective(m_try)
        logGN.add(S_try, 2 * n)
        if S_try < S_cur:
            accepted = True
            break
        alpha *= 0.5
    if not accepted:
        print("GN: line search failed, stopping"); break
    rel = (S_cur - S_try) / S_cur
    m, S_cur = m_try, S_try
    print(f"GN it {it + 1:2d}: S = {S_cur:.4e}  step = {alpha:.3f}  LSQR its = {sol[2]:4d}  "
          f"t = {logGN.t[-1]:6.1f} s")
    if rel < 1e-5:
        break
m_GN = m

# ---------------------------------------------------------------------------
# 2) L-BFGS-B with the adjoint-state gradient
# ---------------------------------------------------------------------------
logLB = Log()


def fun(u):
    mm = m0 + u * scale
    Jv, gv = st.total_gradient(mm, D, setup, C, LAM)
    logLB.add(Jv, 4 * n)
    return Jv, gv * scale


res = minimize(fun, np.zeros_like(m0), jac=True, method='L-BFGS-B',
               options={'maxiter': 40 if QUICK else 200, 'maxcor': 20, 'ftol': 1e-12, 'gtol': 1e-8})
m_LB = m0 + res.x * scale
print(f"L-BFGS-B: {res.nit} iterations, {res.nfev} evaluations, S = {res.fun:.4e}, t = {logLB.t[-1]:.1f} s")


# ---------------------------------------------------------------------------
# 3) model quality
# ---------------------------------------------------------------------------
def vfield(w):
    cm = adj.mirrorW2d(w)
    xs, zs = sp.xover[::5], sp.zover[::5]
    return np.array([[adj.defvel(cm, xx, zz, setup.dg)[0] for xx in xs] for zz in zs])


xg, zg = np.meshgrid(sp.xover[::5], sp.zover[::5])
mask = np.zeros_like(xg, bool)
EV = P['EV']
for i in range(n):
    for th, tt in [(EV[i, 2], EV[i, 4]), (EV[i, 3], EV[i, 5])]:
        r0, _ = adj.initial_state(EV[i, 0], EV[i, 1], th, P['w_true'], setup.dg)
        _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tt, r0, setup.xLim, setup.zLim, P['w_true'], setup.dg)
        for (xx, zz) in rt[::5, :2]:
            mask |= (xg - xx) ** 2 + (zg - zz) ** 2 < 0.15 ** 2
Vt = vfield(P['w_true'])


def quality(mm):
    ev, w = st.unpack(mm, n, shape)
    verr = 1e3 * np.sqrt(np.mean((vfield(w) - Vt)[mask] ** 2))
    loc = 1e3 * np.mean(np.hypot(ev[:, 0] - EV[:, 0], ev[:, 1] - EV[:, 1]))
    return verr, loc


def time_to(log, frac):
    S = np.array(log.S); target = log.S[0] - frac * (log.S[0] - min(log.S))
    k = int(np.argmax(S <= target))
    return log.t[k], log.cost[k]


q0, qG, qL = quality(m0), quality(m_GN), quality(m_LB)
print("\n                        initial   Gauss-Newton   L-BFGS")
print(f"final objective S       {logGN.S[0]:9.3e}   {logGN.S[-1]:9.3e}   {logLB.S[-1]:9.3e}")
print(f"velocity error (m/s)    {q0[0]:9.1f}   {qG[0]:9.1f}   {qL[0]:9.1f}")
print(f"scatterer error (m)     {q0[1]:9.1f}   {qG[1]:9.1f}   {qL[1]:9.1f}")
for frac in [0.99, 0.999]:
    tg, cg = time_to(logGN, frac); tl, cl = time_to(logLB, frac)
    print(f"to {100 * frac:.1f}% of the decrease: GN {tg:6.1f} s / {cg:6d} rays   "
          f"L-BFGS {tl:6.1f} s / {cl:6d} rays")
print(f"total: GN {logGN.t[-1]:.1f} s / {logGN.cost[-1]} rays ({len(lsqr_its)} iterations, "
      f"mean LSQR its {np.mean(lsqr_its):.0f});  L-BFGS {logLB.t[-1]:.1f} s / {logLB.cost[-1]} rays")

# memory
memG = (G.data.nbytes + G.indices.nbytes + G.indptr.nbytes) / 1024
memL = 2 * 20 * m0.size * 8 / 1024
print(f"memory: Fréchet matrix {memG:.0f} kB (nnz {G.nnz}); L-BFGS history (m = 20) {memL:.0f} kB")

# ---------------------------------------------------------------------------
# 4) cost of one gradient / one Jacobian vs N and coefficient spacing
# ---------------------------------------------------------------------------
print("\nCost per evaluation at the initial model")
print(f"{'spacing':>8s}{'N':>5s}{'M':>6s}{'gradient (s)':>14s}{'Jacobian (s)':>14s}{'nnz(G)':>9s}{'dense %':>9s}")
rows_scal = []
for factor in ([20] if QUICK else [20, 10]):
    PP = sp.build(quick=QUICK, factor=factor)
    for frac in ([1.0] if QUICK else [0.25, 0.5, 1.0]):
        k = max(2, int(round(frac * PP['n'])))
        idx = np.linspace(0, PP['n'] - 1, k).astype(int)
        Q = sp.subset(PP, idx)
        mq = st.pack(Q['EV0'], Q['w_init'])
        t = time.time(); st.total_gradient(mq, Q['D_obs'], Q['setup'], Q['C'], LAM); tg = time.time() - t
        t = time.time(); _, Gq = st.sparse_jacobian(mq, Q['D_obs'], Q['setup'], Q['C']); tj = time.time() - t
        dens = 100 * Gq.nnz / np.prod(Gq.shape)
        rows_scal.append((factor * 10, k, Q['w_init'].size, tg, tj, Gq.nnz, dens))
        print(f"{factor * 10:6d} m{k:5d}{Q['w_init'].size:6d}{tg:14.2f}{tj:14.2f}{Gq.nnz:9d}{dens:9.1f}")

np.savez('compare_gn_lbfgs.npz', gn_S=logGN.S, gn_t=logGN.t, gn_c=logGN.cost, lb_S=logLB.S,
         lb_t=logLB.t, lb_c=logLB.cost, scaling=np.array(rows_scal))

# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
S0 = logGN.S[0]
for log, lab, st_ in [(logGN, 'Gauss-Newton (Fréchet + LSQR)', 'o-'), (logLB, 'L-BFGS (adjoint gradient)', '-')]:
    ax[0].semilogy(log.t, np.array(log.S) / S0, st_, ms=3, label=lab)
    ax[1].semilogy(log.cost, np.array(log.S) / S0, st_, ms=3, label=lab)
ax[0].set_xlabel('wall-clock time (s)'); ax[1].set_xlabel('ray integrations (forward + backward)')
for a in ax:
    a.set_ylabel(r'$S/S_0$'); a.grid(True, which='both', alpha=0.3); a.legend(fontsize=8)
ax[0].set_title('(a) Objective vs time'); ax[1].set_title('(b) Objective vs number of ray integrations')
plt.tight_layout()
plt.savefig('compare_gn_lbfgs.png', dpi=150)
print("figure saved to compare_gn_lbfgs.png")
