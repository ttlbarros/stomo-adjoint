"""Two-ray stereotomography: misfit and adjoint-state gradient for N events.

Model vector (Eq. 68 of the manuscript)
    m = [ (x0, z0, theta_s, theta_r, t_s, t_r)_i  for i = 0..N-1 ,  w.ravel() ]
Data for event i
    d_i = (x_s*, z_s*, px_s*, x_r*, z_r*, px_r*, t_sr*)

Misfit (Eqs. 57 and 69)
    J = sum_i [ J_s,i + J_r,i + C5/2 (t_s + t_r - t_sr*)^2 ]  +  lambda_r * r(w)
with J_s,i, J_r,i the single-ray misfits of each branch without p_z and
traveltime terms (C4 = 0, Eq. 58).

Gradient (Eqs. 61-67)
    * shared origin:  dJ/dx0 = (dJ_s/dx0) + (dJ_r/dx0), same for z0
    * take-off angles: each branch only
    * traveltimes: branch term + C5 (t_s + t_r - t_sr*)
    * velocity coefficients: sum over all 2N rays (each with its own I0 term)
"""
import numpy as np
import adjointlib as adj

NPAR = 6   # parameters per event


class Setup:
    """Discretisation shared by all rays."""

    def __init__(self, dt, dg, x_nodes, z_nodes):
        self.dt = dt
        self.dg = dg
        self.xi = np.asarray(x_nodes)
        self.zj = np.asarray(z_nodes)
        self.xLim = [self.xi[0], self.xi[-1]]
        self.zLim = [self.zj[0], self.zj[-1]]

    @property
    def grid(self):
        return (self.dt, self.dg, self.xLim, self.zLim)

    @property
    def shape(self):
        return (len(self.zj), len(self.xi))


def pack(events, coeffs):
    return np.concatenate([np.asarray(events, float).ravel(), np.asarray(coeffs, float).ravel()])


def unpack(m, n_events, shape):
    ev = m[:NPAR * n_events].reshape(n_events, NPAR)
    w = m[NPAR * n_events:].reshape(shape)
    return ev, w


def _branch_weights(C):
    # (C1, C2, C3, C4=0, C5=0) for the single-ray routines
    return (C[0], C[1], C[2], 0.0, 0.0)


# ---------------------------------------------------------------------------
# One event (two rays)
# ---------------------------------------------------------------------------
def event_misfit(ev, d, coeffs, setup, C):
    x0, z0, ths, thr, ts, tr = ev
    wb = _branch_weights(C)
    Js = adj.single_ray_misfit((x0, z0, ths, ts), (d[0], d[1], d[2], 0.0, 0.0), coeffs, setup.grid, wb)
    Jr = adj.single_ray_misfit((x0, z0, thr, tr), (d[3], d[4], d[5], 0.0, 0.0), coeffs, setup.grid, wb)
    return Js + Jr + 0.5 * C[4] * (ts + tr - d[6]) ** 2


def event_gradient(ev, d, coeffs, setup, C, sum_origin=True):
    """Misfit and gradient of one event.

    sum_origin=False reproduces the (incorrect) per-branch derivative with
    respect to x0, z0 (only the source branch is used); kept to quantify the
    error of that variant in test_two_rays.py.
    """
    x0, z0, ths, thr, ts, tr = ev
    wb = _branch_weights(C)
    Js, gs, gws = adj.single_ray_gradient((x0, z0, ths, ts), (d[0], d[1], d[2], 0.0, 0.0),
                                          coeffs, setup.grid, setup.xi, setup.zj, wb)
    Jr, gr, gwr = adj.single_ray_gradient((x0, z0, thr, tr), (d[3], d[4], d[5], 0.0, 0.0),
                                          coeffs, setup.grid, setup.xi, setup.zj, wb)
    rt = ts + tr - d[6]
    J = Js + Jr + 0.5 * C[4] * rt ** 2
    if sum_origin:
        gx0, gz0 = gs[0] + gr[0], gs[1] + gr[1]          # Eq. 61 (shared origin)
    else:
        gx0, gz0 = gs[0], gs[1]
    g = np.array([gx0, gz0,
                  gs[2], gr[2],                           # Eq. 62
                  gs[3] + C[4] * rt, gr[3] + C[4] * rt])  # Eqs. 66-67
    return J, g, gws + gwr                                # Eq. 63


# ---------------------------------------------------------------------------
# Regularisation: second differences of w in x and z
# ---------------------------------------------------------------------------
def laplacian_penalty(w):
    """r(w) = 1/2 (||D_xx w||^2 + ||D_zz w||^2) and its gradient."""
    dxx = w[:, :-2] - 2 * w[:, 1:-1] + w[:, 2:]
    dzz = w[:-2, :] - 2 * w[1:-1, :] + w[2:, :]
    r = 0.5 * (np.sum(dxx ** 2) + np.sum(dzz ** 2))
    g = np.zeros_like(w)
    g[:, :-2] += dxx; g[:, 1:-1] -= 2 * dxx; g[:, 2:] += dxx
    g[:-2, :] += dzz; g[1:-1, :] -= 2 * dzz; g[2:, :] += dzz
    return r, g


# ---------------------------------------------------------------------------
# All events
# ---------------------------------------------------------------------------
def total_misfit(m, D, setup, C, lam=0.0, w_ref=None):
    n = len(D)
    ev, w = unpack(m, n, setup.shape)
    J = sum(event_misfit(ev[i], D[i], w, setup, C) for i in range(n))
    if lam > 0:
        J += lam * laplacian_penalty(w - (0 if w_ref is None else w_ref))[0]
    return J


def total_gradient(m, D, setup, C, lam=0.0, w_ref=None, sum_origin=True):
    n = len(D)
    ev, w = unpack(m, n, setup.shape)
    J = 0.0
    g_ev = np.zeros((n, NPAR))
    g_w = np.zeros(setup.shape)
    for i in range(n):
        Ji, gi, gwi = event_gradient(ev[i], D[i], w, setup, C, sum_origin)
        J += Ji
        g_ev[i] = gi
        g_w += gwi
    if lam > 0:
        r, gr = laplacian_penalty(w - (0 if w_ref is None else w_ref))
        J += lam * r
        g_w += lam * gr
    return J, pack(g_ev, g_w)


# ---------------------------------------------------------------------------
# Synthetic data and initialisation helpers
# ---------------------------------------------------------------------------
def trace_to_surface(x0, z0, theta, coeffs, setup, tmax=3.0, z_surf=0.0):
    """Traces an up-going ray from (x0, z0) until it reaches z = z_surf.
    Returns the traveltime and the final state, or None if it never arrives."""
    r0, _ = adj.initial_state(x0, z0, theta, coeffs, setup.dg)
    t, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tmax, r0, setup.xLim, setup.zLim, coeffs, setup.dg)
    idx = np.where(rt[:, 1] <= z_surf)[0]
    if len(idx) == 0 or idx[0] == 0:
        return None
    i = idx[0]
    # linear interpolation of the crossing time, then exact re-trace to it
    a = (rt[i - 1, 1] - z_surf) / (rt[i - 1, 1] - rt[i, 1])
    tc = t[i - 1] + a * (t[i] - t[i - 1])
    for _ in range(3):  # Newton refinement on z(t) = z_surf
        tt, r, dr = adj.ray_tracer_rk2_t(setup.dt, tc, r0, setup.xLim, setup.zLim, coeffs, setup.dg)
        tc -= (r[-1, 1] - z_surf) / dr[1]
    tt, r, _ = adj.ray_tracer_rk2_t(setup.dt, tc, r0, setup.xLim, setup.zLim, coeffs, setup.dg)
    return tc, r[-1]


def make_event_data(x0, z0, ths, thr, coeffs, setup):
    """Ray pair from a scatterer to the surface -> picked data and true params."""
    s = trace_to_surface(x0, z0, ths, coeffs, setup)
    r = trace_to_surface(x0, z0, thr, coeffs, setup)
    if s is None or r is None:
        return None
    ts, ys = s
    tr, yr = r
    d = np.array([ys[0], ys[1], ys[2], yr[0], yr[1], yr[2], ts + tr])
    ev = np.array([x0, z0, ths, thr, ts, tr])
    return d, ev


def initial_event_params(d, coeffs, setup):
    """Initialisation of the ray parameters of one event in a given velocity
    model: rays are shot downwards from the picked source and receiver
    positions with the picked slopes, each for half the picked two-way time;
    x0 is the midpoint of the two end points and the take-off angles are
    those of the reversed slowness vectors there."""
    pts, ths = [], []
    for (xs, zs, px) in [(d[0], d[1], d[2]), (d[3], d[4], d[5])]:
        v = adj.interp2d_bsplines_core(adj.mirrorW2d(coeffs), max(zs, setup.zLim[0]) / setup.dg,
                                       xs / setup.dg)
        pz = np.sqrt(max(1.0 / v ** 2 - px ** 2, 1e-12))       # down-going
        r0 = np.array([xs, zs, -px, pz])                         # reversed horizontal slowness
        _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, 0.5 * d[6], r0, setup.xLim, setup.zLim, coeffs,
                                        setup.dg)
        pts.append(rt[-1, :2])
        # take-off angle at the end point: direction of the reversed slowness
        ths.append(np.arctan2(-rt[-1, 2], -rt[-1, 3]))
    x0, z0 = 0.5 * (pts[0] + pts[1])
    th_s = np.mod(ths[0], 2 * np.pi)
    th_r = np.mod(ths[1], 2 * np.pi)
    return np.array([x0, z0, th_s, th_r, 0.5 * d[6], 0.5 * d[6]])


# ---------------------------------------------------------------------------
# Sparse sensitivity (Fréchet) matrix for Gauss-Newton
# ---------------------------------------------------------------------------
def event_residual_jacobian(ev, d, coeffs, setup, C):
    """Weighted residuals (7,) and Jacobian rows of one event.

    Residual order: x_s, z_s, px_s, x_r, z_r, px_r, t_s + t_r - t_sr.
    Returns r_w (7,), J_ev (7, 6) and J_w (7, Nz, Nx), all multiplied by
    sqrt(C_i), so that the data misfit is 0.5 ||r_w||^2.
    """
    x0, z0, ths, thr, ts, tr = ev
    sq = np.sqrt([C[0], C[1], C[2]])
    rs, Jrs, Jws = adj.single_ray_residual_jacobian((x0, z0, ths, ts), d[0:3], coeffs, setup.grid,
                                                    setup.xi, setup.zj)
    rr, Jrr, Jwr = adj.single_ray_residual_jacobian((x0, z0, thr, tr), d[3:6], coeffs, setup.grid,
                                                    setup.xi, setup.zj)
    r_w = np.zeros(7)
    J_ev = np.zeros((7, NPAR))
    J_w = np.zeros((7,) + setup.shape)
    for a in range(3):
        r_w[a] = sq[a] * rs[a]
        J_ev[a, [0, 1, 2, 4]] = sq[a] * Jrs[a]
        J_w[a] = sq[a] * Jws[a]
        r_w[3 + a] = sq[a] * rr[a]
        J_ev[3 + a, [0, 1, 3, 5]] = sq[a] * Jrr[a]
        J_w[3 + a] = sq[a] * Jwr[a]
    st5 = np.sqrt(C[4])
    r_w[6] = st5 * (ts + tr - d[6])
    J_ev[6, 4] = J_ev[6, 5] = st5
    return r_w, J_ev, J_w


def sparse_jacobian(m, D, setup, C, tol=0.0):
    """Global weighted residual vector and sparse Jacobian (7N x (6N + M))."""
    from scipy import sparse
    n = len(D)
    ev, w = unpack(m, n, setup.shape)
    M = w.size
    rows, cols, vals = [], [], []
    r = np.zeros(7 * n)
    for i in range(n):
        r_w, J_ev, J_w = event_residual_jacobian(ev[i], D[i], w, setup, C)
        r[7 * i:7 * i + 7] = r_w
        for a in range(7):
            ce = np.nonzero(J_ev[a])[0]
            rows += [7 * i + a] * len(ce); cols += list(NPAR * i + ce); vals += list(J_ev[a, ce])
            Jw = J_w[a].ravel()
            cw = np.nonzero(np.abs(Jw) > tol)[0]
            rows += [7 * i + a] * len(cw); cols += list(NPAR * n + cw); vals += list(Jw[cw])
    G = sparse.csr_matrix((vals, (rows, cols)), shape=(7 * n, NPAR * n + M))
    return r, G


def laplacian_operator(shape):
    """Sparse D = [D_xx; D_zz] with r(w) = 0.5 ||D w||^2 (same as laplacian_penalty)."""
    from scipy import sparse
    nz, nx = shape
    idx = np.arange(nz * nx).reshape(shape)
    rows, cols, vals = [], [], []
    k = 0
    for j in range(nz):
        for i in range(nx - 2):
            rows += [k] * 3; cols += [idx[j, i], idx[j, i + 1], idx[j, i + 2]]; vals += [1, -2, 1]; k += 1
    for j in range(nz - 2):
        for i in range(nx):
            rows += [k] * 3; cols += [idx[j, i], idx[j + 1, i], idx[j + 2, i]]; vals += [1, -2, 1]; k += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(k, nz * nx))


def residual_vector(m, D, setup, C):
    """Weighted residuals (7N,) by forward ray tracing only."""
    n = len(D)
    ev, w = unpack(m, n, setup.shape)
    sq = np.sqrt([C[0], C[1], C[2]])
    r = np.zeros(7 * n)
    for i in range(n):
        x0, z0, ths, thr, ts, tr = ev[i]
        for b, (th, tt) in enumerate([(ths, ts), (thr, tr)]):
            r0, _ = adj.initial_state(x0, z0, th, w, setup.dg)
            _, rt, _ = adj.ray_tracer_rk2_t(setup.dt, tt, r0, setup.xLim, setup.zLim, w, setup.dg)
            r[7 * i + 3 * b:7 * i + 3 * b + 3] = sq * (rt[-1, :3] - D[i, 3 * b:3 * b + 3])
        r[7 * i + 6] = np.sqrt(C[4]) * (ts + tr - D[i, 6])
    return r
