import numpy as np


# ---------------------------------------------------------------------------
# Time grid
# ---------------------------------------------------------------------------
def time_grid(dt, tmax):
    """Uniform grid with step dt plus one final (shorter) step so that the
    last node is exactly tmax.

    The previous implementation used np.linspace(0, tmax, ceil(tmax/dt)+1),
    which silently changes the step size whenever tmax changes (e.g. tmax=0.3
    gives dt=1e-3 but tmax=0.30001 gives dt=9.967e-4). That makes the
    discrete misfit a non-smooth function of tmax and spoils finite-difference
    checks with small perturbations. Here dt is kept fixed.
    """
    n = int(np.floor(tmax / dt + 1e-9))
    t = dt * np.arange(n + 1)
    if tmax - t[-1] > 1e-12 * max(1.0, tmax):
        t = np.append(t, tmax)
    else:
        t[-1] = tmax
    return t


def _clamp(xt, zt, xlim1, xlim2, zlim1, zlim2):
    return min(max(xt, xlim1), xlim2), min(max(zt, zlim1), zlim2)


def _ray_rhs(y, coeffs_mirror, dg, lims):
    xt, zt = _clamp(y[0], y[1], *lims)
    v, vx, vz, _, _, _ = defvel(coeffs_mirror, xt, zt, dg)
    return np.array([(v ** 2) * y[2], (v ** 2) * y[3], -vx / v, -vz / v])


def _ray_adjoint_rhs(y, coeffs_mirror, dg, lims):
    """Right-hand side of the joint (state, adjoint) system, Eqs. 32 and 46-49."""
    xt, zt = _clamp(y[0], y[1], *lims)
    v, vx, vz, vxx, vzz, vxz = defvel(coeffs_mirror, xt, zt, dg)
    px, pz, l1, l2, l3, l4 = y[2], y[3], y[4], y[5], y[6], y[7]
    # Outside the box the forward right-hand side is evaluated at the clamped
    # point and does not depend on the clamped coordinate, so its derivative
    # (the source term of l1 or l2) is zero there.
    fx = 1.0 if xt == y[0] else 0.0
    fz = 1.0 if zt == y[1] else 0.0
    dl1 = fx * (-l1 * px * 2 * v * vx - l2 * pz * 2 * v * vx
                + l3 * (vxx / v - vx * vx / v ** 2) + l4 * (vxz / v - vx * vz / v ** 2))
    dl2 = fz * (-l1 * px * 2 * v * vz - l2 * pz * 2 * v * vz
                + l3 * (vxz / v - vx * vz / v ** 2) + l4 * (vzz / v - vz * vz / v ** 2))
    dl3 = -l1 * v ** 2
    dl4 = -l2 * v ** 2
    return np.array([(v ** 2) * px, (v ** 2) * pz, -vx / v, -vz / v, dl1, dl2, dl3, dl4])


# ---------------------------------------------------------------------------
# Forward ray tracing (RK2, midpoint)
# ---------------------------------------------------------------------------
def ray_tracer_rk2_t(dt, tmax, r0, xLim, zLim, coeffs_v, dg):
    tray = time_grid(dt, tmax)
    nt = len(tray)
    rt = np.zeros((nt, 4))
    rt[0] = r0
    coeffs_mirror = mirrorW2d(coeffs_v)
    lims = (xLim[0], xLim[-1], zLim[0], zLim[-1])

    for ii in range(1, nt):
        h = tray[ii] - tray[ii - 1]
        k1 = h * _ray_rhs(rt[ii - 1], coeffs_mirror, dg, lims)
        k2 = h * _ray_rhs(rt[ii - 1] + 0.5 * k1, coeffs_mirror, dg, lims)
        rt[ii] = rt[ii - 1] + k2

    # time derivative of the state at tf (used in dJ/dtf, Eq. 55)
    dray = _ray_rhs(rt[-1], coeffs_mirror, dg, lims)
    return tray, rt, dray


# ---------------------------------------------------------------------------
# Backward adjoint integration (RK2, midpoint)
# ---------------------------------------------------------------------------
def adjoint_state_solver_rk2_t(dt, rf, lambdaf, tf, xLim, zLim, coeffs_v, dg):
    """Integrates state and adjoint jointly from t=tf back to t=0.

    Returns
    -------
    rt   : (nt, 8) array [x, z, px, pz, l1, l2, l3, l4], ordered from tf to 0
    tray : times, ordered from tf to 0 (same nodes as the forward grid)
    v0   : velocity at the back-propagated position x(0)
    """
    tray = time_grid(dt, tf)[::-1]
    nt = len(tray)
    rt = np.zeros((nt, 8))
    rt[0] = np.concatenate([np.asarray(rf, float), np.asarray(lambdaf, float)])
    coeffs_mirror = mirrorW2d(coeffs_v)
    lims = (xLim[0], xLim[-1], zLim[0], zLim[-1])

    for ii in range(1, nt):
        h = tray[ii] - tray[ii - 1]          # negative step
        k1 = h * _ray_adjoint_rhs(rt[ii - 1], coeffs_mirror, dg, lims)
        k2 = h * _ray_adjoint_rhs(rt[ii - 1] + 0.5 * k1, coeffs_mirror, dg, lims)
        rt[ii] = rt[ii - 1] + k2

    # Previously v0 was the velocity at the last RK2 midpoint, not at x(0).
    xt, zt = _clamp(rt[-1, 0], rt[-1, 1], *lims)
    v0 = defvel(coeffs_mirror, xt, zt, dg)[0]
    return rt, tray, v0


def mirrorW2d(s):
    N, M = s.shape
    s_mirror = np.zeros((N + 3, M + 3))
    s_mirror[1:-2, 1:-2] = s
    
    # Mirror rows 1 and N-1
    s_mirror[0, 1:-2] = s[1, :]
    s_mirror[-2, 1:-2] = s[-2, :]
    
    # Mirror columns 1 and N-1
    s_mirror[1:-2, 0] = s[:, 1]
    s_mirror[1:-2, -2] = s[:, -2]
    
    # Edges treatment
    s_mirror[0, 0] = s[1, 1]
    s_mirror[0, -2] = s[1, -2]
    s_mirror[-2, 0] = s[-2, 1]
    s_mirror[-2, -2] = s[-2, -2]
    
    return s_mirror

def direct_filter_1d(s):
    N = len(s)
    z1 = -2 + np.sqrt(3)
    cplus = np.zeros(N)
    cminus = np.zeros(N)

    sum0 = 0
    for k in range(N):
        sum0 = sum0 + 6 * s[k] * (z1**(k))
    cplus[0] = sum0
    for k in range(1, N):
        cplus[k] = 6 * s[k] + z1 * cplus[k - 1]
    cminus[N - 1] = (z1 / (z1**2 - 1)) * (cplus[N - 1] + z1 * cplus[N - 2])
    for k in range(N - 2, -1, -1):
        cminus[k] = z1 * (cminus[k + 1] - cplus[k])
    return cminus

def direct_filter_2d(img):
    N, M = img.shape
    coeffs = np.zeros((N, M))

    # Filtrations along y
    for i in range(N):
        row = img[i, :]
        filt_row = direct_filter_1d(row)
        coeffs[i, :] = filt_row

    # Filtrations along x
    for j in range(M):
        col = coeffs[:, j]
        filt_col = direct_filter_1d(col)
        coeffs[:, j] = filt_col

    return coeffs

def coeffs_bsplines_2d(s):
    return direct_filter_2d(s)

def bspline(x):
    abs_x = abs(x)
    if (abs_x >= 0) and (abs_x < 1):
        betta = 2 / 3 - abs_x ** 2 + (abs_x ** 3) / 2
    elif (abs_x >= 1) and (abs_x < 2):
        betta = ((2 - abs_x) ** 3) / 6
    elif (abs_x >= 2):
        betta = 0
    return betta

def d1bspline(x):
    abs_x = abs(x)
    if abs_x >= 0 and abs_x < 1:
        betta = 0.5 * x * (3 * abs_x - 4)
    elif abs_x >= 1 and abs_x < 2:
        betta = (-x * (2 - abs_x)**2) / (2 * abs_x)
    else:
        betta = 0
    return betta

def d2bspline(x):
    abs_x = abs(x)
    if abs_x == 0:
        betta = -2
    elif abs_x > 0 and abs_x < 1:
        betta = 3 * x**2 / abs_x - 2
    elif abs_x >= 1 and abs_x < 2:
        betta = 2 - abs_x
    else:
        betta = 0
    return betta

def interp2d_bsplines(s, rate1, rate2):
    coeffs = coeffs_bsplines_2d(s)
    coeffs_mirror = mirrorW2d(coeffs)
    N = rate1 * s.shape[0] - (rate1 - 1)
    M = rate2 * s.shape[1] - (rate2 - 1)
    s_interp = np.zeros((N, M))
    
    for k in range(N):
        for l in range(M):
            s_interp[k, l] = interp2d_bsplines_core(coeffs_mirror, k/rate1, l/rate2)
    
    return s_interp, coeffs

def interp2d_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * bspline(row - k + 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * bspline(row - k + 0) * bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * bspline(row - k - 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * bspline(row - k - 2) * bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * bspline(row - k + 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * bspline(row - k + 0) * bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * bspline(row - k - 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * bspline(row - k - 2) * bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * bspline(row - k + 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * bspline(row - k + 0) * bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * bspline(row - k - 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * bspline(row - k - 2) * bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * bspline(row - k + 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * bspline(row - k + 0) * bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * bspline(row - k - 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * bspline(row - k - 2) * bspline(col - l - 2)
    )
    return interp_value

def interp2d_dz_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * d1bspline(row - k + 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * d1bspline(row - k + 0) * bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * d1bspline(row - k - 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * d1bspline(row - k - 2) * bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * d1bspline(row - k + 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * d1bspline(row - k + 0) * bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * d1bspline(row - k - 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * d1bspline(row - k - 2) * bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * d1bspline(row - k + 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * d1bspline(row - k + 0) * bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * d1bspline(row - k - 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * d1bspline(row - k - 2) * bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * d1bspline(row - k + 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * d1bspline(row - k + 0) * bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * d1bspline(row - k - 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * d1bspline(row - k - 2) * bspline(col - l - 2)
    )
    return interp_value

def interp2d_dx_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * bspline(row - k + 1) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * bspline(row - k + 0) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * bspline(row - k - 1) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * bspline(row - k - 2) * d1bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * bspline(row - k + 1) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * bspline(row - k + 0) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * bspline(row - k - 1) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * bspline(row - k - 2) * d1bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * bspline(row - k + 1) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * bspline(row - k + 0) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * bspline(row - k - 1) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * bspline(row - k - 2) * d1bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * bspline(row - k + 1) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * bspline(row - k + 0) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * bspline(row - k - 1) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * bspline(row - k - 2) * d1bspline(col - l - 2)
    )
    return interp_value

def interp2d_dzdz_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * d2bspline(row - k + 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * d2bspline(row - k + 0) * bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * d2bspline(row - k - 1) * bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * d2bspline(row - k - 2) * bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * d2bspline(row - k + 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * d2bspline(row - k + 0) * bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * d2bspline(row - k - 1) * bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * d2bspline(row - k - 2) * bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * d2bspline(row - k + 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * d2bspline(row - k + 0) * bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * d2bspline(row - k - 1) * bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * d2bspline(row - k - 2) * bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * d2bspline(row - k + 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * d2bspline(row - k + 0) * bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * d2bspline(row - k - 1) * bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * d2bspline(row - k - 2) * bspline(col - l - 2)
    )
    return interp_value

def interp2d_dxdx_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * bspline(row - k + 1) * d2bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * bspline(row - k + 0) * d2bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * bspline(row - k - 1) * d2bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * bspline(row - k - 2) * d2bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * bspline(row - k + 1) * d2bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * bspline(row - k + 0) * d2bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * bspline(row - k - 1) * d2bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * bspline(row - k - 2) * d2bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * bspline(row - k + 1) * d2bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * bspline(row - k + 0) * d2bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * bspline(row - k - 1) * d2bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * bspline(row - k - 2) * d2bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * bspline(row - k + 1) * d2bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * bspline(row - k + 0) * d2bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * bspline(row - k - 1) * d2bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * bspline(row - k - 2) * d2bspline(col - l - 2)
    )
    return interp_value

def interp2d_dxdz_bsplines_core(coeffs_mirror, row, col):
    k = int(row)
    l = int(col)
    
    interp_value = (
        coeffs_mirror[k + 0][l + 0] * d1bspline(row - k + 1) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 1][l + 0] * d1bspline(row - k + 0) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 2][l + 0] * d1bspline(row - k - 1) * d1bspline(col - l + 1) +
        coeffs_mirror[k + 3][l + 0] * d1bspline(row - k - 2) * d1bspline(col - l + 1) +

        coeffs_mirror[k + 0][l + 1] * d1bspline(row - k + 1) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 1][l + 1] * d1bspline(row - k + 0) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 2][l + 1] * d1bspline(row - k - 1) * d1bspline(col - l + 0) +
        coeffs_mirror[k + 3][l + 1] * d1bspline(row - k - 2) * d1bspline(col - l + 0) +

        coeffs_mirror[k + 0][l + 2] * d1bspline(row - k + 1) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 1][l + 2] * d1bspline(row - k + 0) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 2][l + 2] * d1bspline(row - k - 1) * d1bspline(col - l - 1) +
        coeffs_mirror[k + 3][l + 2] * d1bspline(row - k - 2) * d1bspline(col - l - 1) +

        coeffs_mirror[k + 0][l + 3] * d1bspline(row - k + 1) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 1][l + 3] * d1bspline(row - k + 0) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 2][l + 3] * d1bspline(row - k - 1) * d1bspline(col - l - 2) +
        coeffs_mirror[k + 3][l + 3] * d1bspline(row - k - 2) * d1bspline(col - l - 2)
    )
    return interp_value

def defvel_reference(coeffs_mirror, xtau, ztau, dg):
    """Original (scalar) implementation, kept for testing defvel."""
    v = interp2d_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    vx = (1 / dg) * interp2d_dx_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    vz = (1 / dg) * interp2d_dz_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    vxx = (1 / dg) * (1 / dg) * interp2d_dxdx_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    vzz = (1 / dg) * (1 / dg) * interp2d_dzdz_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    vxz = (1 / dg) * (1 / dg) * interp2d_dxdz_bsplines_core(coeffs_mirror, ztau / dg, xtau / dg)
    return v, vx, vz, vxx, vzz, vxz


def _d2bspline_vec(x):
    a = np.abs(x)
    return np.where(a < 1, 3 * a - 2, np.where(a < 2, 2 - a, 0.0))


def _bw(t):
    """Cubic B-spline weights (and 1st/2nd derivatives) of the 4-point stencil
    at fractional position t in [0,1); equal to bspline(t+1), bspline(t),
    bspline(t-1), bspline(t-2) and the corresponding derivatives."""
    t2 = t * t
    t3 = t2 * t
    u = 1.0 - t
    w = ((u * u * u) / 6.0, (3 * t3 - 6 * t2 + 4) / 6.0,
         (-3 * t3 + 3 * t2 + 3 * t + 1) / 6.0, t3 / 6.0)
    d = (-0.5 * u * u, 1.5 * t2 - 2 * t, -1.5 * t2 + t + 0.5, 0.5 * t2)
    s2 = (u, 3 * t - 2, 1 - 3 * t, t)
    return w, d, s2


def defvel(coeffs_mirror, xtau, ztau, dg):
    """v and its first and second derivatives at (xtau, ztau).

    Same result as defvel_reference (same mirrored coefficients and 4x4
    stencil) using closed-form B-spline weights and scalar arithmetic,
    which is several times faster in pure Python.
    """
    row, col = ztau / dg, xtau / dg
    k, l = int(row), int(col)
    wz, dz, sz = _bw(row - k)
    wx, dx, sx = _bw(col - l)
    C = coeffs_mirror[k:k + 4, l:l + 4].tolist()
    v = vx = vz = vxx = vzz = vxz = 0.0
    for i in range(4):
        Ci = C[i]
        a0 = Ci[0] * wx[0] + Ci[1] * wx[1] + Ci[2] * wx[2] + Ci[3] * wx[3]
        a1 = Ci[0] * dx[0] + Ci[1] * dx[1] + Ci[2] * dx[2] + Ci[3] * dx[3]
        a2 = Ci[0] * sx[0] + Ci[1] * sx[1] + Ci[2] * sx[2] + Ci[3] * sx[3]
        v += wz[i] * a0
        vx += wz[i] * a1
        vxx += wz[i] * a2
        vz += dz[i] * a0
        vxz += dz[i] * a1
        vzz += sz[i] * a0
    idg = 1.0 / dg
    return v, vx * idg, vz * idg, vxx * idg * idg, vzz * idg * idg, vxz * idg * idg


def _bspline_vec(x):
    a = np.abs(x)
    return np.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2,
                    np.where(a < 2, (2 - a) ** 3 / 6, 0.0))


def _d1bspline_vec(x):
    a = np.abs(x)
    return np.where(a < 1, 0.5 * x * (3 * a - 4),
                    np.where(a < 2, -np.sign(x) * (2 - a) ** 2 / 2, 0.0))


def _folded_basis(u, nodes, dg):
    """B-spline basis (and derivative) of each coefficient, evaluated at u.

    mirrorW2d extends the coefficient grid with a ghost node on each side:
    the node at nodes[0] - dg holds the coefficient of nodes[1], and the node
    at nodes[-1] + dg holds that of nodes[-2] (the next ghost is zero). The
    velocity therefore depends on these coefficients through two basis
    functions, and the derivative with respect to them must include both
    (adjoint of the mirroring). Returns arrays of shape (len(nodes), len(u)).
    """
    nodes = np.asarray(nodes, float)
    a = (np.asarray(u, float)[None, :] - nodes[:, None]) / dg
    B, dB = _bspline_vec(a), _d1bspline_vec(a) / dg
    for ghost, j in [(nodes[0] - dg, 1), (nodes[-1] + dg, len(nodes) - 2)]:
        ag = (np.asarray(u, float) - ghost) / dg
        B[j] += _bspline_vec(ag)
        dB[j] += _d1bspline_vec(ag) / dg
    return B, dB


def trapezoid_weights(t):
    """Quadrature weights of the trapezoidal rule on a (possibly non-uniform) grid."""
    t = np.asarray(t, float)
    h = np.abs(np.diff(t))
    w = np.zeros_like(t)
    w[:-1] += 0.5 * h
    w[1:] += 0.5 * h
    return w


def derivative_bsplines_coeffs(rt, xi, zj, dg, mu3, mu4, x0, z0, theta0, v0, dt,
                               coeffs_v, tray=None):
    """Gradient of the single-ray misfit w.r.t. all B-spline coefficients (Eq. 53).

    Parameters
    ----------
    rt    : output of adjoint_state_solver_rk2_t (ordered from tf to 0)
    xi,zj : node coordinates of the coefficient grid
    x0,z0,theta0,v0 : ray origin, take-off angle and v(x0) of the current model
                       (use the exact model values, not back-propagated ones)
    tray  : times returned by adjoint_state_solver_rk2_t. If None, a uniform
            grid with step dt is assumed.

    Returns
    -------
    dJdw : (len(zj), len(xi)) full gradient  I1+I2+I3+I4+I0
    I0   : (len(zj), len(xi)) contribution of the initial condition
           p(0) = (sin th0, cos th0)/v(x0), i.e. A B_k(x0) B_l(z0) / v0^2.

    Changes w.r.t. the original version
    -----------------------------------
    * I0 is now included in dJdw (it was returned separately and not used).
    * Trapezoidal quadrature on the actual time nodes (was a rectangle sum
      including both end points).
    * Vectorised; same coefficient indexing as before.
    """
    rt = rt[::-1]
    if tray is None:
        tray = dt * np.arange(len(rt))
    else:
        tray = np.asarray(tray)[::-1]
    wq = trapezoid_weights(tray)

    x_t, z_t, px_t, pz_t = rt[:, 0], rt[:, 1], rt[:, 2], rt[:, 3]
    l1, l2, l3, l4 = rt[:, 4], rt[:, 5], rt[:, 6], rt[:, 7]

    coeffs_mirror = mirrorW2d(coeffs_v)
    vel = np.array([defvel(coeffs_mirror, x_t[i], z_t[i], dg)[:3] for i in range(len(x_t))])
    v_t, vx_t, vz_t = vel[:, 0], vel[:, 1], vel[:, 2]

    Bk, dBk = _folded_basis(x_t, xi, dg)                    # (Nx, Nt)
    Bl, dBl = _folded_basis(z_t, zj, dg)                    # (Nz, Nt)

    # integrand pieces multiplying Bk*Bl, dBk*Bl and Bk*dBl
    c_BB = wq * (-2 * l1 * px_t * v_t - 2 * l2 * pz_t * v_t
                 - l3 * vx_t / v_t ** 2 - l4 * vz_t / v_t ** 2)
    c_dBkB = wq * l3 / v_t
    c_BdBl = wq * l4 / v_t

    Isum = (np.einsum('lt,kt,t->lk', Bl, Bk, c_BB)
            + np.einsum('lt,kt,t->lk', Bl, dBk, c_dBkB)
            + np.einsum('lt,kt,t->lk', dBl, Bk, c_BdBl))

    A = (mu3 * np.sin(theta0) + mu4 * np.cos(theta0)) / v0 ** 2
    I0 = A * np.outer(_folded_basis(np.atleast_1d(z0), zj, dg)[0][:, 0],
                      _folded_basis(np.atleast_1d(x0), xi, dg)[0][:, 0])

    return Isum + I0, I0


# ---------------------------------------------------------------------------
# Single-ray misfit and full gradient (convenience wrappers used by tests)
# ---------------------------------------------------------------------------
def initial_state(x0, z0, theta0, coeffs_v, dg):
    """p(0) = (sin th0, cos th0)/v(x0). Convention: theta0 measured from the
    +z axis (z pointing down); theta0 > 90 deg gives up-going rays."""
    v0 = interp2d_bsplines_core(mirrorW2d(coeffs_v), z0 / dg, x0 / dg)
    return np.array([x0, z0, np.sin(theta0) / v0, np.cos(theta0) / v0]), v0


def single_ray_misfit(m, d, coeffs_v, grid, weights=(1, 1, 1, 1, 1)):
    """m = (x0, z0, theta0, tf), d = (x*, z*, px*, pz*, tf*), weights = C1..C5."""
    x0, z0, th, tf = m
    dt, dg, xLim, zLim = grid
    r0, _ = initial_state(x0, z0, th, coeffs_v, dg)
    _, rt, _ = ray_tracer_rk2_t(dt, tf, r0, xLim, zLim, coeffs_v, dg)
    res = np.r_[rt[-1] - np.asarray(d[:4]), tf - d[4]]
    return 0.5 * np.sum(np.asarray(weights) * res ** 2)


def single_ray_gradient(m, d, coeffs_v, grid, xi, zj, weights=(1, 1, 1, 1, 1)):
    """Adjoint-state gradient of single_ray_misfit.

    Returns (J, g_ray, g_w) with g_ray = dJ/d(x0, z0, theta0, tf) and
    g_w = dJ/dw (same shape as coeffs_v).
    """
    x0, z0, th, tf = m
    dt, dg, xLim, zLim = grid
    C = np.asarray(weights, float)
    r0, v0 = initial_state(x0, z0, th, coeffs_v, dg)
    tray, rt, dray = ray_tracer_rk2_t(dt, tf, r0, xLim, zLim, coeffs_v, dg)
    rf = rt[-1]
    res = rf - np.asarray(d[:4])
    J = 0.5 * np.sum(C[:4] * res ** 2) + 0.5 * C[4] * (tf - d[4]) ** 2

    lamf = -C[:4] * res                                         # Eqs. 46-49 at tf
    rad, tad, _ = adjoint_state_solver_rk2_t(dt, rf, lamf, tf, xLim, zLim, coeffs_v, dg)
    mu1, mu2, mu3, mu4 = rad[-1, 4:]

    cm = mirrorW2d(coeffs_v)
    vx0 = interp2d_dx_bsplines_core(cm, z0 / dg, x0 / dg) / dg
    vz0 = interp2d_dz_bsplines_core(cm, z0 / dg, x0 / dg) / dg
    A = mu3 * np.sin(th) + mu4 * np.cos(th)
    g_ray = np.array([
        -mu1 + A / v0 ** 2 * vx0,                               # Eq. 38
        -mu2 + A / v0 ** 2 * vz0,                               # Eq. 39
        mu4 * np.sin(th) / v0 - mu3 * np.cos(th) / v0,          # Eq. 37
        np.sum(C[:4] * res * dray) + C[4] * (tf - d[4]),        # Eq. 55
    ])
    g_w, _ = derivative_bsplines_coeffs(rad, xi, zj, dg, mu3, mu4, x0, z0, th, v0,
                                        dt, coeffs_v, tray=tad)
    return J, g_ray, g_w


def single_ray_residual_jacobian(m, d, coeffs_v, grid, xi, zj, comps=(0, 1, 2)):
    """Fréchet derivatives of the end-point residuals of one ray.

    For each component i in comps (0: x, 1: z, 2: px, 3: pz), returns the
    derivatives of r_i = y_i(tf) - d_i with respect to (x0, z0, theta0, tf)
    and to all B-spline coefficients. Each row is obtained with one backward
    adjoint integration with terminal condition lambda(tf) = -e_i, i.e. it is
    the gradient of r_i computed with the same expressions as the misfit
    gradient (Eqs. 37-39, 53, 55). This is equivalent to the classical
    paraxial computation of one row of the sensitivity matrix.

    Returns res (len(comps),), J_ray (len(comps), 4), J_w (len(comps), Nz, Nx)
    """
    x0, z0, th, tf = m
    dt, dg, xLim, zLim = grid
    r0, v0 = initial_state(x0, z0, th, coeffs_v, dg)
    tray, rt, dray = ray_tracer_rk2_t(dt, tf, r0, xLim, zLim, coeffs_v, dg)
    rf = rt[-1]
    cm = mirrorW2d(coeffs_v)
    vx0 = interp2d_dx_bsplines_core(cm, z0 / dg, x0 / dg) / dg
    vz0 = interp2d_dz_bsplines_core(cm, z0 / dg, x0 / dg) / dg
    res = np.array([rf[i] - d[i] for i in comps])
    J_ray = np.zeros((len(comps), 4))
    J_w = np.zeros((len(comps), len(zj), len(xi)))
    for a, i in enumerate(comps):
        lamf = np.zeros(4)
        lamf[i] = -1.0
        rad, tad, _ = adjoint_state_solver_rk2_t(dt, rf, lamf, tf, xLim, zLim, coeffs_v, dg)
        mu1, mu2, mu3, mu4 = rad[-1, 4:]
        A = mu3 * np.sin(th) + mu4 * np.cos(th)
        J_ray[a] = [-mu1 + A / v0 ** 2 * vx0, -mu2 + A / v0 ** 2 * vz0,
                    mu4 * np.sin(th) / v0 - mu3 * np.cos(th) / v0, dray[i]]
        J_w[a], _ = derivative_bsplines_coeffs(rad, xi, zj, dg, mu3, mu4, x0, z0, th, v0,
                                               dt, coeffs_v, tray=tad)
    return res, J_ray, J_w
