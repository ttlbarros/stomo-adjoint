"""Synthetic two-ray stereotomography problem shared by the inversion examples."""
import numpy as np
import adjointlib as adj
import stereotomo as st

dg_over = 0.01
xover = np.arange(0, 3.6 + dg_over, dg_over)
zover = np.arange(0, 1.8 + dg_over, dg_over)


def V_TRUE(x, z):
    return 1.6 + 0.7 * z + 0.1 * x + 0.35 * np.exp(-((x - 1.8) ** 2 + (z - 0.8) ** 2) / (2 * 0.3 ** 2))


def V_INIT(x, z):
    return 1.6 + 0.85 * z


def build(quick=False, seed=2026, factor=20, dt=2e-3, sig_p=0.005, sig_t=0.002):
    """Returns a dict with setup, data, true/initial parameters and weights."""
    rng = np.random.default_rng(seed)
    setup = st.Setup(dt=dt, dg=factor * dg_over, x_nodes=xover[::factor], z_nodes=zover[::factor])
    Xc, Zc = np.meshgrid(setup.xi, setup.zj)
    w_true = adj.coeffs_bsplines_2d(V_TRUE(Xc, Zc))
    w_init = adj.coeffs_bsplines_2d(V_INIT(Xc, Zc))
    xs_grid = np.arange(0.6, 3.01, 0.3 if not quick else 0.6)
    zs_grid = [0.6, 1.0, 1.4] if not quick else [0.8, 1.2]
    openings = [15.0, 30.0] if not quick else [20.0]
    D, EV = [], []
    for x0 in xs_grid:
        for z0 in zs_grid:
            for a in openings:
                dip = rng.uniform(-8, 8)
                ths, thr = np.deg2rad(180 - a + dip), np.deg2rad(180 + a + dip)
                out = st.make_event_data(x0, z0, ths, thr, w_true, setup)
                if out is None:
                    continue
                d, ev = out
                if min(d[0], d[3]) < 0.05 or max(d[0], d[3]) > 3.55:
                    continue
                D.append(d); EV.append(ev)
    D, EV = np.array(D), np.array(EV)
    n = len(D)
    D_obs = D.copy()
    D_obs[:, 2] += sig_p * rng.standard_normal(n)
    D_obs[:, 5] += sig_p * rng.standard_normal(n)
    D_obs[:, 6] += sig_t * rng.standard_normal(n)
    C = np.array([1 / 0.01 ** 2, 1 / 0.01 ** 2, 1 / 0.01 ** 2, 0.0, 1 / 0.004 ** 2])
    EV0 = np.array([st.initial_event_params(D_obs[i], w_init, setup) for i in range(n)])
    scale = np.concatenate([np.tile([0.05, 0.05, 0.05, 0.05, 0.01, 0.01], n),
                            np.full(w_init.size, 0.05)])
    return dict(setup=setup, D=D, D_obs=D_obs, EV=EV, EV0=EV0, w_true=w_true, w_init=w_init,
                C=C, scale=scale, n=n, sig_p=sig_p, sig_t=sig_t)


def subset(P, idx):
    """Problem restricted to a subset of events (same models and weights)."""
    Q = dict(P)
    for k in ['D', 'D_obs', 'EV', 'EV0']:
        Q[k] = P[k][idx]
    Q['n'] = len(idx)
    Q['scale'] = np.concatenate([np.tile([0.05, 0.05, 0.05, 0.05, 0.01, 0.01], Q['n']),
                                 np.full(P['w_init'].size, 0.05)])
    return Q
