import numpy as np
import matplotlib.pyplot as plt
import adjointlib as adj

# Define constants
dg_over = 10 / 1000
xover = np.arange(0, 3600 / 1000 + dg_over, dg_over)
zover = np.arange(0, 1800 / 1000 + dg_over, dg_over)

v_line_z = 1.5 + zover
v_line_x = np.tile(0.3 * xover, (len(zover), 1))
v_depth = np.tile(v_line_z[:, np.newaxis], (1, len(xover))) + v_line_x

factor = 20
v = v_depth[::factor, ::factor]
x = xover[::factor]
z = zover[::factor]
dg = factor * dg_over

# Compute coefficients
coeffs_v = adj.coeffs_bsplines_2d(v)
# Interpolate velocity model
Vbsplines, coeffs = adj.interp2d_bsplines(v, factor, factor)

# %% Perfect ray

dt = 0.001
xLim = [x[0], x[-1]]
zLim = [z[0], z[-1]]
x0_p = 1500 / 1000
z0_p = 1500 / 1000
angle_p = 40
tmax = 0.2
theta0_p = np.pi * (180 - angle_p) / 180

v0_p = adj.interp2d_bsplines_core(adj.mirrorW2d(coeffs_v), z0_p / dg, x0_p / dg)
m0_p = np.array([x0_p, z0_p, theta0_p])
r0_p = np.array([x0_p, z0_p, np.sin(theta0_p) / v0_p, np.cos(theta0_p) / v0_p])

r0 = r0_p
tray, rt, dray = adj.ray_tracer_rk2_t(dt, tmax, r0, xLim, zLim, coeffs_v, dg)

# Picking from the perfect ray
x_s = rt[-1, 0]
z_s = rt[-1, 1]
px_s = rt[-1, 2]
pz_s = rt[-1, 3]
tf_s = tray[-1]

d_pick = np.array([x_s, z_s, px_s, pz_s, tf_s])

# %% Tomography

# Startup values for the tomography
xnow = 1600 / 1000
znow = 1600 / 1000
angle = 20
tmax2 = 0.3
theta_now = np.pi * (180 - angle) / 180

v0_now = adj.interp2d_bsplines_core(adj.mirrorW2d(coeffs_v), znow / dg, xnow / dg)
m0_now = np.array([xnow, znow, theta_now])
r0_now = np.array([xnow, znow, np.sin(theta_now) / v0_now, np.cos(theta_now) / v0_now])

# Ray tracing
tray_rk2, rt_rk2, dray_rk2 = adj.ray_tracer_rk2_t(dt, tmax2, r0_now, xLim, zLim, coeffs_v, dg)

#Auxiliary variables for evaluating the derivatives with respect to x0 and z0
v0 = v0_now
theta0 = theta_now
vx0 = (1 / dg) * adj.interp2d_dx_bsplines_core(adj.mirrorW2d(coeffs_v), znow / dg, xnow / dg)
vz0 = (1 / dg) * adj.interp2d_dz_bsplines_core(adj.mirrorW2d(coeffs_v), znow / dg, xnow / dg)

# Analytical slowness at the initial position
px0_ideal = np.sin(theta0) / v0
pz0_ideal = np.cos(theta0) / v0

# %% Adjoint state method
alpha = 1e0
beta = 1e0
for ik in range(1, 5):
    kte = np.zeros(5)
    kte[ik - 1] = 1

    rf = rt_rk2[-1]
    tf = tray_rk2[-1]
    xf, zf, pxf, pzf = rf
    lambdaf_rk2 = np.array([-(xf - x_s) * kte[0], -(zf - z_s) * kte[1], -alpha * (pxf - px_s) * kte[2],
                            -alpha * (pzf - pz_s) * kte[3]])

    r_ad_rk2, tray_ad_rk2, _ = adj.adjoint_state_solver_rk2_t(dt, rf, lambdaf_rk2, tf, xLim, zLim, coeffs_v, dg)

    # State variables at t=0
    mu1, mu2, mu3, mu4 = r_ad_rk2[-1, 4:]
    
    # Term for the derivative near to the source
    A = (mu3 * np.sin(theta0) + mu4 * np.cos(theta0))
    
    #Derivatives
    dJdtheta0 = mu4 * px0_ideal - mu3 * pz0_ideal
    dJdx0 = -mu1 + (A / (v0 ** 2))*vx0
    dJdz0 = -mu2 + (A / (v0 ** 2))*vz0

    dJdtf = (xf - x_s) * dray_rk2[0] + \
            (zf - z_s) * dray_rk2[1] + \
            alpha * (pxf - px_s) * dray_rk2[2] + \
            alpha * (pzf - pz_s) * dray_rk2[3] + \
            beta * (tf - tf_s)

    # Plotting
    if ik == 1:
        plt.figure(1)
        plt.imshow(np.flipud(Vbsplines), extent=[xover[0], xover[-1], zover[0], zover[-1]])
        plt.jet()
        plt.colorbar()
        plt.xlabel('x (km)')
        plt.ylabel('z (km)')
        plt.title('Velocity model')
        plt.plot(rt[:, 0], rt[:, 1], 'k', linewidth=2)
        plt.plot(rt_rk2[:, 0], rt_rk2[:, 1], 'b', linewidth=2)
        plt.plot(r_ad_rk2[:, 0], r_ad_rk2[:, 1], 'b--', linewidth=2)
        for zi in z:
            plt.plot(x, zi * np.ones_like(x), 'kx', linewidth=2)
        plt.tight_layout()
        plt.gca().invert_yaxis()
        plt.show()

    # Test dx0
    G2  = dJdx0
    Jx0 = 0.5 * ((x_s - xf) ** 2) * kte[0] + \
          0.5 * ((z_s - zf) ** 2) * kte[1] + \
          0.5 * alpha * ((px_s - pxf) ** 2) * kte[2] + \
          0.5 * alpha * ((pz_s - pzf) ** 2) * kte[3] + \
          0.5 * beta * ((tf_s - tf) ** 2) * kte[4]

    dx0 = np.linspace(-0.4, 0.4, 21)
    Jnum_x = np.zeros_like(dx0)
    Japp_x = np.zeros_like(dx0)
    
    for idx, dx0_val in enumerate(dx0):
        xnow_ii = xnow + dx0_val
        
        # Update of v0_ii for each spatial perturbation
        v0_ii = adj.interp2d_bsplines_core(adj.mirrorW2d(coeffs_v), znow / dg, xnow_ii / dg)
        # The initial slownesses physically change with the new positions
        r0_ii = np.array([xnow_ii, znow, np.sin(theta_now) / v0_ii, np.cos(theta_now) / v0_ii])
        
        tray_ii, rt_ii, _ = adj.ray_tracer_rk2_t(dt, tmax2, r0_ii, xLim, zLim, coeffs_v, dg)
        xf_k, zf_k, pxf_k, pzf_k = rt_ii[-1]
        tf_k = tray_ii[-1]
        
        if ik == 1:
            plt.plot(rt_ii[:, 0], rt_ii[:, 1], 'r', linewidth=2)

        Jnum_x[idx] = 0.5 * ((x_s - xf_k) ** 2) * kte[0] + \
                      0.5 * ((z_s - zf_k) ** 2) * kte[1] + \
                      0.5 * alpha * ((px_s - pxf_k) ** 2) * kte[2] + \
                      0.5 * alpha * ((pz_s - pzf_k) ** 2) * kte[3] + \
                      0.5 * beta * ((tf_s - tf_k) ** 2) * kte[4]

        Japp_x[idx] = Jx0 + G2 * dx0_val

    # Plot cost functions
    str_cost = {1: 'x', 2: 'z', 3: 'px', 4: 'pz'}[ik]
    plt.figure(2,figsize=(10, 8))
    plt.subplot(2, 2, ik)
    plt.plot(dx0, Jnum_x, linewidth=2, label=fr'$J_{ik}$($x_{{0}} + \delta x_{{0}}$)')
    plt.plot(dx0, Japp_x, 'r', linewidth=2, label=fr'$J_{ik}$($x_{{0}}$) + $ G_2 \delta x_{{0}}$')
    plt.xlabel(r'$\delta x_{0}$')
    plt.ylabel('Cost function')
    plt.title(f'Cost function {str_cost}')
    plt.legend()
    plt.tight_layout()
    plt.show()
