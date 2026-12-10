# Copyright (c) 2026, The University of Texas at Austin
# All Rights reserved.
# See file COPYRIGHT for details.
#
# This file is part of the SRT for Cylindrical Apertures Library. For more information and source code
# availability see https://github.com/precise-lab/SRT_cylindrical_aperture.
#
# SRT for Cylindrical Apertures is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License (as published by the Free
# Software Foundation) version 3.0 dated June 2007.

import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
import pylops
from phantominator import shepp_logan

import sys
sys.path.append('../')
from caSRT import *


def voxel_centers(im_shape, L, H):
    """
    Coordinates of the voxel centers, consistent with the index conventions of
    CircularRadonTransform (x, y) and CircularRadonTransform_ZR (z).
    """
    Nz, Ny, Nx = im_shape
    dx = L/Nx
    dz = H/Nz
    x = (np.arange(Nx) + 1 - np.floor(Nx/2))*dx
    y = (np.arange(Ny) + 1 - np.floor(Ny/2))*dx
    z = (np.arange(Nz) + 1 - Nz/2)*dz
    return z, y, x


def ball_phantom(im_shape, L, H, center, radius, n_sub=4):
    """
    Indicator function of the ball |r - center| <= radius. Each voxel value is the
    fraction of the voxel inside the ball, estimated with n_sub^3 sub-samples.
    """
    Nz, Ny, Nx = im_shape
    dx = L/Nx
    dz = H/Nz
    z, y, x = voxel_centers(im_shape, L, H)
    offsets = (np.arange(n_sub) + 0.5)/n_sub - 0.5

    p0 = np.zeros(im_shape)
    for oz in offsets:
        for oy in offsets:
            for ox in offsets:
                Z, Y, X = np.meshgrid(z + oz*dz, y + oy*dx, x + ox*dx, indexing='ij')
                p0 += ((X - center[0])**2 + (Y - center[1])**2 + (Z - center[2])**2 <= radius**2)
    return p0/n_sub**3


def ball_exact(sensors, radii, center, radius):
    """
    Analytic SRT data g and pressure p of a uniform ball (p0 = 1) of radius a, for a
    transducer at distance d from the center of the ball and sphere radius rho = c0 t:

        g = pi rho/d (a^2 - (d - rho)^2),    p = (d - rho)/(2 d)     if |d - rho| <= a,

    and 0 otherwise (p is the well-known N-shaped wave).
    sensors has shape Nviews x Nheights x 3. Returns arrays of shape Nviews x Nheights x Ntimes.
    """
    d = np.linalg.norm(sensors - np.asarray(center), axis=-1)[..., None]
    rho = np.asarray(radii)[None, None, :]
    inside = np.abs(d - rho) <= radius
    g = np.where(inside, np.pi*rho/d*(radius**2 - (d - rho)**2), 0.)
    p = np.where(inside, (d - rho)/(2.*d), 0.)
    return g, p, d


def test_adj(op):
    """Inner product test <y, A x> = <A^T y, x> with random x and y."""
    x = cp.random.randn(*op.im_shape, dtype=op.dtype)
    y = cp.random.randn(*op.data_shape, dtype=op.dtype)

    y_Ax = cp.sum(y*op.fwd(x))
    ATy_x = cp.sum(op.bwd(y)*x)

    print("Adjoint test: ", 2*(y_Ax - ATy_x)/(np.abs(y_Ax) + np.abs(ATy_x)))


def test_ball(pact, L, H, R, angles, heights, center, radius):
    """
    Compare the numerical SRT (G p0) and PACT (D G p0) data of a ball phantom with the
    analytic solution. The errors reported test:
        G p0 vs g_exact:  the discrete SRT (voxelization and quadrature errors)
        D g_exact vs p_exact: the discrete g-to-p relationship alone. Exact (up to
                          roundoff) away from the two jumps of the N-shaped wave.
        D G p0 vs p_exact: the full PACT operator.
    """
    srt = pact.srt
    p0 = cp.asarray(ball_phantom(pact.im_shape, L, H, center, radius), dtype=pact.dtype)
    dz = H/pact.im_shape[0]
    dx = L/pact.im_shape[2]
    print("Ball volume: discrete {:.5f}, exact {:.5f}".format(float(cp.sum(p0))*dx*dx*dz,
                                                            4./3.*np.pi*radius**3))

    sensors = np.stack(np.broadcast_arrays(R*np.cos(angles)[:, None],
                                           R*np.sin(angles)[:, None],
                                           heights[None, :]), axis=-1)
    g_ex, p_ex, d = ball_exact(sensors, pact.radii, center, radius)

    g_num = cp.asnumpy(srt.fwd(p0))
    p_num = cp.asnumpy(pact.fwd(p0))
    p_Dex = cp.asnumpy(pact.g_to_p(cp.asarray(g_ex, dtype=pact.dtype)))

    # Exclude the samples next to the jumps of the N-shaped wave
    drho = pact.radii[1] - pact.radii[0]
    away = np.abs(np.abs(d - pact.radii[None, None, :]) - radius) > 3*drho

    def rel_err(u, v, mask=None):
        if mask is None:
            mask = np.ones(u.shape, dtype=bool)
        return np.linalg.norm((u - v)[mask])/np.linalg.norm(v[mask])

    print("G p0     vs g_exact: relative L2 error {:.3e}".format(rel_err(g_num, g_ex)))
    print("D g_exact vs p_exact: relative L2 error {:.3e} (all samples), {:.3e} (away from jumps)".format(
        rel_err(p_Dex, p_ex), rel_err(p_Dex, p_ex, away)))
    print("D G p0   vs p_exact: relative L2 error {:.3e} (all samples), {:.3e} (away from jumps)".format(
        rel_err(p_num, p_ex), rel_err(p_num, p_ex, away)))

    # Plot g and p for two transducers
    t = pact.t
    Na, Nh = len(angles), len(heights)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for col, (m, j) in enumerate([(0, Nh//2), (Na//3, Nh-1)]):
        t_lo = (d[m, j, 0] - 1.5*radius)/pact.c0
        t_hi = (d[m, j, 0] + 1.5*radius)/pact.c0
        ax[0, col].plot(t, g_ex[m, j], 'k-', label='exact')
        ax[0, col].plot(t, g_num[m, j], 'r--', label='SRT')
        ax[0, col].set_title('g, angle = {:.0f} deg, height = {:.2f}'.format(np.degrees(angles[m]), heights[j]))
        ax[1, col].plot(t, p_ex[m, j], 'k-', label='exact (N-wave)')
        ax[1, col].plot(t, p_num[m, j], 'r--', label='PACT')
        ax[1, col].set_title('p, angle = {:.0f} deg, height = {:.2f}'.format(np.degrees(angles[m]), heights[j]))
        ax[1, col].set_xlabel('t')
        for row in range(2):
            ax[row, col].set_xlim(t_lo, t_hi)
            ax[row, col].legend()
    plt.tight_layout()
    plt.savefig("pact_ball.png")


def test_recon(pact, noise_level=0.01, niter=50, seed=0):
    """
    Reconstruct a 3D Shepp-Logan phantom from noisy PACT data with LSQR.
    The noise is Gaussian with standard deviation noise_level*max|p|.
    The relative error of the reconstruction is recorded at each iteration.
    """
    F = cp.asarray(shepp_logan(pact.im_shape), dtype=pact.dtype)

    p_clean = pact.fwd(F)
    sigma = noise_level*float(cp.abs(p_clean).max())
    rng = cp.random.default_rng(seed)
    p = p_clean + sigma*rng.standard_normal(p_clean.shape, dtype=pact.dtype)

    rel_err = []
    def callback(x):
        rel_err.append(float(cp.linalg.norm(x - F.ravel())/cp.linalg.norm(F)))

    sol = pylops.optimization.basic.lsqr(pact, p.ravel(), cp.zeros(pact.shape[1], dtype=pact.dtype),
                                         niter=niter, calc_var=False, show=False, callback=callback)
    F_hat = sol[0].reshape(pact.im_shape)

    print("LSQR, noise {:.1%} of max|p|, {} iterations: relative error {:.3e} (minimum {:.3e} at iteration {})".format(
        noise_level, niter, rel_err[-1], min(rel_err), int(np.argmin(rel_err)) + 1))

    # Central slices of the true and reconstructed images, data, and convergence history
    F_np = cp.asnumpy(F)
    F_hat_np = cp.asnumpy(F_hat)
    iz, iy = pact.im_shape[0]//2, pact.im_shape[1]//2
    vmin, vmax = F_np.min(), F_np.max()

    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    for row, (sl, name) in enumerate([(np.s_[iz, :, :], 'xy slice'), (np.s_[:, iy, :], 'xz slice')]):
        for col, (img, title, lim) in enumerate([(F_np[sl], 'True', (vmin, vmax)),
                                                 (F_hat_np[sl], 'LSQR', (vmin, vmax)),
                                                 (np.abs(F_np[sl] - F_hat_np[sl]), '|Error|', (None, None))]):
            im = ax[row, col].imshow(img, vmin=lim[0], vmax=lim[1])
            ax[row, col].set_title('{}, {}'.format(title, name))
            plt.colorbar(im, ax=ax[row, col])

    Na, Nh = pact.data_shape[0], pact.data_shape[1]
    im = ax[0, 3].imshow(cp.asnumpy(p[:, Nh//2, :]), aspect='auto',
                         extent=[pact.t[0], pact.t[-1], 360., 0.])
    ax[0, 3].set_title('Noisy pressure data, central height')
    ax[0, 3].set_xlabel('t')
    ax[0, 3].set_ylabel('angle [deg]')
    plt.colorbar(im, ax=ax[0, 3])

    ax[1, 3].semilogy(np.arange(1, len(rel_err) + 1), rel_err)
    ax[1, 3].set_title('Relative error')
    ax[1, 3].set_xlabel('LSQR iteration')
    ax[1, 3].grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig("pact_recon.png")


if __name__ == "__main__":
    """
    Example implementation of the photoacoustic computed tomography (PACT) imaging
    operator for a cylindrical aperture: the spherical Radon transform (SRT)
    followed by the relationship between the SRT data g and the pressure p,
        p(r', t) = 1/(4 pi c0^2) d/dt ( g(r', t)/t ).
    """

    #Number of voxels in the z, y, and x direction
    im_shape = [64, 128, 128]

    # FOV size
    Lx = Ly = 1.
    H = .5

    #Imager
    R = 0.75
    Na = 128
    angles = np.linspace(0, 2*np.pi, Na, endpoint=False)
    Nh = 2*im_shape[0]
    heights = np.linspace(-H, H, Nh)

    dr = Lx/(2*im_shape[2])

    # Speed of sound (normalized units)
    c0 = 1.

    Ayx = CircularRadonTransform(im_shape[2], Lx, R, angles = angles, dr = dr)
    Azr = CircularRadonTransform_ZR(im_shape[0], H, Ayx.numCircles,Ayx.min_radius,
                                    Ayx.max_radius, heights=heights)
    data_shape = [Na, Nh, Azr.numCircles]

    srt = SphericalRadonTransformGPU(im_shape, data_shape, Ayx.tocuda(), Azr.tocuda())
    pact = PACTOperator(srt, Azr.radii, c0=c0)

    print("Data size: {} (angles x heights x time samples)".format(pact.data_shape))
    print("Time samples: t = {:.4f}, ..., {:.4f}, dt = {:.3e}".format(pact.t[0], pact.t[-1], pact.dt))

    test_adj(pact)
    test_ball(pact, Lx, H, R, angles, heights, center=[0.08, -0.05, 0.02], radius=0.15)
    test_recon(pact, noise_level=0.01, niter=50)
