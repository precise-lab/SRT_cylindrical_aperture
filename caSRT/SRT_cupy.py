# Copyright (c) 2022, Washington University in St. Louis.
#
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
import pylops 

from .CRT import *

class SphericalRadonTransformGPU(pylops.LinearOperator):
    """
    %SphericalRadonTransform  Creates a 3D spherical Radon tomography (SRT) test problem
    %
    % This function genetates a tomography test problem based on the spherical
    % Radon tranform where data consists of integrals along spherical shells.  This type
    % of problem arises, e.g., in photoacoustic imaging.
    %
    % The image domain is a cube centered at the origin.  The centers for the
    % integration circles are placed on a cylindrical measurement aperture just
    % outside the image domain.

    % For each circle center we integrate along a number of concentric circles
    % with equidistant radii, using the periodic trapezoidal rule. 
    %
    % Assumes isotropic voxel shape.
    % 
    % This implementation leverages the fact that for a columnated measurement
    % aperture, the SRT can be computed as the composition of two circular Radon
    % transforms as proposed by Haltmeier and Moon
    %
    %   M. Haltmeier, S. Moon, "The spherical Radon transform with centers on
    %   cylindrical surfaces", Journal of Mathematical Analysis and Applications
    %   448.1 (2017): 567-579.
    %
    % Input:
    %       im_shape: Shape of the image Nz x Ny x Nx. We assume Ny = Nx
    %.      data_shape: Shape of the data Nviews x Nheights x Ncircles
    %       Axy: Circular Radon transform matrix in the xy plane. Number of rows:
    %            Nviews*Ncircles; number of columns Nx*Ny
    %       Azr: Circular Radon transform matrix in the zr plane. Number of rows: 
    %            Nheights*Ncircles; Number of columns Ny*Ncircles     
    %
    % Output:
    %   A         The matrix is never formed explicitly, thus saving memory.
    %
    %
    % Based on Matlab code written: Per Christian Hansen, Jakob Sauer Jorgensen, and 
    % Maria Saxild-Hansen, 2010-2017 & Juergen Frikel, OTH Regensburg.
    """
    def __init__(self, im_shape, data_shape, Ayx, Azr):
        self.im_shape = tuple(im_shape)
        self.data_shape = tuple(data_shape)
        # pylops.MatrixMult defaults to float64: pass the dtype of the matrices explicitly
        self.Ayx = pylops.MatrixMult(Ayx, dtype=Ayx.dtype)
        self.Azr = pylops.MatrixMult(Azr, dtype=Azr.dtype)

        #Pylops compatibility
        super().__init__(dtype=np.result_type(Ayx.dtype, Azr.dtype),
                         shape=(int(np.prod(self.data_shape)), int(np.prod(self.im_shape))),
                         clinear=True, explicit=False, name="SRT")

    def _matvec(self,x):
        return self.fwd(x.reshape(self.im_shape)).flatten()

    def _rmatvec(self,y):
        return self.bwd(y.reshape(self.data_shape)).flatten()

    def fwd(self,x):
        assert( x.shape == self.im_shape)
        
        Na = self.data_shape[0]
        Nh = self.data_shape[1]
        numCircles = self.data_shape[2]
        Nr = self.Ayx.shape[0]//Na
        assert( Nr*Na == self.Ayx.shape[0])

        Nx = self.im_shape[2]
        Ny = self.im_shape[1]
        Nz = self.im_shape[0]
        
        b = cp.transpose( x.reshape(Nz,Nx*Ny), [1,0])
        b = self.Ayx.matmat(b) #NaNr times NZ
        b = b.reshape((Na,Nr, Nz)) #Na times Nr times Nz
        b = cp.transpose(b, axes = [2, 1, 0]) #Nz times Nr times Na
        b = b.reshape((Nz*Nr, Na)) #NzNr times Na

        bzr = self.Azr.matmat(b) #NhNr times Na
        
        return cp.transpose( bzr.reshape((Nh, numCircles, Na)), [2,0,1])
    
    def bwd(self,y):
        assert (y.shape==self.data_shape) #Nviews x Nheights x Ncircles
        Na = self.data_shape[0]
        Nh = self.data_shape[1]
        numCircles = self.data_shape[2]
        Nr = self.Ayx.shape[0]//Na
        assert( Nr*Na == self.Ayx.shape[0])

        Nx = self.im_shape[2]
        Ny = self.im_shape[1]
        Nz = self.im_shape[0]


        x = cp.transpose( y.reshape((Na, Nh*numCircles)), [1,0]) #NheightsNcircles x Nviews
        x = self.Azr.rmatmat(x) #NzNr x Nviews
        x = x.reshape((Nz, Nr, Na))  #Nz x Nr x Nviews
        x = cp.transpose(x, axes = [2, 1, 0]) #Nviews x Ncircles x Nz

        x = x.reshape((Na*Nr,Nz))
        x = self.Ayx.rmatmat(x) #NyNx x Nz

        return cp.transpose(x, [1,0]).reshape(self.im_shape)


class PACTOperator(pylops.LinearOperator):
    """
    Photoacoustic computed tomography (PACT) imaging operator for a cylindrical
    measurement aperture in a lossless, acoustically homogeneous medium.

    The operator maps the initial pressure distribution p0 to the acoustic pressure
    p(r', t) recorded at the transducer locations r' on the cylindrical aperture.
    It is the composition H = D G of

      * the spherical Radon transform G (SphericalRadonTransformGPU), i.e. Eq. (6) in [1]

            g(r', t) = int_V p0(r) delta(c0 t - |r' - r|) d^3r,

        the integral of p0 over the sphere of radius c0 t centered at r';

      * the relationship between g and the pressure p, i.e. Eq. (7) in [1]

            p(r', t) = 1/(4 pi c0^2) d/dt ( g(r', t) / t ).

    The SRT is sampled at the sphere radii `radii`, i.e. at times t_k = radii[k]/c0.
    The time derivative is discretized with centered differences as in Eq. (18) of [1]:

        [D g]_k = 1/(8 pi c0^2 dt) ( g_{k+1}/t_{k+1} - g_{k-1}/t_{k-1} ),

    with g_{-1} = g_{K} = 0 (zero padding outside the time window). Because the
    centered difference with zero padding is skew-symmetric, the adjoint is
    D^T p = -diag(1/t) * (centered difference of p) / (4 pi c0^2), and H^T = G^T D^T
    is the exact (matched) adjoint of H.

    Note: since t = radius/c0, Eq. (7) can be written as p = 1/(4 pi) d/dr ( g/r ),
    where r = c0 t. The discrete operator therefore does not depend on c0; the
    sound speed only defines the time axis self.t = radii/c0.

    [1] J. Poudel, Y. Lou, M. A. Anastasio, "A survey of computational frameworks for
        solving the acoustic inverse problem in three-dimensional photoacoustic
        computed tomography", Phys. Med. Biol. 64 (2019) 14TR01.

    Input:
        srt:    SphericalRadonTransformGPU operator. Data shape Nviews x Nheights x Ncircles.
        radii:  Radii of the integration spheres, one per circle (length Ncircles).
                Must be positive and uniformly spaced; use
                CircularRadonTransform_ZR.radii.
        c0:     Constant speed of sound (same length units as radii, per unit time).

    The data (pressure) has the same shape as the SRT data, Nviews x Nheights x Ntimes,
    with Ntimes = Ncircles and time as the fastest running index.
    """
    def __init__(self, srt, radii, c0=1.):
        radii = np.asarray(cp.asnumpy(radii), dtype=np.float64).ravel()
        Nt = srt.data_shape[2]
        if radii.shape[0] != Nt:
            raise ValueError("len(radii) = {} does not match the number of circles {} "
                             "of the SRT data".format(radii.shape[0], Nt))
        if Nt < 2:
            raise ValueError("At least two time samples are needed")
        if np.any(radii <= 0.):
            raise ValueError("All radii must be positive (t = radii/c0 > 0)")
        if c0 <= 0.:
            raise ValueError("The speed of sound c0 must be positive")

        self.srt = srt
        self.im_shape = srt.im_shape
        self.data_shape = srt.data_shape
        self.c0 = float(c0)
        self.radii = radii
        self.t = radii/self.c0

        self.dt = float((self.t[-1] - self.t[0])/(Nt - 1))
        if not np.allclose(np.diff(self.t), self.dt, rtol=1e-6, atol=0.):
            raise ValueError("radii must be uniformly spaced")

        # Kept in float64 and cast to the dtype of the data when applied, so that
        # float32 data stays float32.
        self._inv_t = cp.asarray(1./self.t)
        self._scale = 1./(4.*np.pi*self.c0**2)

        super().__init__(dtype=srt.dtype, shape=srt.shape,
                         clinear=True, explicit=False, name="PACT")

    def _matvec(self, x):
        return self.fwd(x.reshape(self.im_shape)).ravel()

    def _rmatvec(self, y):
        return self.bwd(y.reshape(self.data_shape)).ravel()

    def fwd(self, x):
        """p = D G p0. Input of shape im_shape, output of shape data_shape."""
        return self.g_to_p(self.srt.fwd(x))

    def bwd(self, y):
        """G^T D^T y. Input of shape data_shape, output of shape im_shape."""
        return self.srt.bwd(self.g_to_p_adjoint(y))

    def g_to_p(self, g):
        """Apply D, the discretization of Eq. (7): p = 1/(4 pi c0^2) d/dt (g/t)."""
        assert g.shape == self.data_shape
        inv_t = self._inv_t.astype(g.dtype, copy=False)
        return self._scale*self._centered_diff(g*inv_t)

    def g_to_p_adjoint(self, p):
        """Apply D^T = -1/(4 pi c0^2) diag(1/t) d/dt."""
        assert p.shape == self.data_shape
        inv_t = self._inv_t.astype(p.dtype, copy=False)
        return (-self._scale)*inv_t*self._centered_diff(p)

    def _centered_diff(self, u):
        """(u_{k+1} - u_{k-1})/(2 dt) along the time (last) axis, with u_{-1} = u_{K} = 0."""
        du = cp.empty_like(u)
        du[..., 1:-1] = u[..., 2:] - u[..., :-2]
        du[..., 0] = u[..., 1]
        du[..., -1] = -u[..., -2]
        du *= 1./(2.*self.dt)
        return du