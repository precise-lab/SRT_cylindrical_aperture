[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10694899.svg)](https://doi.org/10.5281/zenodo.10694899)

# SRT for Cylindrical Apertures
Implementation of the spherical Radon transform (SRT) that exploits a cylindrical measurement aperture geometry for computational efficiency.

Companion code for technical note

> L. Lozenski, R. Cam, M. Anastasio, and U. Villa, “Technical note: An efficient implementation of the spherical radon transform with cylindrical apertures,” arXiv, 2024 ([preprint](https://arxiv.org/abs/2205.05585?context=eess))

and journal article

> L. Lozenski, R. M. Cam, M. D. Pagel, M. A. Anastasio and U. Villa, "ProxNF: Neural Field Proximal Training for High-Resolution 4D Dynamic Image Reconstruction," in IEEE Transactions on Computational Imaging, vol. 10, pp. 1368-1383, 2024, doi: [10.1109/TCI.2024.3458397](https://ieeexplore.ieee.org/document/10675448)


Based on formulation proposed by Haltmeier and Moon in 

> M. Haltmeier, S. Moon, _The spherical Radon transform with centers on cylindrical surfaces_, Journal of Mathematical Analysis and Applications 448.1 (2017): 567-579.





An efficient implementation of the spherical Radon transform with cylindrical apertures

The spherical Radon transform (SRT) is an integral transform that maps a function to its integrals over concentric spherical shells centered at specified sensor locations. It has several imaging applications, including synthetic aperture radar and photoacoustic computed tomography. However, computation of the SRT can be expensive and its efficient implementation on general purpose graphic processing units (GPGPUs) often utilized non-matched implementation of its adjoint, leading to inconsistent gradients during iterative reconstruction methods. This work details an efficient implementation of the SRT and its adjoint for the case of a cylindrical measurement aperture. Exploiting symmetry of the cylindrical geometry, the SRT can then be expressed as the composition of two circular Radon transforms (CRT).  Utilizing this formulation then allows for an efficient implementation of the SRT as a discrete-to-discrete operator utilizing sparse matrix representation.

In this repository we provide our implementation of the SRT and its adjoint on the CPU and GPU, a photoacoustic computed tomography (PACT) imaging operator built on the SRT, and example applications.


# Installation

Install from GitHub with `pip`:
```bash
pip install "caSRT @ git+https://github.com/precise-lab/SRT_cylindrical_aperture.git"
```

Or clone the repository and install it in editable mode, so that changes to the source code take effect without reinstalling:
```bash
git clone https://github.com/precise-lab/SRT_cylindrical_aperture.git
cd SRT_cylindrical_aperture
pip install -e .
```

This installs the CPU code and its dependencies (`numpy` and `scipy`). Extras install the optional dependencies described below:

| Extra | Installs | Needed for |
|---|---|---|
| `cuda12` | `cupy-cuda12x`, `pylops` | GPU classes, CUDA 12.x |
| `cuda13` | `cupy-cuda13x`, `pylops` | GPU classes, CUDA 13.x |
| `examples` | `matplotlib`, `scikit-image`, `phantominator` | scripts in `applications` |

For example:
```bash
pip install "caSRT[cuda13,examples] @ git+https://github.com/precise-lab/SRT_cylindrical_aperture.git"
pip install -e ".[cuda13,examples]"     # editable install, from the repository folder
```


# Dependencies 

`numpy` and `scipy`: arrays, sparse matrices, and iterative solvers
```bash
conda install numpy scipy
```

`cupy`: NumPy-compatible arrays and sparse matrices on NVIDIA GPUs. Used by `SphericalRadonTransformGPU`, `PACTOperator`, and `CircularRadonTransform.tocuda()`. Install the package that matches your CUDA version (`cupy-cuda12x`, `cupy-cuda13x`, ...); the `[ctk]` extra also installs the CUDA libraries, if the CUDA Toolkit is not installed on the system.
```bash
pip install cupy-cuda13x
```

`pylops` (version 2.x): framework for linear operators and solvers (e.g., LSQR) that supports CuPy arrays. `SphericalRadonTransformGPU` and `PACTOperator` are PyLops linear operators.
```bash
pip install pylops
```

**Note:** CuPy and PyLops are optional. Without them, `import caSRT` provides only the CPU classes, and `CircularRadonTransform.tocuda()` raises an `ImportError`.

`matplotlib`: plotting in the examples
```bash
conda install matplotlib
```

`scikit-image`: collection of algorithms for image processing (2D phantoms in the CRT examples)
```bash
conda install scikit-image
```

`phantominator`: package for easy generation of numerical phantoms (3D phantoms in the SRT and PACT examples)
```bash
pip install phantominator
```

The GPU code was tested with Python 3.14, NumPy 2.5, SciPy 1.18, CuPy 14.2, and PyLops 2.9.


# Package contents

| Class | File | Description |
|---|---|---|
| `CircularRadonTransform` | `caSRT/CRT.py` | CRT in the (x, y) plane, with centers on a circle of radius `R` around a square field of view of side `L`. Sparse matrix; `tocuda()` returns a CuPy copy. |
| `CircularRadonTransform_ZR` | `caSRT/CRT.py` | CRT in the (z, r) half-plane, with centers on the z-axis at the given `heights`. `radii` are the radii of the integration circles (spheres of the SRT). |
| `SphericalRadonTransform` | `caSRT/SRT.py` | 3D SRT with centers on a cylinder, computed as the composition of the two CRTs (CPU, SciPy `LinearOperator`). |
| `SphericalRadonTransformGPU` | `caSRT/SRT_cupy.py` | Same as `SphericalRadonTransform`, on the GPU (CuPy arrays, PyLops `LinearOperator`). |
| `PACTOperator` | `caSRT/SRT_cupy.py` | PACT imaging operator: SRT followed by the relationship between SRT data and acoustic pressure (GPU, PyLops `LinearOperator`). |

The image domain is centered at the origin and has shape `Nz x Ny x Nx` (with `Ny = Nx`), height `H` along z, and side `L` in the (x, y) plane. The transducers lie on a cylinder of radius `R`, at the given `angles` and `heights`. The SRT data and the PACT data have shape `Nviews x Nheights x Ncircles`, where the last (fastest running) index is the sphere radius, or the time sample.


# PACT imaging operator

`PACTOperator` models photoacoustic computed tomography in a lossless, acoustically homogeneous medium with speed of sound $c_0$. It maps the initial pressure distribution $p_0$ to the pressure $p(\mathbf{r}', t)$ recorded at the transducer locations $\mathbf{r}'$ on the cylindrical aperture, following Eqs. (6) and (7) in

> J. Poudel, Y. Lou, M. A. Anastasio, _A survey of computational frameworks for solving the acoustic inverse problem in three-dimensional photoacoustic computed tomography_, Physics in Medicine & Biology 64 (2019) 14TR01 ([doi](https://doi.org/10.1088/1361-6560/ab2017))

$$
g(\mathbf{r}', t) = \int_V p_0(\mathbf{r})\, \delta\left(c_0 t - |\mathbf{r}' - \mathbf{r}|\right) d^3\mathbf{r},
\qquad
p(\mathbf{r}', t) = \frac{1}{4\pi c_0^2} \frac{\partial}{\partial t} \left( \frac{g(\mathbf{r}', t)}{t} \right),
$$

where $g(\mathbf{r}', t)$ is the integral of $p_0$ over the sphere of radius $c_0 t$ centered at $\mathbf{r}'$.

The discrete operator is $\mathbf{H} = \mathbf{D}\mathbf{G}$. Here $\mathbf{G}$ is the SRT (`SphericalRadonTransformGPU`), sampled at the sphere radii $\rho_k$ given by `CircularRadonTransform_ZR.radii`, i.e., at the times $t_k = \rho_k / c_0$. $\mathbf{D}$ discretizes the relationship between $g$ and $p$ with centered differences, as in Eq. (18) of Poudel et al.:

$$
[\mathbf{D}\mathbf{g}]_k = \frac{1}{8\pi c_0^2\, \Delta t} \left( \frac{g_{k+1}}{t_{k+1}} - \frac{g_{k-1}}{t_{k-1}} \right),
$$

with $g$ set to zero outside the sampled time window, where the spheres do not intersect the image domain.

- The adjoint $\mathbf{H}^T = \mathbf{G}^T \mathbf{D}^T$ is exact (matched), because the centered difference with zero padding is skew-symmetric.
- Since $t = \rho / c_0$, the pressure can be written as $p = \frac{1}{4\pi} \frac{\partial}{\partial \rho} \left( \frac{g}{\rho} \right)$. The discrete operator therefore does not depend on $c_0$, which only defines the time axis `pact.t`.

Example:

```python
import numpy as np
import cupy as cp
from caSRT import *

im_shape = [64, 128, 128]        # Nz x Ny x Nx
L, H, R = 1., 0.5, 0.75          # field of view (side, height) and aperture radius
angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
heights = np.linspace(-H/2, H/2, 9)
dr = L/(2*im_shape[2])           # spacing of the radii

Ayx = CircularRadonTransform(im_shape[2], L, R, angles=angles, dr=dr)
Azr = CircularRadonTransform_ZR(im_shape[0], H, Ayx.numCircles, Ayx.min_radius,
                                Ayx.max_radius, heights=heights)
data_shape = [len(angles), len(heights), Azr.numCircles]
srt = SphericalRadonTransformGPU(im_shape, data_shape, Ayx.tocuda(), Azr.tocuda())

pact = PACTOperator(srt, Azr.radii, c0=1.)

p0 = cp.zeros(im_shape, dtype=cp.float32)   # initial pressure
p = pact.fwd(p0)                            # pressure data, shape data_shape
q = pact.bwd(p)                             # adjoint, shape im_shape
t = pact.t                                  # time samples
```

`fwd` and `bwd` act on arrays of shape `im_shape` and `data_shape`. The PyLops interface (`pact @ x`, `pact.H @ y`, and the PyLops solvers) acts on flattened vectors. `g_to_p` and `g_to_p_adjoint` apply $\mathbf{D}$ and $\mathbf{D}^T$ alone, e.g., to SRT data computed separately.


# Examples

The example codes are in the `applications` folder. They add the parent folder to the Python path, so they run from `applications` also without installing `caSRT`:
```bash
cd applications
python pact_example_cupy.py
```

| Script | Backend | Description |
|---|---|---|
| `crt_example.py` | CPU | 2D CRT (`CircularRadonTransform`) of a 256 x 256 Shepp-Logan phantom, with 360 centers on a circle of radius `R = 2`. Computes the forward and adjoint transforms and an LSQR reconstruction (SciPy), and displays the true and reconstructed images and the error. |
| `crtzr_example.py` | CPU | CRT in the (z, r) half-plane (`CircularRadonTransform_ZR`) of a 128 x 256 Shepp-Logan phantom, with 512 centers on the z-axis. Computes the forward and adjoint transforms and an LSQR reconstruction (SciPy); saves the images to `crt_zr.png`. |
| `srt_example.py` | CPU | 3D SRT (`SphericalRadonTransform`) of a 128 x 256 x 256 Shepp-Logan phantom, with 360 angles x 128 heights. Runs an adjoint (inner product) test and an LSQR reconstruction (SciPy). |
| `srt_example_cupy.py` | GPU | 3D SRT on the GPU (`SphericalRadonTransformGPU`), same phantom with 360 angles x 256 heights. Runs an adjoint test and an LSQR reconstruction (PyLops, up to 10,000 iterations); saves slices of the true and reconstructed images and of the error to `3d_slice.png`. |
| `pact_example_cupy.py` | GPU | PACT operator (`PACTOperator`) for a 64 x 128 x 128 image, with 128 angles x 128 heights. Runs an adjoint test and validates the operator against the analytic pressure (N-shaped wave) of a uniform ball, reporting the errors of the SRT data, of the g-to-p step, and of the full operator; saves the plots of $g$ and $p$ for two transducers to `pact_ball.png`. Then reconstructs a 3D Shepp-Logan phantom from PACT data with 1% noise (50 LSQR iterations, PyLops); saves slices of the true and reconstructed images and of the error, the pressure data, and the error history to `pact_recon.png`. Runs in about 15 seconds. |

## Acknowledgement
This work is funded in part by the US National Institutes of Health (NIH) under award R01EB034261. 

