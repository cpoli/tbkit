r"""
Friedel Oscillations and Quasiparticle Interference
===================================================

An impurity in a metal is surrounded by ripples. Friedel showed in 1952 that
the electrons screening it oscillate with half the Fermi wavelength, because
only the wave vectors up to :math:`2k_F` are available. The scanning
tunnelling microscope saw the same standing waves in the local density of
states of copper surfaces in 1993. Their Fourier transform, the
*quasiparticle interference* map, is large at the wave vectors
:math:`\mathbf{q}` that join two points of the contour of energy :math:`E`
with opposite velocities. For an inversion-symmetric band these are
:math:`\mathbf{q} = 2\mathbf{k}`: the map draws the contour, twice as large.

:func:`~tbkit.screening.impurity_ldos` solves the point impurity exactly with
the T-matrix, and
:func:`~tbkit.screening.quasiparticle_interference` takes the Fourier
transform.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.bridges import finite_system
from tbkit.kspace import KSpace
from tbkit.plot import Plot
from tbkit.screening import impurity_ldos, quasiparticle_interference


square = KSpace(lattices.square())
square.set_hopping([{'n': 1, 't': -1.}])

# %%
# The lattice
# -----------
# One orbital per cell of the square lattice, on a patch of
# :math:`5\times4` cells.

fig_lat = Plot(finite_system(square, (5, 4))).lattice(plt_hop=True, ms=12, figsize=(5.5, 4.5))

# %%
# The T-matrix against an impurity in a finite sample
# ---------------------------------------------------
# In a flake with open edges and a broadening large enough to hide them, the
# local density of states around an impurity in the middle must be that of the
# clean flake plus the change given by the T-matrix.

energy, strength, eta, n = -2.5, 2., 0.25, 41
flake = finite_system(square, (n, n))
flake.get_ham()
h_clean = flake.ham.toarray()
centre = np.argmin(np.hypot(flake.lat.coor['x'] - flake.lat.coor['x'].mean(),
                            flake.lat.coor['y'] - flake.lat.coor['y'].mean()))
h_impurity = h_clean.copy()
h_impurity[centre, centre] += strength


def ldos(ham):
    green = np.linalg.inv((energy + 1j * eta) * np.eye(len(ham)) - ham)
    return -np.diag(green).imag / np.pi


change = ldos(h_impurity) - ldos(h_clean)
infinite = impurity_ldos(square, energy, strength=strength, eta=eta, nk=128)[..., 0]
cells = np.round(np.stack([flake.lat.coor['x'] - flake.lat.coor['x'][centre],
                           flake.lat.coor['y'] - flake.lat.coor['y'][centre]])).astype(int)
near = np.hypot(*cells) < 6
error = np.max(np.abs(change[near] - infinite[cells[0][near], cells[1][near]]))
print('largest change {:.3f}, largest difference {:.1e}'.format(np.max(np.abs(change)), error))
assert error < 1e-3 * np.max(np.abs(change))

# %%
# The ripples
# -----------
# With a small broadening on a large mesh, the ripples along the *x* axis have
# the wave vector :math:`2k_x`, with :math:`-2\cos k_x - 2 = E`.

nk, eta = 256, 0.05
energies = np.array([-3., -2.5, -1.5])
delta = impurity_ldos(square, energies, strength=strength, eta=eta, nk=nk)
qpi = np.abs(quasiparticle_interference(square, delta))

q_axis = 2 * np.pi / nk * np.arange(nk)
k_x = np.arccos(-(energies + 2) / 2)
for e, k, line in zip(energies, k_x, qpi[:, :, 0]):
    window = (q_axis > 0.5) & (q_axis < 2 * np.pi - 0.5)
    peak = q_axis[window][np.argmax(line[window])]
    peak = min(peak, 2 * np.pi - peak)
    expected = min(2 * k, 2 * np.pi - 2 * k)
    print('E = {}: peak at q = {:.3f}, 2k = {:.3f}'.format(e, peak, expected))
    assert np.isclose(peak, expected, rtol=1e-6, atol=0.08)

# %%
# From the ripples to the contour
# -------------------------------
# The dashed lines are the contours :math:`E(\mathbf{q}/2) = E`, folded into
# the zone.

# sphinx_gallery_thumbnail_number = 2
fig, ax = plt.subplots(2, 3, figsize=(11, 7.2), layout='constrained')
half = 24
q_plot = np.fft.fftshift(np.fft.fftfreq(nk)) * 2 * np.pi
grid = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 401), np.linspace(-2 * np.pi, 2 * np.pi, 401), indexing='ij')
for i, e in enumerate(energies):
    real = np.fft.fftshift(delta[i, ..., 0])[nk // 2 - half:nk // 2 + half + 1, nk // 2 - half:nk // 2 + half + 1]
    top = np.max(np.abs(real)) / 8
    im = ax[0, i].imshow(real.T, origin='lower', extent=(-half - .5, half + .5) * 2, cmap='RdBu_r', vmin=-top, vmax=top)
    ax[0, i].set_title('$E = {}|t|$'.format(e))
    ax[0, i].set_xlabel('$x / a$')
    ax[0, i].set_ylabel('$y / a$')
    fig.colorbar(im, ax=ax[0, i], label=r'$\delta\rho$', shrink=0.8)
    im = ax[1, i].pcolormesh(q_plot / np.pi, q_plot / np.pi, np.fft.fftshift(qpi[i]).T, cmap='magma',
                             shading='nearest', vmin=0, vmax=np.percentile(qpi[i], 99.5), rasterized=True)
    for sx in (-2, 0, 2):
        for sy in (-2, 0, 2):
            ax[1, i].contour(grid[0] / np.pi + sx, grid[1] / np.pi + sy,
                             -2 * np.cos(grid[0] / 2) - 2 * np.cos(grid[1] / 2), levels=[e],
                             colors='c', linewidths=0.7, linestyles='--')
    ax[1, i].set_xlim(-1, 1)
    ax[1, i].set_ylim(-1, 1)
    ax[1, i].set_aspect('equal')
    ax[1, i].set_xlabel(r'$q_x / \pi$')
    ax[1, i].set_ylabel(r'$q_y / \pi$')
    fig.colorbar(im, ax=ax[1, i], label=r'$|\delta\rho(\mathbf{q})|$', shrink=0.8)
plt.show()
