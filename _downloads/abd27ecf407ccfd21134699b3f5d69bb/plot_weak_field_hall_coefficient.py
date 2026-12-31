r"""
The Weak-Field Hall Coefficient and the Shape of the Fermi Line
===================================================================

In a weak magnetic field the Hall coefficient of a free-electron gas counts
the carriers, :math:`R_H = -1/ne`. In a crystal it follows from the Fermi
surface. Ong (1991) gave the answer in 2D as a picture: the Hall
conductivity is the area swept by the mean free path
:math:`\mathbf{v}\tau` when the wave vector goes around the Fermi line,

.. math::

    \sigma_{xy} \propto B\oint\left(\ell_x\,d\ell_y - \ell_y\,d\ell_x\right)\, .

The sign of the carriers is the sense in which :math:`\boldsymbol\ell`
turns. This example follows :math:`R_H`
(:func:`~tbkit.boltzmann.hall_coefficient`) across the whole band of the
square lattice: electrons at its bottom, holes at its top, and a change of
sign at half filling.
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import boltzmann, lattices
from tbkit.kspace import KSpace

ks = KSpace(lattices.square())
ks.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': -1.} for R in ((1, 0), (0, 1))])

# %%
# From electrons to holes
# ---------------------------
# The number of electrons per cell and spin is the fraction of the k-points
# below the Fermi energy.

mu = np.linspace(-3.8, 3.8, 39)
filling = (ks.mesh_bands(600).ravel()[:, None] < mu).mean(axis=0)
r_h = np.array([boltzmann.hall_coefficient(ks, m, nk=80) for m in mu])
print('R_H n at the bottom: {:.4f}; R_H n_h at the top: {:.4f}'.format(
    r_h[0] * filling[0], r_h[-1] * (1 - filling[-1])))
assert np.isclose(r_h[0] * filling[0], -1, rtol=1e-6, atol=0.02) and np.isclose(r_h[-1] * (1 - filling[-1]), 1, rtol=1e-6, atol=0.02)
assert np.allclose(r_h, -r_h[::-1], atol=1e-6)      # particle-hole symmetry
assert np.all(r_h[:19] < 0) and np.isclose(r_h[19], 0., atol=1e-8)  # one change of sign, at half filling

# %%
# Ong's area, drawn
# ---------------------
# The curve drawn by the velocity while the wave vector follows the Fermi
# line, and the area it encloses. With :math:`\tau = 1` and
# :math:`b` flux quanta per cell, :math:`\sigma^{(1)}_{xy} = 2\pi b\cdot
# 2\pi\,A/(2\pi)^2 = bA` in units of :math:`e^2/h`, with :math:`A` the
# signed area. The first-order conductivity
# :math:`\sigma^{(1)}_{xy} = -R_H\,b\,\sigma_{xx}^2` gives the same number.


def velocity_curve(level):
    '''The velocity along the Fermi line around Gamma, for level < 0.'''
    theta = np.linspace(0, 2 * np.pi, 721)
    direction = np.stack([np.cos(theta), np.sin(theta)])
    low, high = np.zeros(721), np.full(721, 1.)
    high = np.pi / np.max(np.abs(direction), axis=0)
    for _ in range(50):  # bisection along each ray
        mid = (low + high) / 2
        above = -2 * np.cos(mid * direction).sum(0) > level
        low, high = np.where(above, low, mid), np.where(above, mid, high)
    return 2 * np.sin(low * direction)


levels = (-3., -1.)
curves = [velocity_curve(level) for level in levels]
for level, (vx, vy) in zip(levels, curves):
    area = 0.5 * np.sum(vx[:-1] * np.diff(vy) - vy[:-1] * np.diff(vx))
    s_xx = boltzmann.transport_distribution(ks, level, nk=200)[0, 0]
    kubo = -boltzmann.hall_coefficient(ks, level, nk=200) * s_xx ** 2
    print('E_F = {}: area {:.4f}, from the Hall coefficient {:.4f}'.format(level, area, kubo))
    assert np.isclose(kubo, area, rtol=1e-6, atol=0.01 * abs(area))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
inner = (np.abs(mu) < 3.75)
axes[0].plot(filling[inner], r_h[inner], 'o', ms=4, label='square lattice')
n = np.linspace(0.02, 0.98, 200)
axes[0].plot(n, -1 / n, 'k--', lw=1, label=r'$-1/n$')
axes[0].plot(n, 1 / (1 - n), 'k:', lw=1, label=r'$+1/(1-n)$')
axes[0].axhline(0, color='0.7', lw=0.8)
axes[0].set_ylim(-20, 20)
axes[0].set_xlabel('electrons per cell and spin')
axes[0].set_ylabel(r'$R_H$ (cell area $/e$)')
axes[0].set_title('Hall coefficient')
axes[0].legend()
for level, (vx, vy) in zip(levels, curves):
    axes[1].fill(vx, vy, alpha=0.3)
    axes[1].plot(vx, vy, label=r'$E_F = {:g}$'.format(level))
axes[1].set_aspect('equal')
axes[1].set_xlabel(r'$v_x$')
axes[1].set_ylabel(r'$v_y$')
axes[1].set_title('Area swept by the velocity')
axes[1].legend()
fig.tight_layout()
plt.show()
