r"""
The topological Anderson insulator
==================================

Disorder is expected to destroy a topological phase. In 2009 Li, Chu, Jain
and Shen found that it can also create one: adding random potentials to
an ordinary insulator, they saw a quantized conductance appear. Groth and
coworkers explained it the same year. On average, scattering by the disorder
shifts the mass of the electrons. If the clean insulator is close enough to
the transition, the shift inverts its bands. The effect was observed in 2018,
in cold atoms and in an array of optical waveguides.

The model here is the Chern insulator of Qi, Wu and Zhang,

.. math::

    H = \sin k_x\,\sigma_x + \sin k_y\,\sigma_y + (m + \cos k_x + \cos k_y)\,\sigma_z\, ,

which is trivial for :math:`m < -2`, plus a random potential on each site,
uniform in :math:`[-W/2, W/2]`. The disordered sample has no Bloch momentum,
so its Chern number is computed in real space, as the Bott index.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit import models
from tbkit.higher_order import flake_positions
from tbkit.topology import bott_index

rng = np.random.default_rng(0)


def bott(m, W, n, n_samples):
    '''Bott indices of *n_samples* disordered n x n tori at half filling.'''
    ks = models.qi_wu_zhang(m)
    ham = ks.finite_ham((n, n), periodic=True)
    where = flake_positions(ks, (n, n)), [n * np.array(a) for a in ks.lat.prim_vec]
    index = []
    for _ in range(n_samples):
        sample = ham + np.diag(np.repeat(rng.uniform(-W / 2, W / 2, n * n), 2))
        en = np.linalg.eigvalsh(sample)
        index.append(bott_index(sample, *where, e_fermi=(en[n * n - 1] + en[n * n]) / 2))
    assert np.allclose(index, np.round(index), atol=1e-6)
    return np.round(index)


# %%
# Disorder makes the insulator topological
# ----------------------------------------
# The clean crystal at :math:`m = -2.2` has a Chern number of zero. Weak
# disorder changes nothing. At intermediate disorder every sample has a Bott
# index of 1. Strong disorder localizes all the states, and the index falls
# back to zero.

m, n, n_samples = -2.2, 14, 12
clean = models.qi_wu_zhang(m).chern_number(0, nk=40)
strengths = np.array([0., 1., 2., 2.5, 3., 4., 5., 6., 7., 8., 9., 10., 12.])
mean_bott = np.array([bott(m, W, n, n_samples).mean() for W in strengths])
print('clean Chern number: {:.3f}'.format(abs(clean)))
print('mean Bott index:', dict(zip(strengths.tolist(), mean_bott.round(2).tolist())))
assert np.isclose(clean, 0., atol=1e-6)
assert np.all(mean_bott[strengths <= 2] == 0)
assert np.all(mean_bott[(strengths >= 3) & (strengths <= 4)] == 1)
assert np.all(np.abs(mean_bott[strengths >= 10]) < 0.1)

# %%
# Why: the disorder shifts the mass
# ---------------------------------
# In the self-consistent Born approximation, the average effect of the
# disorder at the middle of the gap is to replace :math:`m` by
#
# .. math::
#
#     \tilde m = m - \frac{W^2}{12}\int\frac{d^2k}{(2\pi)^2}\,
#     \frac{d_z}{d_x^2 + d_y^2 + d_z^2}\, ,\qquad d_z = \tilde m + \cos k_x + \cos k_y\, ,
#
# where :math:`W^2/12` is the variance of the potential. Below :math:`m = -2`
# the integral is negative, so disorder raises the mass, toward the
# topological side. The transition is where :math:`\tilde m = -2`.

k = 2 * np.pi * (np.arange(200) + 0.5) / 200
kx, ky = np.meshgrid(k, k)


def mass_integral(mass):
    dz = mass + np.cos(kx) + np.cos(ky)
    return (dz / (np.sin(kx) ** 2 + np.sin(ky) ** 2 + dz ** 2)).mean()


masses = np.linspace(-2.5, -2.0, 11)
onset = np.sqrt(12 * (-2 - masses) / -mass_integral(-2.))      # where the shifted mass is -2
predicted = np.interp(m, masses, onset)
measured = np.interp(0.5, mean_bott[:5], strengths[:5])
print('onset of the topological phase at m = {}: W = {:.2f} (samples), {:.2f} (Born)'.format(
    m, measured, predicted))
assert mass_integral(-2.) < 0
assert np.isclose(measured, predicted, rtol=1e-6, atol=0.4)

# %%
# The phase diagram
# -----------------
# The same count for every mass and disorder. The topological region bends into
# the side where the clean crystal is trivial, along the Born line.

grid_m = np.linspace(-2.5, -1.5, 12)       # avoids m = -2, where the clean gap closes
grid_W = np.linspace(0., 10., 11)
diagram = np.array([[bott(mass, W, 10, 4).mean() for mass in grid_m] for W in grid_W])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.plot(strengths, mean_bott, 'bo-')
ax.axvline(predicted, color='r', ls='--', label='Born approximation')
ax.set_xlabel('disorder strength $W$')
ax.set_ylabel('mean Bott index')
ax.set_title('$m = {}$: trivial when clean'.format(m))
ax.legend()
ax = axs[1]
mesh = ax.pcolormesh(grid_m, grid_W, diagram, cmap='Blues', vmin=0, vmax=1, shading='nearest')
ax.plot(masses, onset, 'r--', label='Born approximation')
ax.axvline(-2, color='k', lw=0.8, ls=':', label='clean transition')
ax.set_xlim(-2.55, -1.45)
ax.set_xlabel('mass $m$')
ax.set_ylabel('disorder strength $W$')
ax.set_title('Phase diagram')
ax.legend(loc='upper left')
fig.colorbar(mesh, ax=ax, label='mean Bott index')
fig.tight_layout()
plt.show()
