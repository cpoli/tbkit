r"""
Nodal-line semimetals and their drumhead surface states
=======================================================

Two bands of a three-dimensional crystal can touch along a closed line
instead of at points. Burkov, Hook and Balents described these nodal-line
semimetals in 2011, and Bian et al. observed nodal rings in
PbTaSe\ :sub:`2` in 2016. A symmetry has to forbid one of the three Pauli
matrices. In the minimal model on the cubic lattice,

.. math::

    H(\mathbf k) = (\cos k_x + \cos k_y + \cos k_z - m)\,\tau_z + \sin k_z\,\tau_y\, ,

it is the product of inversion and time reversal, :math:`\tau_zK`, that
forbids :math:`\tau_x`. The bands touch where both terms vanish: on the ring
:math:`\cos k_x + \cos k_y = m - 1` of the plane :math:`k_z = 0`.

Seen along :math:`z`, each :math:`(k_x, k_y)` is an SSH chain: topological
inside the ring, trivial outside. The end states of these chains cover the
inside of the ring on the surface, like the skin of a drum.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.kspace import KSpace
from tbkit.lattice import Lattice

m = 2.2


def nodal_line(mass_x=0.):
    '''The model above, with a term *mass_x* tau_x that breaks its symmetry.'''
    site = (0., 0., 0.)
    ks = KSpace(Lattice(unit_cell=[{'tag': 's', 'r0': site}, {'tag': 'p', 'r0': site}],
                        prim_vec=[(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]))
    ks.set_onsite({'s': -m, 'p': m})
    for R in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        ks.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': 0.5}, {'i': 1, 'j': 1, 'R': R, 't': -0.5}])
    ks.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0, 1), 't': -0.5}, {'i': 0, 'j': 1, 'R': (0, 0, -1), 't': 0.5}])
    if mass_x:
        ks.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0, 0), 't': mass_x}])
    return ks


semimetal, massive = nodal_line(), nodal_line(mass_x=0.2)

# %%
# The ring
# --------
# The gap closes all along the ring, and nowhere else. The symmetry-breaking
# term opens it everywhere.

kx = np.linspace(-np.arccos(m - 2), np.arccos(m - 2), 41)
ring = np.stack([kx, np.arccos(np.clip(m - 1 - np.cos(kx), -1, 1)), np.zeros_like(kx)], axis=1)
gap, massive_gap = (np.diff(ks.get_bands(ring), axis=1).max() for ks in (semimetal, massive))
print('largest gap on the ring: {:.1e}, without the symmetry {:.2f}'.format(gap, massive_gap))
assert gap < 1e-7 and np.isclose(massive_gap, 0.4)
away = np.random.default_rng(0).uniform(-np.pi, np.pi, (2000, 3))
assert np.diff(semimetal.get_bands(away), axis=1).min() > 0
assert np.diff(massive.get_bands(away), axis=1).min() >= 0.4 - 1e-9

# %%
# A Berry phase of pi
# -------------------
# A loop that links the ring picks up a Berry phase :math:`\pi`, and any other
# loop 0. The lines along :math:`k_z` close across the Brillouin zone: their
# phase is :math:`\pi` inside the ring and 0 outside.

n = 24
frac = (np.arange(n) + 0.5) / n - 0.5
qx, qy = np.meshgrid(2 * np.pi * frac, 2 * np.pi * frac, indexing='ij')
inside = np.cos(qx) + np.cos(qy) > m - 1
phase = np.array([[semimetal.berry_phase(0, nk=60, direction=2, k_perp=(a, b)) for b in frac] for a in frac])
quantized = np.abs(np.exp(1j * phase) - np.where(inside, -1, 1)).max()
print('Berry phase: pi inside the ring, 0 outside, to {:.1e}'.format(quantized))
assert quantized < 1e-6

# %%
# The drumhead
# ------------
# The spectral function of the surface at zero energy, from
# :meth:`~tbkit.kspace.KSpace.surface_spectral_function`: a flat band fills
# the inside of the ring.

k_surface = np.stack([qx.ravel(), qy.ravel(), np.zeros(n * n)], axis=1)
drum = semimetal.surface_spectral_function(k_surface, 0., direction=2, eta=0.01).reshape(n, n)
print('surface weight at zero energy: at least {:.1f} inside, at most {:.2f} outside'.format(
    drum[inside].min(), drum[~inside].max()))
assert drum[inside].min() > 5 * drum[~inside].max()

cut = np.zeros((121, 3))
cut[:, 0] = np.linspace(-np.pi, np.pi, 121)
energies = np.linspace(-1.5, 1.5, 151)
spectrum = semimetal.surface_spectral_function(cut, energies, direction=2, eta=0.02).reshape(121, 151)

fig = plt.figure(figsize=(13, 4))
ax = fig.add_subplot(131, projection='3d')
for s in (1, -1):
    ax.plot(ring[:, 0], s * ring[:, 1], 0, 'r')
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(-np.pi, np.pi)
ax.set_zlim(-np.pi, np.pi)
ax.set_xlabel('$k_x$')
ax.set_ylabel('$k_y$')
ax.set_zlabel('$k_z$')
ax.set_title('The nodal ring')
ax = fig.add_subplot(132)
image = ax.pcolormesh(qx, qy, np.log10(drum), cmap='magma', shading='nearest')
for s in (1, -1):
    ax.plot(ring[:, 0], s * ring[:, 1], 'c--')
ax.set_aspect('equal')
ax.set_xlabel('$k_x$')
ax.set_ylabel('$k_y$')
ax.set_title('Surface weight at zero energy (log)')
fig.colorbar(image, ax=ax)
ax = fig.add_subplot(133)
ax.pcolormesh(cut[:, 0], energies, np.log10(spectrum.T), cmap='magma', shading='nearest')
ax.set_xlabel('$k_x$ (at $k_y = 0$)')
ax.set_ylabel('energy')
ax.set_title('Surface spectral function')
fig.tight_layout()
plt.show()
