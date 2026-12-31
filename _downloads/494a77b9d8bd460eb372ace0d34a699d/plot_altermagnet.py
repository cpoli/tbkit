r"""
Altermagnets
============

Magnets with collinear moments were long sorted into two classes.
Ferromagnets have a net magnetization and spin-split bands. Antiferromagnets
have neither. Around 2019-2022 a third class was recognized: altermagnets
have no net magnetization, like an antiferromagnet, and spin-split bands,
like a ferromagnet, without any spin-orbit coupling. What matters is the
symmetry that relates the two opposite moments. In an antiferromagnet it is a
translation or an inversion, which forces the two spins to have the same
energies. In an altermagnet it is a rotation, so the splitting
changes sign when the crystal momentum is rotated.

This example takes a square lattice with two sites per cell, *a* and *b*,
repulsion :math:`U` on each site, and a second-neighbour hopping which is
:math:`t_2 + \delta` along :math:`x` and :math:`t_2 - \delta` along :math:`y`
for *a*, and the opposite for *b*. A rotation by 90 degrees exchanges the two
sublattices. The magnetic order is not imposed: it is found by a
self-consistent Hartree-Fock calculation.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.boltzmann import transport_distribution
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice
from tbkit.meanfield import hartree_fock

t, t2, U = 1., 0.3, 4.
lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0.5, 0.5)}],
              prim_vec=[(1., 0.), (0., 1.)])


def crystal(delta, order=None):
    '''The lattice, with an exchange field +-*order* on the two sites when it is given.'''
    ks = KSpace(lat)
    ks.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': -t} for R in [(0, 0), (-1, 0), (0, -1), (-1, -1)]]
                   + [{'i': 0, 'j': 0, 'R': (1, 0), 't': -t2 - delta},
                      {'i': 0, 'j': 0, 'R': (0, 1), 't': -t2 + delta},
                      {'i': 1, 'j': 1, 'R': (1, 0), 't': -t2 + delta},
                      {'i': 1, 'j': 1, 'R': (0, 1), 't': -t2 - delta}])
    if order is not None:
        ks.set_onsite({'a': order, 'b': -order})
    return ks


# %%
# Magnetic order without magnetization
# ------------------------------------
# Two electrons per cell. The calculation starts from a small staggered moment
# and converges to a large one. The total moment is zero.

delta = 0.2
solution = hartree_fock(crystal(delta).with_spin(), n_electrons=2, U=U, nk=24,
                        magnetization=[[0, 0, 0.1], [0, 0, -0.1]])
moments = solution.magnetization[:, 2]
print('moments: a {:+.3f}, b {:+.3f}'.format(*moments))
assert moments[0] > 0.2 and np.isclose(moments.sum(), 0., atol=1e-6)

# %%
# Spin-split bands
# ----------------
# Spin is conserved, so the solution is two independent crystals, one per
# spin, with opposite exchange fields :math:`\mp Um`. At half filling the
# uniform part of the interaction only shifts the energies.

field = U * moments[0]
up, down = crystal(delta, -field), crystal(delta, field)
k_grid = up.mesh_grid(24)[1]
both = np.sort(np.hstack([up.get_bands(k_grid), down.get_bands(k_grid)]), axis=1)
shift = solution.kspace.get_bands(k_grid) - both
assert np.allclose(shift, np.mean(shift), rtol=1e-6, atol=1e-5)

rotated = k_grid[:, ::-1] * [-1, 1]             # (kx, ky) -> (-ky, kx)
split = up.get_bands(k_grid) - down.get_bands(k_grid)
print('largest spin splitting: {:.2f} t'.format(np.abs(split).max()))
assert np.abs(split).max() > 0.5
assert np.allclose(up.get_bands(rotated), down.get_bands(k_grid))       # a rotation exchanges the spins
assert np.allclose(up.get_bands(-k_grid), up.get_bands(k_grid))         # even in k: not a spin-orbit splitting
line = np.linspace(-np.pi, np.pi, 41)
for diagonal in (np.c_[line, line], np.c_[line, -line]):                # no splitting on the diagonals
    assert np.allclose(up.get_bands(diagonal), down.get_bands(diagonal))

# with the same hoppings on a and b, a plain antiferromagnet: no splitting
assert np.allclose(crystal(0., -field).get_bands(k_grid), crystal(0., field).get_bands(k_grid))

# %%
# A spin current without a net moment
# -----------------------------------
# Doped with a few holes, the crystal conducts. Along :math:`x` one spin
# carries more current than the other, and along :math:`y` it is the reverse:
# a charge current along an axis is spin-polarized.

e_fermi = up.get_bands(k_grid)[:, 0].max() - 0.3
sigma_up = transport_distribution(up, e_fermi, nk=120)
sigma_down = transport_distribution(down, e_fermi, nk=120)
polarization = (sigma_up - sigma_down) / (sigma_up[0, 0] + sigma_down[0, 0])
print('spin polarization of the current: {:+.2f} along x, {:+.2f} along y'.format(
    polarization[0, 0], polarization[1, 1]))
assert abs(polarization[0, 0]) > 0.1
assert np.isclose(sigma_up[0, 0], sigma_down[1, 1], rtol=1e-3)
assert np.isclose(sigma_up[1, 1], sigma_down[0, 0], rtol=1e-3)

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
ax = axs[0]
corners = np.array([[0, 0], [np.pi, 0], [np.pi, np.pi], [0, 0], [0, np.pi]])
path = np.vstack([np.linspace(a, b, 60) for a, b in zip(corners[:-1], corners[1:])])
steps = np.arange(len(path))
ax.plot(steps, up.get_bands(path), 'r')
ax.plot(steps, down.get_bands(path), 'b--')
ax.plot([], [], 'r', label='spin up')
ax.plot([], [], 'b--', label='spin down')
ax.set_xticks([0, 60, 120, 180, 239], [r'$\Gamma$', 'X', 'M', r'$\Gamma$', 'Y'])
ax.set_ylabel('$E/t$')
ax.set_title('Bands')
ax.legend()
axis = np.linspace(-np.pi, np.pi, 101)
kx, ky = np.meshgrid(axis, axis)
square = np.c_[kx.ravel(), ky.ravel()]
top_up, top_down = (ks.get_bands(square)[:, 0].reshape(kx.shape) for ks in (up, down))
ax = axs[1]
limit = np.abs(top_up - top_down).max()
mesh = ax.pcolormesh(axis, axis, top_up - top_down, cmap='RdBu_r', vmin=-limit, vmax=limit, shading='auto')
fig.colorbar(mesh, ax=ax, label=r'$E_\uparrow - E_\downarrow$')
ax.set_title('Splitting of the lower band')
ax = axs[2]
ax.contour(axis, axis, top_up, [e_fermi], colors='r', linestyles='-')
ax.contour(axis, axis, top_down, [e_fermi], colors='b', linestyles='--')
ax.set_title('Fermi lines of the doped crystal')
for ax in axs[1:]:
    ax.set_aspect('equal')
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
fig.tight_layout()
plt.show()
