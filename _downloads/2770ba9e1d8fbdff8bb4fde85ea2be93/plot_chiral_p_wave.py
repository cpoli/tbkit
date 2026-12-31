r"""
Chiral p-wave superconductors
=============================

Electrons without spin can only pair in a state of odd angular momentum. In
two dimensions the pairing :math:`p_x + ip_y` gaps the whole Fermi surface
and gives every Cooper pair an angular momentum :math:`\hbar`. In 2000 Read
and Green showed that it has two phases. In one, the strong-pairing phase,
the pairs are bound molecules. In the other, the weak-pairing phase of BCS,
the superconductor is topological: a Majorana mode runs around its edge, and
every vortex binds a Majorana zero mode. Ivanov showed in 2001 that
exchanging such vortices does not give a phase but a rotation among
degenerate ground states: they are non-abelian anyons.

On the square lattice, with hopping :math:`-t` and the pairing on
nearest-neighbour bonds,

.. math::

    \xi_{\mathbf k} = -2t(\cos k_x + \cos k_y) - \mu\, ,\qquad
    \Delta_{\mathbf k}\propto \Delta(\sin k_x + i\sin k_y)\, ,

the gap closes at :math:`\mu = \pm4t` (the band edges) and at
:math:`\mu = 0`.
"""
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import tbkit.lattices as lattices
from tbkit.bdg import bdg_ham, bdg_kspace
from tbkit.kspace import KSpace
from tbkit.system import System

t, delta = 1., 0.5
metal = KSpace(lattices.square())
metal.set_hopping([{'i': 0, 'j': 0, 'R': (1, 0), 't': -t}, {'i': 0, 'j': 0, 'R': (0, 1), 't': -t}])


def chiral(mu):
    '''The p_x + i p_y superconductor at the chemical potential *mu*.'''
    return bdg_kspace(metal, [{'i': 0, 'j': 0, 'R': (1, 0), 'delta': delta},
                              {'i': 0, 'j': 0, 'R': (0, 1), 'delta': 1j * delta}], mu=mu)


# %%
# Weak and strong pairing
# -----------------------
# The Chern number of the occupied Bogoliubov band is the number of chiral
# Majorana modes at the edge. It vanishes when the chemical potential is
# outside the band, and jumps where the gap closes.

mus = np.array([-6., -5., -4.5, -3.5, -3., -2., -1., -0.5, 0.5, 1., 2., 3., 3.5, 4.5, 5., 6.])
chern = np.array([chiral(mu).chern_number(0, nk=40) for mu in mus])
print('Chern number:', dict(zip(mus.tolist(), np.round(chern).astype(int).tolist())))
weak = np.abs(mus) < 4
assert np.allclose(np.abs(chern[weak]), 1.) and np.allclose(chern[~weak], 0.)
assert np.allclose(chern[weak & (mus < 0)], -chern[weak & (mus > 0)][0])
for mu, k in [(-4., (0., 0.)), (0., (np.pi, 0.)), (4., (np.pi, np.pi))]:
    assert np.allclose(chiral(mu).get_bands([k]), 0.)

# %%
# The Majorana edge mode
# ----------------------
# One edge of a semi-infinite sample. In the weak-pairing phase a single mode
# crosses the gap, in one direction. The strong-pairing phase has none.

k_edge = np.zeros((121, 2))
k_edge[:, 0] = np.linspace(-np.pi, np.pi, 121)
energies = np.linspace(-1.5, 1.5, 151)
edge = {mu: chiral(mu).surface_spectral_function(k_edge, energies, direction=1, eta=0.02) for mu in (-3., -5.)}
in_gap = {mu: chiral(mu).surface_spectral_function([[0., 0.]], 0., direction=1, eta=0.02).item() for mu in edge}
print('edge weight at zero energy: {:.1f} (weak pairing), {:.3f} (strong pairing)'.format(in_gap[-3.], in_gap[-5.]))
assert in_gap[-3.] > 100 * in_gap[-5.]

# %%
# A Majorana mode in a vortex
# ---------------------------
# In a vortex the phase of the pairing turns by :math:`2\pi` around the core.
# On a finite disk, the edge mode of the weak-pairing phase has its levels at
# half-integer steps, and none at zero. A vortex shifts them to
# integer steps: one Majorana mode sits in the core and one at the edge, at an
# energy that dies out with the size of the disk.


def disk(radius, mu, vortex):
    '''A disk with or without a vortex at its centre: the sites, the lowest levels and states.'''
    lat = lattices.square()
    n = 2 * radius + 2
    lat.get_lattice(n, n)
    lat.coor['x'] -= (n - 1) / 2
    lat.coor['y'] -= (n - 1) / 2
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': -t}])
    sys.get_ham()
    x, y = lat.coor['x'], lat.coor['y']
    keep = np.flatnonzero(np.hypot(x, y) < radius)
    x, y = x[keep], y[keep]
    bonds = sp.triu(sys.ham[keep][:, keep], 1).tocoo()
    i, j = bonds.row, bonds.col
    # the pairing of a bond: its direction, times the phase of the vortex at its middle
    pair = delta * ((x[j] - x[i]) + 1j * (y[j] - y[i]))
    if vortex:
        middle = (x[i] + x[j]) / 2 + 1j * (y[i] + y[j]) / 2
        pair = pair * middle / np.abs(middle)
    pairing = sp.coo_matrix((pair, (i, j)), shape=(len(x), len(x))).tocsr()
    ham = bdg_ham(sys.ham[keep][:, keep], pairing - pairing.T, mu=mu)
    levels, states = eigsh(ham.tocsc(), k=10, sigma=1e-5, v0=np.ones(ham.shape[0]))
    order = np.argsort(np.abs(levels))
    return x, y, levels[order], states[:, order]


mu = -2.
x, y, plain, _ = disk(15, mu, vortex=False)
_, _, wound, states = disk(15, mu, vortex=True)
_, _, small, _ = disk(9, mu, vortex=True)
_, _, strong, _ = disk(15, -5., vortex=True)
print('lowest level: {:.4f} without vortex, {:.1e} with one (radius 15), {:.1e} (radius 9)'.format(
    abs(plain[0]), abs(wound[0]), abs(small[0])))
print('strong pairing, with a vortex: {:.3f}'.format(abs(strong[0])))
assert np.isclose(wound[0], 0., atol=1e-3) and abs(wound[2]) > 100 * abs(wound[0])
assert abs(plain[0]) > 100 * abs(wound[0]) and abs(wound[0]) < abs(small[0]) / 10
assert np.isclose(abs(plain[2]) / abs(plain[0]), 3., rtol=0.05)          # levels at 1/2, 3/2, ...
assert np.isclose(abs(wound[4]) / abs(wound[2]), 2., rtol=0.05)          # levels at 0, 1, 2, ...
assert abs(strong[0]) > 0.5

# the weight of the two zero-energy states, particles and holes together
weight = (np.abs(states[:, :2]) ** 2).sum(axis=1).reshape(2, -1).sum(axis=0) / 2
radius = np.hypot(x, y)
core, rim = weight[radius < 6].sum(), weight[radius > 9].sum()
print('zero-mode weight: {:.2f} in the core, {:.2f} at the edge'.format(core, rim))
assert np.isclose(core, 0.5, rtol=1e-6, atol=0.05) and np.isclose(rim, 0.5, rtol=1e-6, atol=0.05)

fig, axs = plt.subplots(2, 2, figsize=(10, 8.5))
ax = axs[0, 0]
fine = np.linspace(-6, 6, 121)
k_grid = metal.mesh_grid(40)[1]
gap = [np.abs(chiral(m).get_bands(k_grid)).min() for m in fine]
ax.plot(fine, gap, 'k', label='gap')
ax.plot(mus, chern, 'ro', label='Chern number')
ax.set_xlabel(r'$\mu/t$')
ax.set_title('Two topological phases, two trivial ones')
ax.legend()
ax = axs[0, 1]
mesh = ax.pcolormesh(k_edge[:, 0] / np.pi, energies, np.log10(np.reshape(edge[-3.], (121, 151)).T),
                     cmap='magma', shading='auto')
fig.colorbar(mesh, ax=ax, label='log10 of the edge spectral weight')
ax.set_xlabel(r'$k_x/\pi$')
ax.set_ylabel('$E/t$')
ax.set_title(r'Chiral Majorana mode of one edge, $\mu = -3t$')
ax = axs[1, 0]
for shift, levels in enumerate((plain, wound)):
    ax.plot(np.full(len(levels), shift), levels, '_', ms=60, mew=2)
ax.set_xticks([0, 1], ['no vortex', 'one vortex'])
ax.set_xlim(-0.6, 1.6)
ax.axhline(0, color='k', lw=0.5, ls=':')
ax.set_ylabel('$E/t$')
ax.set_title(r'Levels of a disk, $\mu = -2t$')
ax = axs[1, 1]
dots = ax.scatter(x, y, c=weight, cmap='viridis', s=28, marker='s')
fig.colorbar(dots, ax=ax, label='weight')
ax.set_aspect('equal')
ax.set_title('Zero modes: vortex core and edge')
fig.tight_layout()
plt.show()
