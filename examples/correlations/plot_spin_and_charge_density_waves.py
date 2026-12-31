r"""
Spin- and Charge-Density Waves of the Extended Hubbard Model
================================================================================

A. W. Overhauser (1960, 1962) showed that, in the Hartree-Fock approximation,
the uniform paramagnet is never the ground state of an electron gas: a
modulation of the spin density of wave vector near :math:`2k_F`, a
*spin-density wave*, always lowers the energy. On a lattice whose Fermi
surface is nested, as in the square lattice at half filling, the same happens for any
repulsion :math:`U`, at the wave vector :math:`(\pi, \pi)`: a bulk
antiferromagnet. A repulsion :math:`V` between neighbours favours instead a
*charge-density wave* of the same period,

.. math::

    H = -t\sum_{\langle ij\rangle\sigma}c^\dagger_{i\sigma}c_{j\sigma}
    + U\sum_i n_{i\uparrow}n_{i\downarrow} + V\sum_{\langle ij\rangle}n_in_j\, .

Doubling the occupation of a site costs :math:`U`, and saves :math:`V` on each
of its four bonds: the two orders exchange at :math:`U = 4V`.
:func:`tbkit.meanfield.hartree_fock` solves the infinite crystal on a k-mesh,
in the two-site cell of these orders, and its result is a ``KSpace``. Exact
diagonalization of a cluster shows the same transition.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.kspace import KSpace
from tbkit.manybody import exact_diagonalization
from tbkit.meanfield import hartree_fock
from tbkit.moire import supercell, unfold
from tbkit.plot import Plot
from tbkit.system import System

square = KSpace(lattices.square())
square.set_hopping([{'n': 1, 't': -1.}])

# %%
# The magnetic cell
# -------------------
# Both orders alternate between the two sublattices: their cell has two
# sites, and the lattice vectors (1, 1) and (1, -1).

root2 = [[1, 1], [1, -1]]
cell = supercell(square.with_spin(), root2)

patch = lattices.square()
patch.get_lattice(n1=6, n2=6)
vis = System(patch)
vis.set_hopping([{'n': 1, 't': 1.}])
fig_lat = Plot(vis).lattice(plt_hop=True, ms=12, figsize=(5., 4.5))

# %%
# Any repulsion orders the spins
# --------------------------------
# For :math:`V = 0` the mean-field bands are
# :math:`\pm\sqrt{\varepsilon_\mathbf{k}^2 + \Delta^2}`, with
# :math:`\Delta = Um`, where the moment solves the gap equation
# :math:`1/U = \frac{1}{N_k}\sum_\mathbf{k}1/(2\sqrt{\varepsilon_\mathbf{k}^2 + \Delta^2})`.

neel = [(0., 0., 0.3), (0., 0., -0.3)]
eps = cell.mesh_bands(40).ravel()
for U in (1.5, 2., 4., 8.):
    res = hartree_fock(cell, 2, U=U, nk=40, magnetization=neel)
    delta = U * abs(res.magnetization[0, 2])
    assert delta > 0.05
    assert np.isclose(np.mean(0.5 / np.sqrt(eps ** 2 + delta ** 2)), 1 / U, rtol=1e-6)
    assert np.isclose(res.gap, 2 * delta, rtol=1e-6)
    print('U = {:3.1f}: moment {:.3f}, gap {:.3f}'.format(U, delta / U, res.gap))

# %%
# Spin against charge
# ---------------------
# Two starts give two self-consistent solutions, whose energies cross at
# :math:`V = U/4`. There they have the same gap.

U = 4.
Vs = np.linspace(0.7, 1.3, 13)
sdw = [hartree_fock(cell, 2, U=U, V=V, nk=20, magnetization=neel) for V in Vs]
cdw = [hartree_fock(cell, 2, U=U, V=V, nk=20, density=[1.5, 0.5]) for V in Vs]
e_sdw, e_cdw = (np.array([r.energy for r in branch]) for branch in (sdw, cdw))
mid = len(Vs) // 2
assert np.isclose(Vs[mid], U / 4)
assert np.isclose(e_sdw[mid], e_cdw[mid], rtol=1e-6) and np.isclose(sdw[mid].gap, cdw[mid].gap, rtol=1e-6)
assert np.all(e_sdw[:mid] < e_cdw[:mid]) and np.all(e_sdw[mid + 1:] > e_cdw[mid + 1:])
ground = [s if a < b else c for s, c, a, b in zip(sdw, cdw, e_sdw, e_cdw)]
moment = np.array([abs(r.magnetization[0, 2]) for r in ground])
charge = np.array([abs(r.density[0] - r.density[1]) / 2 for r in ground])

# %%
# Exact diagonalization of eight sites
# --------------------------------------
# On the torus of 2 x 2 cells the exact ground state breaks no symmetry: the
# order shows in the staggered correlations
# :math:`\langle(\sum_i(-1)^in_i)^2\rangle/N^2`. They jump at the same
# :math:`V`. The Hartree-Fock energy, on the same torus, is above the exact
# one, as a variational energy must be.

n = 2
ham = np.real(supercell(square, root2).finite_ham(n, periodic=True))
bonds = np.abs(ham) > 0
assert np.all(bonds.sum(axis=1) == 4)
sign = np.tile([1., -1.], n * n)
exact, corr = np.empty(len(Vs)), np.empty(len(Vs))
for i, V in enumerate(Vs):
    ed = exact_diagonalization(ham, 4, 4, U=U, V=V * bonds)
    exact[i] = ed.energies[0]
    corr[i] = sign @ ed.density_correlation() @ sign / len(ham) ** 2
    hf = min(hartree_fock(cell, 2, U=U, V=V, nk=n, magnetization=neel).energy,
             hartree_fock(cell, 2, U=U, V=V, nk=n, density=[1.5, 0.5]).energy)
    assert hf * n * n > exact[i]
assert corr[:mid].max() < 0.05 and corr[mid + 1:].min() > 0.6
print('exact staggered charge correlations: {:.3f} at V = {:.2f}, {:.3f} at V = {:.2f}'.format(
    corr[mid - 1], Vs[mid - 1], corr[mid + 1], Vs[mid + 1]))

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 4.))
ax0.plot(Vs / U, e_sdw - e_cdw[mid], 'C0', label='spin-density wave')
ax0.plot(Vs / U, e_cdw - e_cdw[mid], 'C3', label='charge-density wave')
ax0.set_ylabel('energy per cell $- E(U/4)$ (units of $t$)')
ax1.plot(Vs / U, moment, 'C0o-', ms=4, label=r'moment $|m|$')
ax1.plot(Vs / U, charge, 'C3o-', ms=4, label=r'charge order $|n_a - n_b|/2$')
ax1.plot(Vs / U, np.sqrt(corr), 'k--', label='charge order, exact (8 sites)')
ax1.set_ylabel('order')
for ax in (ax0, ax1):
    ax.axvline(0.25, color='0.7', lw=1, zorder=0)
    ax.set_xlabel('$V/U$')
    ax.legend(frameon=False, loc='upper left')
fig.suptitle('Extended Hubbard model at half filling, $U = 4t$')
fig.tight_layout()

# %%
# The bands of the antiferromagnet
# ----------------------------------
# The result is a ``KSpace`` of the same type as the model, here a supercell:
# :func:`tbkit.moire.unfold` shows its bands in the Brillouin zone of the
# square lattice, with the gap and the shadow bands of the order.

res = hartree_fock(cell, 2, U=3., nk=20, magnetization=neel)
nodes = np.array([(0., 0.), (np.pi, 0.), (np.pi, np.pi), (0., 0.)])
path = np.concatenate([np.linspace(a, b, 60, endpoint=False) for a, b in zip(nodes[:-1], nodes[1:])] + [nodes[-1:]])
# Cartesian to the coordinates of get_ham
en, weight = unfold(res.kspace, path @ np.linalg.inv(square.k_basis).T)
assert np.allclose(weight.sum(axis=1), 2.)
assert np.min(np.abs(en - res.e_fermi)) > res.gap / 2 - 0.05
dist = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
# sphinx_gallery_thumbnail_number = 2
fig, ax = plt.subplots(figsize=(5.5, 4.))
for band in range(en.shape[1]):
    ax.scatter(dist, en[:, band] - res.e_fermi, s=12 * weight[:, band], c='C0', lw=0)
ax.axhline(0., color='0.7', lw=1, zorder=0)
ax.set_xticks(dist[::60], [r'$\Gamma$', 'X', 'M', r'$\Gamma$'])
ax.set_xlim(dist[0], dist[-1])
ax.set_ylabel('$E - E_F$ (units of $t$)')
ax.set_title('Unfolded bands of the spin-density wave, $U = 3t$')
fig.tight_layout()
