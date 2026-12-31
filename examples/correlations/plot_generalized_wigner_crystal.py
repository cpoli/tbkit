r"""
Generalized Wigner Crystals of a Moire Lattice
================================================================================

E. Wigner (1934) predicted that electrons repelling each other strongly
enough crystallize. In a moire superlattice their kinetic energy is small and
the sites are given: at a filling of one electron for three sites, the
Coulomb repulsion places them on every third site, a :math:`\sqrt3\times\sqrt3`
crystal, and the material is an insulator although its band is partly filled.
Such *generalized Wigner crystals* were observed in
WSe\ :sub:`2`/WS\ :sub:`2` at the fillings 1/3 and 2/3 by E. C. Regan et al. (2020), and
Y. Xu et al. (2020) found nearly two dozen insulating fractions.

The model is a triangular lattice with a hopping :math:`t` and the
Coulomb interaction screened by two metallic gates, for
spin-polarized electrons (the charge order does not need the spin):
:func:`tbkit.meanfield.screened_coulomb` lists it, and
:func:`tbkit.meanfield.hartree_fock` solves the crystal, with the Hartree and
the Fock term of every bond.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.kspace import KSpace, high_symmetry_path
from tbkit.manybody import exact_diagonalization
from tbkit.meanfield import hartree_fock, screened_coulomb
from tbkit.moire import supercell
from tbkit.plot import Plot
from tbkit.system import System

tri = KSpace(lattices.triangular())
tri.set_hopping([{'n': 1, 't': -1.}])

# %%
# The moire lattice
# -------------------
# One site per moire cell (the lattice constant, about 8 nm, is the unit of
# length). The crystal needs a cell of three sites.

patch = lattices.triangular()
patch.get_lattice(n1=6, n2=6)
vis = System(patch)
vis.set_hopping([{'n': 1, 't': 1.}])
fig_lat = Plot(vis).lattice(plt_hop=True, ms=12, figsize=(5.5, 4.5))

cell = supercell(tri, [[1, 1], [-1, 2]])
assert cell.n_sites == 3

# %%
# The gated Coulomb interaction
# -------------------------------
# Gates three lattice constants apart, and the shells of neighbours up to
# 4.6 lattice constants, where the interaction is a hundredth of the first.

GATES, R_MAX = 3., 4.6
unit = screened_coulomb(cell.lat, 1., GATES, R_MAX, screening='gates')
shells = np.unique(np.round([v['t'] for v in unit], 10))[::-1]
V1 = shells[0]
assert shells[-1] < 0.02 * V1
print('{} pairs per cell, {} shells: V/V1 = {}'.format(len(unit), len(shells), np.round(shells / V1, 3)))


def solve(ratio, n_electrons):
    """Hartree-Fock at V1 = ratio * t, starting from the crystal."""
    V = [{**v, 't': v['t'] * ratio / V1} for v in unit]
    return hartree_fock(cell, n_electrons, V=V, nk=24, density=[1., 0., 0.] if n_electrons == 1 else [0., 1., 1.])


# %%
# From the metal to the crystal
# -------------------------------
# A weak interaction leaves a uniform metal, even from the start of a crystal:
# without nesting, the order needs a finite interaction. At large
# :math:`V_1/t` the gap grows linearly: an electron-hole excitation costs an
# electrostatic energy.

ratios = np.arange(1., 15.1, 1.)
third = [solve(r, 1) for r in ratios]
two_thirds = [solve(r, 2) for r in ratios]
gaps = np.array([[r.gap for r in branch] for branch in (third, two_thirds)])
assert np.all(gaps[:, 0] < 1e-6) and np.all(gaps[:, -1] > 5.)
assert np.allclose(third[0].density, 1 / 3, atol=1e-5)
strong = third[-1]
assert strong.density[0] > 0.8 and np.allclose(strong.density[1:], strong.density[1])
assert np.isclose(strong.density.sum(), 1, rtol=1e-6) and np.isclose(two_thirds[-1].density.sum(), 2, rtol=1e-6)

# %%
# Exact diagonalization
# -----------------------
# Four electrons on the twelve sites of a torus of 2 x 2 cells. The weight of
# the crystal in the charge correlations at its wave vector,
# :math:`\langle|\sum_ie^{i\mathbf{K}\cdot\mathbf{r}_i}n_i|^2\rangle/N_e^2`,
# is 1 for the perfect crystal. The Hartree-Fock energy, on the same torus, is
# above the exact one and gets closer to it as the electrons localize.

n, n_e = 2, 4
ham = np.real(cell.finite_ham(n, periodic=True))
at = np.arange(n * n).reshape(n, n)
coulomb = np.zeros((len(ham),) * 2)
for v in unit:
    for c1 in range(n):
        for c2 in range(n):
            a = 3 * at[c1, c2] + v['i']
            b = 3 * at[(c1 + v['R'][0]) % n, (c2 + v['R'][1]) % n] + v['j']
            coulomb[a, b] += v['t'] / V1
            coulomb[b, a] += v['t'] / V1
wave = np.exp(2j * np.pi * np.tile(np.arange(3), n * n) / 3)
# an electron does not repel its own images (Hartree and Fock terms cancel)
np.fill_diagonal(coulomb, 0.)
crystal, error = [], []
for ratio in ratios:
    ed = exact_diagonalization(ham, n_e, V=ratio * coulomb)
    crystal.append(np.real(wave.conj() @ ed.density_correlation() @ wave) / n_e ** 2)
    hf = hartree_fock(cell, 1, V=[{**v, 't': v['t'] * ratio / V1} for v in unit], nk=n, density=[1., 0., 0.])
    error.append(hf.energy * n * n - ed.energies[0])
crystal, error = np.array(crystal), np.array(error)
print('exact weight of the crystal: {:.2f} at V1 = {:.0f} t, {:.2f} at V1 = {:.0f} t'.format(
    crystal[0], ratios[0], crystal[-1], ratios[-1]))
print('E(HF) - E(exact):', np.round(error, 3))
assert np.all(error > 0) and np.all(np.diff(crystal) > 0)
assert crystal[-1] > 0.85 and error[-1] < 0.2 * error.max()

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 4.))
ax0.plot(ratios, gaps[0], 'C0o-', ms=4, label='filling 1/3')
ax0.plot(ratios, gaps[1], 'C3s-', ms=4, label='filling 2/3')
ax0.set_ylabel('gap (units of $t$)')
ax0.legend(frameon=False)
order = [r.density[0] - r.density[1] for r in third]
ax1.plot(ratios, np.square(order), 'C0o-', ms=4, label='Hartree-Fock')
ax1.plot(ratios, crystal, 'k--', label='exact, 12 sites')
ax1.set_ylabel('weight of the crystal at filling 1/3')
ax1.set_ylim(0, 1)
ax1.legend(frameon=False)
for ax in (ax0, ax1):
    ax.set_xlabel('$V_1/t$')
fig.tight_layout()

# %%
# The two crystals
# ------------------
# At 1/3 the electrons form a triangular lattice, at 2/3 the empty sites do
# (the electrons are left with a honeycomb lattice). The bands of the first
# crystal: the *kspace* of the result.

grid = np.array([(a, b) for a in range(-5, 6) for b in range(-5, 6)]) @ np.array(cell.lat.prim_vec)
sites = np.array([s['r0'] for s in cell.lat.unit_cell])
fig, axes = plt.subplots(1, 3, figsize=(12., 3.8), layout='constrained')
for ax, res, title in zip(axes, (strong, two_thirds[-1]), ('1/3', '2/3')):
    pos = (grid[:, None] + sites).reshape(-1, 2)
    dots = ax.scatter(pos[:, 0], pos[:, 1], c=np.tile(res.density, len(grid)), s=230, cmap='Blues',
                      vmin=0., vmax=1., edgecolors='0.6', lw=0.8)
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('filling ' + title)
fig.colorbar(dots, ax=list(axes[:2]), label='density', shrink=0.8)
points, labels = high_symmetry_path(cell.lat)
dist, en = strong.kspace.k_path(points, 40)
axes[2].plot(dist, en - strong.e_fermi, 'k', lw=1.2)
axes[2].axhline(0., color='C3', ls='--', lw=1.)
ticks = dist[np.linspace(0, len(dist) - 1, len(labels)).astype(int)]
axes[2].set_xticks(ticks, labels)
axes[2].set_xlim(dist[0], dist[-1])
axes[2].set_ylabel('$E-E_F$ (units of $t$)')
axes[2].set_title('bands, filling 1/3')
# sphinx_gallery_thumbnail_number = 3
