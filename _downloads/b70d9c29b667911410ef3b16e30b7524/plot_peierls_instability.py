r'''
The Peierls Instability
=======================

A one-dimensional metal is unstable: moving every other atom closer to its
left neighbour opens a gap at the Fermi level, and the electrons always gain
more than the springs cost, however stiff they are. Peierls published the
argument in 1955; it became the starting point of polyacetylene and of the
charge-density-wave conductors.

:func:`~tbkit.meanfield.electron_lattice` relaxes the atoms of a chain whose
hoppings depend on the lengths of the bonds, :math:`t(1 - \beta s)`, against
springs :math:`K s^2/2`. At half filling:

1. the distortion is a dimerization, :math:`s = \pm\delta/\beta`, and the gap
   :math:`4t\delta` follows
   :math:`\frac{16t}{e}\,e^{-1/\lambda}`, with
   :math:`\lambda = 4t\beta^2/\pi K`: it is there for any coupling, but not at
   any order of perturbation theory;
2. the gap closes at a temperature :math:`T_c` with the ratio of the
   superconductors, :math:`E_g/k_BT_c = 3.53`;
3. a ring with an odd number of atoms cannot alternate its bonds all the way
   around. It makes a domain wall, a soliton of profile
   :math:`\tanh(x\delta/a)`, with one level in the middle of the gap.
'''

import matplotlib.pyplot as plt
import numpy as np

from tbkit import KSpace, electron_lattice
from tbkit.lattices import chain
from tbkit.moire import supercell

BETA = 1.
ks = KSpace(chain())
ks.set_hopping([{'n': 1, 't': -1.}])
pair = supercell(ks, [[2]]).with_spin()

##############################################################################
# The gap of the dimerized chain
# ------------------------------
#
# Two atoms per cell, two electrons per cell. The start is a small random
# displacement of the atoms.

springs = np.linspace(1.6, 3.6, 9)
inverse_coupling = np.pi * springs / (4 * BETA ** 2)
gaps = []
for K in springs:
    res = electron_lattice(pair, 2, BETA, K, nk=1500, seed=0)
    assert np.isclose(res.strains[0], -res.strains[1])
    # the gap is that of two alternating hoppings
    assert np.isclose(res.electrons.gap, 4 * BETA * abs(res.strains[0]), rtol=1e-3)
    gaps.append(res.electrons.gap)
gaps = np.array(gaps)
weak = 16 / np.e * np.exp(-inverse_coupling)
# the weak-coupling law, approached from above
assert np.all(np.diff(gaps / weak) < 0) and np.isclose(gaps[-1] / weak[-1], 1, rtol=1e-6, atol=0.02)

##############################################################################
# Melting
# -------
#
# At a finite temperature the free energy is minimized. The electrons excited
# across the gap weaken the distortion, which vanishes at :math:`T_c`.

K_melt = springs[-1]
gap_0 = gaps[-1]
t_c = gap_0 / 3.528
temperatures = t_c * np.array([0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.96, 1.02, 1.1])
melting = np.array([4 * BETA * abs(electron_lattice(pair, 2, BETA, K_melt, nk=400, temperature=T, seed=0).strains[0])
                    for T in temperatures])
assert np.all(np.diff(melting) < 1e-3 * gap_0)
assert melting[-3] > 0.2 * gap_0 and melting[-2] < 1e-2 * gap_0

##############################################################################
# A soliton
# ---------
#
# A ring of 121 atoms: the cell is the whole ring, with a single k-point. The
# alternation of the bond lengths, :math:`(-1)^n s_n`, changes sign once.

n_sites = 121
K_ring = 2.
ring = supercell(ks, [[n_sites]]).with_spin()
res = electron_lattice(ring, n_sites, BETA, K_ring, nk=1, seed=2)
strain = np.zeros(n_sites)
for bond in res.bonds:
    # the bond between the sites n and n + 1
    strain[bond['i'] if (bond['j'] - bond['i']) % n_sites == 1 else bond['j']] = bond['strain']

order = BETA * strain * (-1.) ** np.arange(n_sites)
wall = int(np.argmin(np.abs(order)))
bonds = np.arange(n_sites) - n_sites // 2
# around the ring from half-way on one side of the wall to the other; crossing
# the end of the ring, of odd length, flips the sign of the alternation
turns = (bonds + wall) // n_sites
order = order[(bonds + wall) % n_sites] * (-1.) ** turns
order *= np.sign(order[-1])
delta = order[-10:].mean()
centre = -np.interp(0., order[n_sites // 2 - 4:n_sites // 2 + 5], -bonds[n_sites // 2 - 4:n_sites // 2 + 5])
profile = delta * np.tanh((bonds - centre) * delta)
assert np.allclose(order, profile, rtol=1e-6, atol=0.1 * delta)

levels = np.sort(res.electrons.energies.ravel())
middle = np.abs(levels) < 0.25 * 4 * delta / 2
assert middle.sum() == 2                              # one level, spin up and down
assert np.allclose(levels[middle], 0., atol=1e-2 * delta)

# the state of the soliton sits on every other atom
states = np.linalg.eigh(res.kspace.finite_ham((1,), periodic=True)[::2, ::2])[1]
soliton = np.abs(states[:, n_sites // 2]) ** 2
sites = (np.arange(n_sites) + wall - n_sites // 2) % n_sites
soliton = soliton[sites]
assert soliton[abs(bonds) < 20].sum() > 0.95

fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
ax = axes[0]
ax.semilogy(inverse_coupling, gaps, 'o', label='electron_lattice')
ax.semilogy(inverse_coupling, weak, 'k-', lw=1, label=r'$(16t/e)\,e^{-1/\lambda}$')
ax.set(xlabel=r'$1/\lambda = \pi K/4t\beta^2$', ylabel='gap / t', title='Gap of the half-filled chain')
ax.legend()
ax = axes[1]
ax.plot(temperatures / t_c, melting / gap_0, 'o-')
ax.axvline(1., color='k', ls=':', lw=1)
ax.set(xlabel=r'$k_BT\,/\,(E_g/3.53)$', ylabel=r'gap / $E_g$', title='Melting of the distortion')
ax = axes[2]
ax.bar(bonds, soliton / soliton.max() * delta, color='C1', alpha=0.6, label='midgap state (scaled)')
ax.plot(bonds, order, 'C0o', ms=3, label=r'$(-1)^n\beta s_n$')
ax.plot(bonds, profile, 'k-', lw=1, label=r'$\delta\,\tanh(x\delta/a)$')
ax.set(xlabel='position from the domain wall', title=f'Soliton of a ring of {n_sites} atoms')
ax.legend(fontsize=8, loc='upper left')
plt.show()
