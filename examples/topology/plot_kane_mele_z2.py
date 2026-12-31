r"""
The Kane-Mele Z2 Invariant from Wannier-Centre Flow
=========================================================

Kane and Mele's quantum spin Hall insulator has zero Chern number -- its
two spins carry opposite ones -- yet it is topological: it carries a
:math:`\mathbb{Z}_2` invariant :math:`\nu`, protected by time reversal,
that survives even when spin-orbit terms mix the two spins.

The cleanest way to see :math:`\nu` is the flow of the hybrid Wannier
centres: take Wilson loops along :math:`\mathbf{b}_1` and move them along
:math:`\mathbf{b}_2` across half the Brillouin zone. Time reversal pairs
the centres at the two ends (Kramers pairs); in the topological phase the
pairs *swap partners* on the way, so any horizontal line is crossed an
odd number of times. :meth:`~tbkit.kspace.KSpace.z2_invariant` counts
those crossings (the largest-gap method of Soluyanov and Vanderbilt,
2011): :math:`\nu = 1` below the critical staggered mass
:math:`|M| = 3\sqrt3\lambda`, :math:`\nu = 0` above it -- with or without
Rashba coupling.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.orbital import OrbitalSystem
from tbkit.plot import Plot
from tbkit.system import System
from tbkit import models


lam = 0.06
M_c = 3 * np.sqrt(3) * lam


# %%
# The lattice
# -----------
# The Kane-Mele model lives on the honeycomb lattice: sublattices 'a' and
# 'b' in two colours, each site holding a spin-1/2 orbital, with the
# nearest-neighbour hopping (thick) and the spin-orbit hoppings
# :math:`\pm i\lambda\sigma_z` between second neighbours (thin, not to
# scale; their spin matrices are not drawn).

patch = lattices.honeycomb()
patch.get_lattice(n1=5, n2=4)
vis = System(patch)
vis.set_hopping([{'n': 1, 't': 1.}, {'n': 2, 't': 0.3}])
fig_lat = Plot(vis).lattice(plt_hop=True, ms=12, figsize=(5.5, 4.5))

# %%
# The flow: Kramers pairs swap partners
# ------------------------------------------

# sphinx_gallery_thumbnail_number = 2
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, M, title in [(axes[0], 0.1, 'topological'), (axes[1], 0.5, 'trivial')]:
    fracs, centres = models.kane_mele(lambda_so=lam, lambda_v=M).wannier_flow([0, 1], nk=60, nk_perp=41, k_range=(0., 0.5),
                                                                   positions=False)
    ax.plot(fracs, centres, 'o', color='b', ms=3)
    ax.set_title(r'$M = {:.2f}$: {}'.format(M, title))
    ax.set_xlabel(r'$k_2/|\mathbf{b}_2|$')
axes[0].set_ylabel('hybrid Wannier centres')
fig.set_layout_engine('tight')

# %%
# The invariant across the phase diagram
# -------------------------------------------

masses = np.array([0., 0.1, 0.2, 0.4, 0.5])
nu = [models.kane_mele(lambda_so=lam, lambda_v=M).z2_invariant([0, 1], nk=60, nk_perp=41) for M in masses]
print('M / M_c:', np.round(masses / M_c, 2), '-> nu =', nu)
assert nu == [int(M < M_c) for M in masses]

# Rashba coupling mixes the spins (S_z is no longer conserved, so the two
# spins no longer carry Chern numbers of their own), but nu does not change
nu_r = models.kane_mele(lambda_so=lam, lambda_v=0.1, lambda_r=0.05).z2_invariant([0, 1], nk=60, nk_perp=41)
assert nu_r == 1
print('With Rashba coupling: nu = {}.'.format(nu_r))
# and the total Chern number is zero throughout
assert np.isclose(models.kane_mele(lambda_so=lam, lambda_v=0.1, lambda_r=0.05).chern_number([0, 1], nk=20), 0., atol=1e-6)

# %%
# The same model in real space: a spinful flake
# ------------------------------------------------
# :class:`~tbkit.orbital.OrbitalSystem` builds the same Hamiltonian on a
# finite flake (Kane-Mele's :math:`\nu_{ij}` from the geometry of each
# second-neighbour path). Its spectrum equals that of the Bloch model cut
# to the same open parallelogram, and shows in-gap states on the edges in
# the topological phase.

flake = lattices.honeycomb()
flake.get_lattice(12, 12)
sys = OrbitalSystem(flake, spin=True)
sys.set_hopping([{'n': 1, 't': 1.}])
sys.set_spin_orbit(lam)
sys.set_onsite({'a': 0.1, 'b': -0.1})
sys.get_ham()
sys.get_eig(eigenvec=True)
assert np.allclose(sys.en, np.linalg.eigvalsh(models.kane_mele(lambda_so=lam, lambda_v=0.1).finite_ham((12, 12))))
bands = models.kane_mele(lambda_so=lam, lambda_v=0.1).mesh_bands(60)
bulk_gap = np.min(bands[:, 2] - bands[:, 1])
in_gap = np.abs(sys.en) < bulk_gap / 2
x, y = flake.coor['x'], flake.coor['y']
edge = (x - x.min() < 1.5) | (x.max() - x < 1.5) | (y - y.min() < 1.) | (y.max() - y < 1.)
weight_on_edge = sys.intensity[edge][:, in_gap].sum(axis=0)
print('{} in-gap states, {:.0%} of their weight on the edge sites ({:.0%} of the sites).'
          .format(in_gap.sum(), weight_on_edge.mean(), edge.mean()))
assert in_gap.sum() > 0 and weight_on_edge.mean() > 2 * edge.mean()
