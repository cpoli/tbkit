'''
d-Wave Pairing on the Square Lattice
====================================

Electrons that attract each other on neighbouring sites rather than on the
same one can form pairs of several symmetries. On the square lattice the gap
of the bonds along *x* and *y* has either the same sign, extended *s* wave,

.. math::

    \\Delta(\\mathbf{k}) = 2\\Delta(\\cos k_x + \\cos k_y)\\, ,

or opposite signs, :math:`d_{x^2-y^2}` wave,

.. math::

    \\Delta(\\mathbf{k}) = 2\\Delta(\\cos k_x - \\cos k_y)\\, .

The filling decides. The extended *s* gap vanishes on the Fermi line of the
half-filled band, :math:`\\cos k_x + \\cos k_y = 0`, where the *d* gap is
largest, at the saddle points :math:`(\\pi, 0)` and :math:`(0, \\pi)`. At low
filling, near :math:`\\mathbf{k} = 0`, the opposite holds. *bdg.bond_gap*
solves the gap equation of each symmetry and compares their free energies.

The *d* gap keeps four nodes on the diagonals of the Brillouin zone. Around
them the quasiparticles are massless Dirac cones, with the Fermi velocity
:math:`v_F` across the Fermi line and :math:`v_\\Delta` along it, so the
density of states is linear, :math:`N(E) = 4|E|/(2\\pi v_F v_\\Delta)`,
instead of zero below the gap. This is the pairing of the cuprate
superconductors: a ring that crosses three grains of
:math:`\\mathrm{YBa_2Cu_3O_7}` of suitable orientations holds half a flux
quantum, the mark of the sign change (Tsuei *et al.*, 1994).
'''

###############################################################################
# Free energy against filling
# ---------------------------
import matplotlib.pyplot as plt
import numpy as np

from tbkit import KSpace, Lattice, dos
from tbkit.bdg import bond_gap

ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.), (0., 1.)]))
ks.set_hopping([{'n': 1, 't': -1.}])
V, T = 2., 0.01


def d_wave(x, y):
    return 0.3 * (x ** 2 - y ** 2)


fillings = np.array([0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.])
states = {name: [bond_gap(ks, V=V, n_electrons=n, mu=-2., nk=96, temperature=T, delta0=start, keep_shape=True)
                 for n in fillings] for name, start in (('extended s', 0.3), ('d', d_wave))}
f_s, f_d = (np.array([res.free_energy for res in states[name]]) for name in states)
gap_s, gap_d = (np.array([np.abs(res.delta).max() for res in states[name]]) for name in states)

assert np.all(f_s[fillings <= 0.3] < f_d[fillings <= 0.3])
assert np.all(f_d[fillings >= 0.6] < f_s[fillings >= 0.6])
assert np.all(gap_d[fillings <= 0.2] < 1e-6) and np.all(gap_s[fillings >= 0.6] < 1e-6)

###############################################################################
# Nodes and density of states
# ---------------------------
# At 0.9 electron per site the *d*-wave crystal is gapless, and its density of
# states follows the slope given by the two velocities at the nodes.
res = bond_gap(ks, V=V, n_electrons=0.9, mu=-0.3, nk=96, temperature=T, delta0=d_wave)
delta = abs(res.delta[0])
k_node = np.arccos(-res.mu / 4)
node = np.array([[k_node, k_node]])
assert np.allclose(res.kspace.get_bands(node), 0., atol=1e-7)

v_f = 2 * np.sqrt(2) * np.sin(k_node)
v_delta = delta * v_f
energies = np.linspace(0., 0.7, 141)
rho = dos.tetrahedron_dos(res.kspace.mesh_bands(800).reshape(800, 800, 2), energies)[1] / 800 ** 2
linear = 4 * energies / (2 * np.pi * v_f * v_delta)
low = (energies > 0.05) & (energies < 0.12)
assert np.allclose(rho[low], linear[low], rtol=0.05)

###############################################################################
# Figure
# ------
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
ax0.plot(fillings, 1e3 * (f_s - f_d), 'ko-')
ax0.axhline(0., color='0.6', lw=1)
ax0.set(xlabel='electrons per site', ylabel=r'$10^3\,(F_s - F_d)$', title='d wave wins near half filling')
k = np.linspace(-np.pi, np.pi, 241)
kx, ky = np.meshgrid(k, k)
quasi = np.abs(res.kspace.get_bands(np.column_stack([kx.ravel(), ky.ravel()]))).min(axis=1).reshape(kx.shape)
im = ax1.pcolormesh(kx, ky, quasi, cmap='viridis', shading='gouraud', rasterized=True)
ax1.contour(kx, ky, -2 * (np.cos(kx) + np.cos(ky)) - res.mu, [0.], colors='w', linewidths=1)
ax1.plot([k_node, -k_node, k_node, -k_node], [k_node, k_node, -k_node, -k_node], 'o', mfc='none', mec='r', ms=9)
ax1.set(xlabel='$k_x$', ylabel='$k_y$', title='Excitation energy, nodes in red', aspect='equal')
fig.colorbar(im, ax=ax1, label='$E$')
ax2.plot(energies, rho, 'k', label='d wave')
ax2.plot(energies[:50], linear[:50], 'r--', label=r'$4E/(2\pi v_Fv_\Delta)$')
ax2.set(xlabel='$E$', ylabel='density of states', title='Linear at the nodes', ylim=(0, 1.1 * rho.max()))
ax2.legend(frameon=False)
plt.show()
