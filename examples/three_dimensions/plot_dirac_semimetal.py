r"""
Dirac semimetals: graphene in three dimensions
==============================================

In a crystal with both time reversal and inversion, every band is doubly
degenerate, so two bands that touch at a point meet four states at once: a
Dirac point, two Weyl points of opposite chirality on top of each other.
Nothing topological keeps the two apart from annihilating, but a rotation
axis can: if the two bands have different angular momenta, they cannot mix
on the axis. Young et al. (2012) set out the symmetries that allow Dirac
semimetals. Wang et al. (2012) predicted one in Na\ :sub:`3`\ Bi, which Liu
et al. observed in 2014.

This example builds the minimal model on the cubic lattice, with two
orbitals :math:`\tau` and a spin :math:`s`,

.. math::

    H(\mathbf k) = \sin k_x\,\tau_xs_z + \sin k_y\,\tau_y
    + (\cos k_x + \cos k_y + \cos k_z - 2 - \cos k_0)\,\tau_z\, ,

whose Dirac points lie on the fourfold axis at :math:`(0, 0, \pm k_0)`. It
then breaks the symmetries one at a time.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.kspace import KSpace, PAULI
from tbkit.lattice import Lattice
from tbkit.topology import find_weyl_points

one, sx, sz = PAULI['0'], PAULI['x'], PAULI['z']
k0 = np.pi / 2


def dirac_semimetal(exchange=0., strain=0.):
    '''
    The model above. *exchange* adds a magnetization tau_z s_z, which breaks
    time reversal, and *strain* a term sin(kz) tau_x s_x, which keeps time
    reversal and inversion and breaks the fourfold rotation.
    '''
    site = (0., 0., 0.)
    ks = KSpace(Lattice(unit_cell=[{'tag': 's', 'r0': site}, {'tag': 'p', 'r0': site}],
                        prim_vec=[(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]), spin=True)
    mass = -(2 + np.cos(k0))
    ks.set_onsite({'s': mass * one + exchange * sz, 'p': -mass * one - exchange * sz})
    for R in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        ks.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': 0.5 * one}, {'i': 1, 'j': 1, 'R': R, 't': -0.5 * one}])
    for R, t in [((1, 0, 0), -0.5j * sz), ((0, 1, 0), -0.5 * one), ((0, 0, 1), -0.5j * strain * sx)]:
        opposite = tuple(-r for r in R)
        ks.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': t}, {'i': 0, 'j': 1, 'R': opposite, 't': -t}])
    return ks


# %%
# Four states at one point
# ------------------------
# The bands are doubly degenerate everywhere, four of them meet at
# :math:`(0, 0, \pm k_0)`, and they leave it linearly in every direction.

dirac = dirac_semimetal()
rng = np.random.default_rng(0)
random_k = dirac.get_bands(rng.uniform(-np.pi, np.pi, (50, 3)))
assert np.allclose(random_k[:, 0], random_k[:, 1]) and np.allclose(random_k[:, 2], random_k[:, 3])
node = np.array([0., 0., k0])
assert np.allclose(np.linalg.eigvalsh(dirac.get_ham(node)), 0.)
small = 1e-3
speeds = [np.linalg.eigvalsh(dirac.get_ham(node + small * np.eye(3)[a]))[-1] / small for a in range(3)]
print('velocities at the Dirac point:', np.round(speeds, 4))
assert np.allclose(speeds, 1., atol=1e-3)

# %%
# Two Weyl semimetals, one per spin
# ---------------------------------
# The planes of constant :math:`k_z` have a Chern number for each spin. The
# two are opposite between the Dirac points, and vanish beyond them.

spin_z = np.kron(np.eye(2), sz)
planes = np.linspace(-0.475, 0.475, 20)     # k_z / 2 pi
spin_chern = np.array([dirac.sector_chern_numbers(spin_z, [0, 1], nk=24, k_fixed=kz) for kz in planes])
between = np.abs(planes) < k0 / (2 * np.pi)
assert np.allclose(np.abs(spin_chern[between]), 1.) and np.allclose(spin_chern[~between], 0.)
assert np.allclose(spin_chern.sum(1), 0.)
print('spin-up Chern number: {:+.0f} between the Dirac points, 0 beyond'.format(spin_chern[between][0, 0]))

# %%
# Without time reversal: Weyl points
# ----------------------------------
# A magnetization moves the nodes of the two spins apart, to
# :math:`\cos k_z = \cos k_0 \mp b`. Each Dirac point becomes two Weyl points
# of opposite chirality.

b = 0.3
magnetic = dirac_semimetal(exchange=b)
weyl = find_weyl_points(magnetic, bands=[0, 1])
kz = np.sort((weyl.k[:, 2] + np.pi) % (2 * np.pi) - np.pi)
expected = np.sort(np.concatenate([s * np.arccos(np.cos(k0) + np.array([-b, b])) for s in (1, -1)]))
print('Weyl points at kz =', np.round(kz, 4), 'chiralities', weyl.chirality)
assert len(kz) == 4 and np.allclose(kz, expected, atol=1e-6)
assert sorted(np.round(weyl.chirality).astype(int)) == [-1, -1, 1, 1]

# %%
# Without the rotation: a gap
# ---------------------------
# A strain that breaks the fourfold axis mixes the two bands, and opens a gap
# :math:`2\lambda\sin k_0` although time reversal and inversion remain.

strain = 0.2
strained = dirac_semimetal(strain=strain)
levels = np.linalg.eigvalsh(strained.get_ham(node))
print('gap of the strained crystal: {:.3f}'.format(levels[2] - levels[1]))
assert np.isclose(levels[2] - levels[1], 2 * strain * np.sin(k0))
bands = strained.get_bands(rng.uniform(-np.pi, np.pi, (50, 3)))
assert np.allclose(bands[:, ::2], bands[:, 1::2])

line = np.zeros((401, 3))
line[:, 2] = np.linspace(-np.pi, np.pi, 401)
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
cases = [(dirac, 'Dirac semimetal'), (magnetic, 'Magnetized: Weyl points'), (strained, 'Strained: gapped')]
for ax, (model, title) in zip(axs, cases):
    ax.plot(line[:, 2] / np.pi, model.get_bands(line), 'b')
    ax.set_xlabel(r'$k_z / \pi$')
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(title)
for x, chi in zip(weyl.k[:, 2], weyl.chirality):
    axs[1].plot(((x + np.pi) % (2 * np.pi) - np.pi) / np.pi, 0, 'o', color='r' if chi > 0 else 'k')
axs[0].set_ylabel('energy')
axs[3].plot(2 * planes, spin_chern[:, 0], 'ro-', label='spin up')
axs[3].plot(2 * planes, spin_chern[:, 1], 'bo-', label='spin down')
axs[3].set_xlabel(r'$k_z / \pi$')
axs[3].set_title('Chern number of each plane')
axs[3].legend()
fig.tight_layout()
plt.show()
