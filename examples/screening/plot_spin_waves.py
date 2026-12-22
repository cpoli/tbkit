r"""
Spin waves of an antiferromagnet
================================

Turning all the moments of an antiferromagnet together costs no energy, so
a slow twist costs little: the low excitations of the ordered state are
waves of the moments. They are poles of the transverse spin response of the
electrons, computed around the mean-field order
(:func:`tbkit.screening.spin_susceptibility`).

At half filling and strong repulsion the electrons are localized, and the
moments follow the Heisenberg model with the exchange :math:`J = 4t^2/U`. On
the honeycomb lattice its linear spin waves have the energy

.. math::

    \omega(\mathbf q) = \tfrac32 J\sqrt{1 - |\gamma(\mathbf q)|^2}\, ,\qquad
    \gamma(\mathbf q) = \tfrac13\sum_{n=1}^3 e^{i\mathbf q\cdot\mathbf d_n}\, .
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.kspace import high_symmetry_path
from tbkit.meanfield import hartree_fock
from tbkit.models import haldane
from tbkit.screening import spin_susceptibility

######################################################################
# The ordered state
# -----------------
#
# The two sublattices of the honeycomb lattice carry opposite moments.

nk = 18
graphene = haldane(t2=0.).with_spin()
points, labels = high_symmetry_path(graphene.lat)
q_path = np.concatenate([np.linspace(p, q, 8, endpoint=False) for p, q in zip(points, points[1:])])
q_path = q_path[1:]  # the pole at q = 0 sits at zero frequency


def antiferromagnet(U):
    '''The mean field of the half-filled honeycomb lattice, two electrons per cell.'''
    res = hartree_fock(graphene, 2., U, nk=nk, tol=1e-10,
                       magnetization=[[0., 0., 0.4], [0., 0., -0.4]])
    moments = res.magnetization[:, 2]
    assert np.isclose(moments[0], -moments[1]) and abs(moments[0]) > 0.3
    return res


def transverse(res, U, q, omega, eta):
    '''The response <s+; s-> of the first sublattice, and of the staggered pair.'''
    chi = spin_susceptibility(res.kspace, q, omega, U, res.e_fermi, eta=eta, nk=nk)
    x, y = [1, 5], [2, 6]
    block = lambda a, b: chi[..., np.ix_(a, b)[0], np.ix_(a, b)[1]]
    return block(x, x) + block(y, y) + 1j * (block(y, x) - block(x, y))


def heisenberg(q, U):
    '''Linear spin waves of the Heisenberg model with J = 4 t^2 / U.'''
    pos = graphene.orbital_positions()[::2]
    a1, a2 = (np.array(v)[:2] for v in graphene.lat.prim_vec)
    cells = [m * a1 + n * a2 for m in (-1, 0, 1) for n in (-1, 0, 1)]
    bonds = np.array([pos[1] - pos[0] + cell for cell in cells])
    length = np.linalg.norm(bonds, axis=1)
    bonds = bonds[np.isclose(length, length.min())]
    assert len(bonds) == 3
    gamma = np.exp(1j * np.atleast_2d(q) @ bonds.T).mean(1)
    return 6. / U * np.sqrt(np.maximum(1 - np.abs(gamma) ** 2, 0.))


######################################################################
# The poles of the response
# -------------------------
#
# The peak of the spectral weight at each wave vector is the energy of the
# spin wave there, far below the gap of the electrons (about :math:`U`).

waves, maps = {}, {}
for U in (8., 16.):
    state = antiferromagnet(U)
    omega = np.linspace(0.002, 1.15, 460) * 6 / U
    chi = transverse(state, U, q_path, omega, eta=0.008 * 6 / U)
    weight = -np.trace(chi, axis1=-2, axis2=-1).imag
    waves[U] = omega[weight.argmax(1)]
    maps[U] = omega, weight
    ratio = waves[U].max() / (6 / U)
    print('U = {:.0f} t: top of the spin waves at {:.3f} of the Heisenberg 3 J / 2'.format(U, ratio))

######################################################################
# The energies approach those of the Heisenberg model as *U* grows, with
# corrections of order :math:`(t/U)^2`.

error = {U: np.abs(waves[U] / heisenberg(q_path, U) - 1).max() for U in waves}
print('largest deviation: {:.3f} at U = 8 t, {:.3f} at U = 16 t'.format(error[8.], error[16.]))
assert error[16.] < 0.08 and error[16.] < 0.5 * error[8.]

fig, axs = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
x = np.arange(1, len(q_path) + 1)
for ax, U in zip(axs, waves):
    omega, weight = maps[U]
    ax.pcolormesh(x, omega * U / 4, np.log10(np.maximum(weight, 1e-3)).T, cmap='magma', shading='nearest')
    ax.plot(x, heisenberg(q_path, U) * U / 4, 'c--', lw=1, label='Heisenberg, $J = 4t^2/U$')
    ax.set_title('U = {:.0f} t'.format(U))
    ax.set_xticks(np.linspace(0, len(q_path) + 1, len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel('q')
axs[0].set_ylabel(r'$\omega / J$')
axs[0].legend(loc='lower center')
fig.suptitle('Transverse spin response of the antiferromagnet (log scale)')
fig.tight_layout()
plt.show()
