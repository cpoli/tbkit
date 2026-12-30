r"""
Andreev bound states of a Josephson junction
============================================

No state of a superconducting lead has an energy inside its gap, so an
electron in a junction between two of them is trapped: it bounces back and
forth as an electron and as a hole. The levels it forms depend on the
difference :math:`\varphi` between the phases of the two superconductors.
For one channel of transmission :math:`T` and a short junction (C. W. J.
Beenakker, Phys. Rev. Lett. 67, 3836 (1991)),

.. math::

    E_\pm(\varphi) = \pm\Delta\sqrt{1 - T\sin^2(\varphi/2)}\, .

The scattering matrix does not see such states: nothing propagates in the
leads at these energies. :meth:`tbkit.transport.Transport.bound_states`
finds them, with their tails in the semi-infinite leads.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.transport import Transport

gap = 0.02
TAU_Z = np.diag([1., -1.])


def junction(tc, phi=0., pairing=gap):
    '''Two chains in Nambu form (electron, hole), joined by a hopping tc.'''
    ham = np.zeros((4, 4), 'c16')
    ham[:2, 2:] = ham[2:, :2] = -tc * TAU_Z
    leads = []
    for sites, phase in (([0, 1], 0.), ([2, 3], phi)):
        pair = pairing * np.array([[0., np.exp(1j * phase)], [np.exp(-1j * phase), 0.]])
        ham[np.ix_(sites, sites)] = pair
        leads.append((pair, -TAU_Z, -TAU_Z, sites))
    tr = Transport(ham)
    for lead in leads:
        tr.add_lead(*lead)
    return tr


######################################################################
# The transmission of the contact
# -------------------------------
#
# Without pairing, the electron and the hole each cross the contact with the
# same probability at the Fermi energy,
# :math:`T = 4 t_c^2 / (1 + t_c^2)^2` in units of the hopping of the chains.

contacts = [1., 0.6, 0.3]
trans = [junction(tc, pairing=0.).transmission([0.])[0] / 2 for tc in contacts]
assert np.allclose(trans, [4 * tc ** 2 / (1 + tc ** 2) ** 2 for tc in contacts])

######################################################################
# Levels against the phase
# ------------------------
#
# At :math:`\varphi = 0` the levels merge with the edge of the gap, and their
# tails in the leads become infinitely long; the phases start a little above.

phis = np.linspace(0.3, 2 * np.pi - 0.3, 25)
levels = []
for tc, T in zip(contacts, trans):
    en = [junction(tc, phi).bound_states(-0.9999 * gap, 0.9999 * gap, n_cells=2000).energies
          for phi in phis]
    assert all(len(e) == 2 for e in en)
    levels.append(np.array(en) / gap)
    exact = np.sqrt(1 - T * np.sin(phis / 2) ** 2)
    error = np.abs(levels[-1] - np.column_stack([-exact, exact])).max()
    print('T = {:.3f}: largest deviation from the short-junction formula {:.1e} gap'.format(T, error))
    assert error < 0.02

######################################################################
# The transparent contact has a level at zero energy at
# :math:`\varphi = \pi`, up to corrections of order :math:`\Delta/t`; any
# reflection opens a gap :math:`2\Delta\sqrt{1 - T}` there.

mid = len(phis) // 2
print('transparent contact at phi = pi: |E| = {:.4f} gap'.format(abs(levels[0][mid]).max()))
assert abs(levels[0][mid]).max() < gap
assert np.allclose(levels[2][mid, 1], np.sqrt(1 - trans[2]), atol=0.01)

fig, ax = plt.subplots(figsize=(6, 4.2))
fine = np.linspace(0, 2 * np.pi, 300)
for num, (T, en) in enumerate(zip(trans, levels)):
    curve = np.sqrt(1 - T * np.sin(fine / 2) ** 2)
    ax.plot(fine / np.pi, curve, 'C{}'.format(num), label='T = {:.2f}'.format(T))
    ax.plot(fine / np.pi, -curve, 'C{}'.format(num))
    ax.plot(phis / np.pi, en, 'C{}o'.format(num), ms=4)
ax.set_xlabel(r'phase difference $\varphi/\pi$')
ax.set_ylabel(r'$E/\Delta$')
ax.set_title('Andreev levels: bound_states (dots), formula (lines)')
ax.legend()
fig.tight_layout()
plt.show()
