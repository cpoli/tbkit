r"""
Disorder Projected onto One Band: the Extended State of a Chern Band
====================================================================

In the lowest Landau level the kinetic energy is a constant. Projecting a
random potential onto the level leaves :math:`H = PVP`: nothing but
disorder and the geometry of the wave functions. Huo and Bhatt (1992)
diagonalized it and found states that carry a Hall current at the centre of
the level, all the others being localized.

A flat band of a lattice is the same problem, whatever its Chern number. This
example projects the same white-noise potential onto the lower band of the
Qi-Wu-Zhang model in its two phases, :math:`C = \pm 1` and
:math:`C = 0`. The energies of the clean bands drop out, so that the only
difference is in their Bloch states: the first band keeps one extended
energy, the second none.

:mod:`tbkit.projected` writes *PVP* in hybrid Wannier functions, on a cylinder
of :math:`M` cells: momentum states around it, maximally localized along
it.
"""
import matplotlib.pyplot as plt
import numpy as np

import tbkit.models as models
from tbkit.projected import hybrid_wannier

bands = {'Chern band': models.qi_wu_zhang(m=-1.), 'trivial band': models.qi_wu_zhang(m=-2.3)}
chern = {name: ks.chern_number([0], nk=30) for name, ks in bands.items()}
print('Chern numbers:', {name: round(c) for name, c in chern.items()})
assert np.isclose(abs(chern['Chern band']), 1., rtol=1e-6) and np.isclose(chern['trivial band'], 0., atol=1e-10)

# %%
# Hybrid Wannier functions
# ------------------------
# The centre of the function of momentum :math:`k_2` moves by one cell along
# the cylinder as :math:`k_2` goes once around the Brillouin zone in the
# Chern band, as the guiding centre of a Landau orbital does. In the trivial
# band it comes back.
width = 32
centers = {name: np.unwrap(hybrid_wannier(ks, 0, width).centers, period=1.) for name, ks in bands.items()}
for name, c in centers.items():
    print('%s: the centres move by %.3f cells' % (name, c[-1] - c[0]))
assert abs(centers['Chern band'][-1] - centers['Chern band'][0]) > 0.9
assert np.ptp(centers['trivial band']) < 0.5

# %%
# *PVP* against exact diagonalization
# -----------------------------------
# On a small torus, the matrix of the potential in this basis has the
# spectrum of *PVP*, with the projector from a full diagonalization of the
# clean model.
n1, m = 6, 5
ks = bands['Chern band']
v = np.random.default_rng(0).random((n1, m, 2)) - 0.5
projected = np.linalg.eigvalsh(hybrid_wannier(ks, 0, m).matrix(v))
occupied = np.linalg.eigh(ks.finite_ham((n1, m), periodic=True))[1][:, :n1 * m]
exact = np.linalg.eigvalsh(occupied.conj().T @ (v.transpose(1, 0, 2).reshape(-1, 1) * occupied))
print('largest difference between the two spectra: %.1e' % np.abs(projected - exact).max())
assert np.allclose(projected, exact, atol=1e-7)

# %%
# Localization length of a long cylinder
# --------------------------------------
# The same matrix elements, streamed slice by slice, give the localization
# length :math:`\xi_M(E)` of a cylinder of thousands of cells. If the states at
# *E* are localized in two dimensions, :math:`\xi_M` saturates and
# :math:`M/\xi_M` grows with the circumference. At a critical energy it does
# not depend on *M*.
sizes = [4, 8, 12]
energies = np.linspace(0., 0.24, 7)                 # the spectrum is symmetric on average
ratio, error = {}, {}
for name, ks in bands.items():
    res = [hybrid_wannier(ks, 0, m).localization_length(energies, n_slices=10000, tol=1e-3, seed=m)
           for m in sizes]
    ratio[name] = np.array([m * r.exponents[:, 0] for m, r in zip(sizes, res)])
    error[name] = np.array([m * r.error for m, r in zip(sizes, res)])
    print(name, ' M / xi at E = 0:', np.round(ratio[name][:, 0], 2), ' at E = 0.24:',
          np.round(ratio[name][:, -1], 2))

c, t = ratio['Chern band'], ratio['trivial band']
assert np.ptp(c[:, 0]) < 0.15 * c[0, 0]             # critical at the centre
assert np.all(np.diff(c[:, -1]) > 5 * error['Chern band'][1:, -1])
assert np.all(t[-1] > 1.8 * t[0])                   # localized at every energy

# %%
# The extended energy
# -------------------
# The curves of the Chern band meet at :math:`E = 0` and fan out on both
# sides. This is the quantum Hall transition: one energy where the
# localization length diverges, without which the band could not carry its
# Hall current. The exponent of the divergence needs much wider
# cylinders than these.
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), layout='constrained')
colors = ['#9ecae1', '#4292c6', '#08306b']
k2 = np.arange(width) / width
axs[0].plot(k2, centers['Chern band'], 'o', ms=4, color='#08519c', label='Chern band')
axs[0].plot(k2, centers['trivial band'], 's', ms=4, color='#d95f02', label='trivial band')
axs[0].set(xlabel=r'$k_2 / 2\pi$', ylabel=r'Wannier centre (cells of $\mathbf{a}_1$)',
           title='Hybrid Wannier functions')
axs[0].legend(frameon=False)
for ax, name in zip(axs[1:], bands):
    for i, m in enumerate(sizes):
        ax.errorbar(energies, ratio[name][i], error[name][i], fmt='o-', ms=4, color=colors[i], label='M = %d' % m)
    ax.set(xlabel='E / W', ylabel=r'$M / \xi_M$', title='Projected disorder, ' + name)
    ax.set_ylim(0., None)
    ax.legend(frameon=False)
plt.show()
