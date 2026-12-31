r"""
The Edelstein Effect: a Current Polarizes the Spins
=======================================================

On a surface, or in an asymmetric quantum well, Rashba coupling
:math:`\alpha(\sigma_xk_y - \sigma_yk_x)` locks the spin of an electron at a
right angle to its momentum. In equilibrium the spins cancel. A current
shifts the Fermi surface, and Edelstein (1990) showed that the shifted
surface carries a net spin, in the plane and at a right angle to the
current:

.. math::

    \langle s_y\rangle = -\frac{e\tau m\alpha}{4\pi}E_x\, ,

linear in :math:`\alpha` and independent of the Fermi energy as long as both
spin-split subbands are occupied
(:func:`~tbkit.boltzmann.edelstein_susceptibility`).
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import boltzmann, lattices
from tbkit.kspace import KSpace, PAULI


def rashba(alpha):
    '''Square lattice, mass 1/2, with Rashba coupling; the band bottom is near 0.'''
    ks = KSpace(lattices.square(), spin=True)
    ks.set_hopping([{'i': 0, 'j': 0, 'R': (1, 0), 't': -np.eye(2) + 0.5j * alpha * PAULI['y']},
                    {'i': 0, 'j': 0, 'R': (0, 1), 't': -np.eye(2) - 0.5j * alpha * PAULI['x']}])
    ks.set_onsite({'a': 4.})
    return ks


# %%
# Dependence on the coupling and on the Fermi energy
# ------------------------------------------------------
# The mesh has 200 points per direction, enough to resolve the small
# splitting of the two Fermi lines.

alphas = np.array([0., 0.05, 0.1, 0.15, 0.2])
chi = np.array([boltzmann.edelstein_susceptibility(rashba(a), 0.5, nk=200) for a in alphas])
slope = -0.5 / (4 * np.pi)  # the electrons drift against the field
print('chi_yx / alpha:', (chi[1:, 1, 0] / alphas[1:]).round(4), ' -m/4pi = {:.4f}'.format(slope))
assert np.allclose(chi[1:, 1, 0], slope * alphas[1:], rtol=0.06)
assert np.allclose(chi[:, 0, 1], -chi[:, 1, 0], atol=1e-6)          # rotation symmetry
assert np.allclose(chi[:, 2], 0., atol=1e-8) and np.allclose(chi[:, 0, 0], 0., atol=1e-5)

strong = rashba(0.8)
mu = np.linspace(-0.12, 0.6, 25)
bottom = strong.mesh_bands(200).min()
chi_mu = np.array([boltzmann.edelstein_susceptibility(strong, m, nk=200)[1, 0] for m in mu])
both = mu > 0.05  # above the crossing of the two subbands at k = 0
print('band bottom {:.3f}; chi/(-m alpha/4pi) with both subbands: {:.3f} to {:.3f}'.format(
    bottom, (chi_mu[both] / slope / 0.8).min(), (chi_mu[both] / slope / 0.8).max()))
assert np.allclose(chi_mu[both], slope * 0.8, rtol=0.1)
assert abs(chi_mu[0]) < 0.75 * abs(slope) * 0.8                 # only one subband: smaller

# %%
# The spins on the Fermi lines
# --------------------------------
# The arrows are the in-plane spins of the states of the two Fermi lines.
# They turn in opposite senses; the outer line has more states, so its
# spins win.

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
k = np.linspace(-1.35, 1.35, 121)
kx, ky = np.meshgrid(k, k, indexing='ij')
kpts = np.stack([kx.ravel(), ky.ravel()], axis=1)
bands = strong.get_bands(kpts).reshape(121, 121, 2)
theta = np.linspace(0, 2 * np.pi, 17)[:-1]
for n, color in ((0, 'tab:blue'), (1, 'tab:red')):
    line = axes[0].contour(kx, ky, bands[..., n], levels=[0.5], colors=color)
    pts = np.concatenate(line.allsegs[0])
    pts = pts[[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(pts[:, 1], pts[:, 0]) - t))))) for t in theta]]
    spin = (-1) ** n * np.stack([-np.sin(pts[:, 1]), np.sin(pts[:, 0])], axis=1)
    spin /= np.linalg.norm(spin, axis=1)[:, None]
    # the drawn spins are those of the eigenstates
    exact = np.linalg.eigh(np.array([strong.get_ham(p) for p in pts]))[1][..., n]
    for a, axis in enumerate('xy'):
        assert np.allclose(np.einsum('ks,st,kt->k', exact.conj(), PAULI[axis], exact).real, spin[:, a], atol=1e-6)
    axes[0].quiver(pts[:, 0], pts[:, 1], spin[:, 0], spin[:, 1], color=color, scale=14, width=0.007)
axes[0].set_aspect('equal')
axes[0].set_xlabel('$k_x$')
axes[0].set_ylabel('$k_y$')
axes[0].set_title(r'Fermi lines, $\alpha = 0.8$')
axes[1].plot(alphas, chi[:, 1, 0], 'o', label='square lattice')
axes[1].plot(alphas, slope * alphas, 'k-', lw=1, label=r'$-m\alpha/4\pi$')
axes[1].set_xlabel(r'$\alpha$')
axes[1].set_ylabel(r'$\chi_{yx}$ ($e\tau$)')
axes[1].set_title('Linear in the coupling')
axes[1].legend()
axes[2].plot(mu, chi_mu, 'o', ms=4)
axes[2].axhline(slope * 0.8, color='k', lw=1)
axes[2].axvline(0, color='0.7', lw=1, ls=':')
axes[2].set_ylim(None, 0)
axes[2].set_xlabel('$E_F$')
axes[2].set_title('Constant with both subbands filled')
fig.tight_layout()
plt.show()
