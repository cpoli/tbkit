r"""
The Transport Distribution: Conductivity and Thermopower of a Metal
=======================================================================

At a constant relaxation time :math:`\tau`, the electric and thermal
transport of a crystal all follow from one function of the energy, the
transport distribution of Mahan and Sofo (1996),

.. math::

    \Sigma(E) \propto \sum_n\int d^dk\; v_n^2\,\delta(E - E_n)\, .

Its value at the Fermi energy is the conductivity, its slope the
thermopower, and its overall size the thermal conductivity. This example
computes them for graphene (:func:`~tbkit.boltzmann.thermoelectric`), whose
thermopower changes sign with the carriers, and checks the Mott formula,
the Wiedemann-Franz law and the Drude weight of the optical conductivity.
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import boltzmann, lattices, optics
from tbkit.kspace import KSpace

ks = KSpace(lattices.honeycomb())
ks.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': -1.} for R in ((0, 0), (-1, 0), (0, -1))])

# %%
# The transport distribution
# ------------------------------
# Near the Dirac point two cones with a constant velocity :math:`v` give
# :math:`\Sigma(E) = |E|` per spin, in units of :math:`e^2/h`, whatever the
# velocity.

energies = np.linspace(-3.05, 3.05, 245)
sigma_e = boltzmann.transport_distribution(ks, energies, nk=120)
low = (np.abs(energies) > 0.1) & (np.abs(energies) < 0.3)
print('Sigma/|E| near the Dirac point: {:.4f}'.format(np.mean(sigma_e[low, 0, 0] / np.abs(energies[low]))))
assert np.allclose(sigma_e[low, 0, 0], np.abs(energies[low]), rtol=0.05)
assert np.allclose(sigma_e[:, 0, 0], sigma_e[:, 1, 1], atol=5e-3)  # isotropic

# %%
# Thermopower: the Mott formula
# ----------------------------------
# :math:`S = -\frac{\pi^2}{3}T\,\Sigma'(\mu)/\Sigma(\mu)`, in units of
# :math:`k_B/e`. It is negative for electrons, positive for holes.

temperature = 0.03
mu = np.linspace(-0.6, 0.6, 25)
sigma, seebeck, kappa = (np.array(x) for x in zip(*[
    boltzmann.thermoelectric(ks, m, temperature, nk=120) for m in mu]))
s_mu = boltzmann.transport_distribution(ks, np.stack([mu - 0.02, mu, mu + 0.02]), nk=240)[..., 0, 0]
with np.errstate(divide='ignore', invalid='ignore'):
    mott = -np.pi ** 2 / 3 * temperature * (s_mu[2] - s_mu[0]) / 0.04 / s_mu[1]
metal = np.abs(mu) > 0.3  # mu far from the Dirac point on the scale of T
print('S at mu = 0.5: {:.4f} (Mott {:.4f})'.format(seebeck[-3, 0, 0], mott[-3]))
assert np.allclose(seebeck[metal, 0, 0], mott[metal], rtol=0.08)
assert np.allclose(seebeck[:, 0, 0], -seebeck[::-1, 0, 0], atol=1e-8)

# %%
# Thermal conductivity, and the Drude weight
# ----------------------------------------------
# Wiedemann-Franz, :math:`\kappa = \frac{\pi^2}{3}T\sigma`, holds in the
# metal and fails when :math:`\mu` is within a few :math:`T` of the Dirac
# point. The static optical conductivity with a level width
# :math:`\eta = 1/\tau` much smaller than :math:`\mu` is
# the same Drude conductivity.

lorenz = kappa[:, 0, 0] / (temperature * sigma[:, 0, 0]) / (np.pi ** 2 / 3)
print('Lorenz ratio: {:.3f} in the metal, {:.3f} at the Dirac point'.format(lorenz[0], lorenz[12]))
assert np.allclose(lorenz[metal], 1., atol=0.05) and lorenz[12] > 1.5
eta = 0.02
drude = optics.optical_conductivity(ks, 0., 1.5, 0.05, eta=eta, nk=150).real
boltz = boltzmann.thermoelectric(ks, 1.5, 0.05, tau=1 / eta, nk=150)[0][0, 0]
print('sigma(mu = 1.5): Boltzmann {:.3f}, Kubo {:.3f} e^2/h'.format(boltz, drude))
assert np.isclose(boltz, drude, rtol=1e-6, atol=0.01 * drude)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(energies, sigma_e[:, 0, 0])
axes[0].plot(energies[np.abs(energies) < 1], np.abs(energies[np.abs(energies) < 1]), 'k--', lw=1, label='$|E|$')
axes[0].set_xlabel('$E/t$')
axes[0].set_ylabel(r'$\Sigma(E)$ ($e^2/h$ for $\tau = \hbar/t$)')
axes[0].set_title('Transport distribution')
axes[0].legend()
axes[1].plot(mu, seebeck[:, 0, 0], 'o', ms=4, label='Boltzmann')
axes[1].plot(mu[mu > 0.1], mott[mu > 0.1], 'k-', lw=1, label='Mott')
axes[1].plot(mu[mu < -0.1], mott[mu < -0.1], 'k-', lw=1)
axes[1].set_xlabel(r'$\mu/t$')
axes[1].set_ylabel(r'$S$ ($k_B/e$)')
axes[1].set_title('Thermopower, $T = {:g}t$'.format(temperature))
axes[1].legend()
axes[2].plot(mu, lorenz, 'o-', ms=4)
axes[2].axhline(1, color='k', lw=1, ls='--')
axes[2].set_xlabel(r'$\mu/t$')
axes[2].set_ylabel(r'$\kappa/T\sigma$ ($\pi^2/3$)')
axes[2].set_title('Wiedemann-Franz ratio')
fig.tight_layout()
plt.show()
