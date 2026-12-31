r"""
Plasmons of Doped Graphene
==========================

The Coulomb interaction makes the electrons of a metal oscillate together.
In the random-phase approximation of Bohm and Pines, the electrons respond as
independent ones to the total field, which gives the dielectric function

.. math::

    \varepsilon(\mathbf{q}, \omega) = 1 - V(q)\,\chi_0(\mathbf{q}, \omega)\, ,

and the plasmon is its zero. In two dimensions :math:`V = 2\pi e^2/\kappa q`
and the energy vanishes as :math:`\sqrt{q}` (Stern 1967). In graphene, whose
electrons have no mass, Hwang and Das Sarma (2007) found that it grows with
the electron density as :math:`n^{1/4}` rather than the usual
:math:`n^{1/2}`: at long wavelengths

.. math::

    \omega_p^2 = \frac{2e^2}{\kappa}\,E_F\,q, \qquad E_F \propto \sqrt{n}\, .

This example gets both laws from the tight-binding bands with
:func:`~tbkit.screening.dielectric_function` and
:func:`~tbkit.screening.plasmon_energies`.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.bridges import finite_system
from tbkit.kspace import KSpace
from tbkit.occupation import fermi_dirac
from tbkit.optics import cell_area
from tbkit.plot import Plot
from tbkit.screening import dielectric_function, lindhard, loss_function, plasmon_energies


gra = KSpace(lattices.honeycomb())  # bond length 1
gra.set_hopping([{'n': 1, 't': -1.}])
v = 1.5  # Fermi velocity 3|t|a/2

# %%
# The lattice
# -----------
# Two sites per unit cell, each bonded to its three nearest neighbours.

fig_lat = Plot(finite_system(gra, (5, 4))).lattice(plt_hop=True, ms=12, figsize=(5.5, 4.5))

# %%
# Static screening
# ----------------
# The static response of doped Dirac cones equals the density of states at the
# Fermi level, :math:`E_F/\pi v^2` per spin and area (two valleys), for every
# :math:`q < 2k_F`: the electrons screen as in the Thomas-Fermi approximation.
# Beyond, transitions between the cones add up.

e_f, nk = 0.3, 400
step = gra.rec_vec_k[0] / nk
q_static = np.arange(5, 80, 5)[:, None] * step
x = np.linalg.norm(q_static, axis=1) / (2 * e_f / v)
ratio = -lindhard(gra, q_static, e_fermi=e_f, temperature=0.015, nk=nk) / cell_area(gra) / (e_f / (np.pi * v ** 2))
assert np.allclose(ratio[x < 0.9], 1, rtol=1e-6, atol=0.05)
assert ratio[-1] > 1.2

# %%
# The square root of the wave vector
# ----------------------------------
# The strength of the interaction is :math:`e^2/\kappa|t|a` = 1.4: with
# :math:`|t|` = 2.8 eV and :math:`a` = 1.42 Å, a dielectric constant
# :math:`\kappa \approx 2.6`.

e2 = 1.4
omega = np.linspace(0.02, 1., 246)
steps = np.array([1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24])
qs = steps[:, None] * step
q_abs = np.linalg.norm(qs, axis=1)
eps = dielectric_function(gra, qs, omega, e2, e_fermi=e_f, temperature=0.01, eta=0.008, nk=nk)
plasmon = plasmon_energies(omega, eps)
power = np.polyfit(np.log(q_abs[:3]), np.log(plasmon[:3]), 1)[0]
print('omega_p ~ q^{:.3f}'.format(power))
assert np.isclose(power, 0.5, rtol=1e-6, atol=0.02)
assert np.allclose(plasmon[:3] / np.sqrt(2 * e2 * e_f * q_abs[:3]), 1, rtol=1e-6, atol=0.03)

# %%
# The fourth root of the density
# ------------------------------
# Counting the electrons above the neutrality point, instead of relying on
# :math:`E_F \propto \sqrt{n}`.

levels = np.array([0.15, 0.2, 0.25, 0.3])
bands = gra.mesh_bands(nk)
density, energy = [], []
for level in levels:
    electrons = 2 * fermi_dirac(bands, level, 0.01).sum() / len(bands)  # two spins
    density.append((electrons - 2) / cell_area(gra))
    eps_level = dielectric_function(gra, qs[1:2], omega[:125], e2, e_fermi=level, temperature=0.01,
                                    eta=0.008, nk=nk)
    energy.append(plasmon_energies(omega[:125], eps_level)[0])
density, energy = np.array(density), np.array(energy)
power_n = np.polyfit(np.log(density), np.log(energy), 1)[0]
print('omega_p ~ n^{:.3f}'.format(power_n))
assert np.isclose(power_n, 0.25, rtol=1e-6, atol=0.02)

# %%
# The loss function
# -----------------
# :math:`-\mathrm{Im}\,1/\varepsilon`, the energy lost by an electron beam,
# shows the plasmon as a sharp line. It is damped where it can decay into an
# electron-hole pair: within a cone below :math:`\omega = vq`, and between
# the cones above :math:`2E_F - vq`.

# sphinx_gallery_thumbnail_number = 2
fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.5), layout='constrained')
ax[0, 0].plot(x, ratio, 'o-b')
ax[0, 0].axhline(1., color='k', lw=0.8, ls=':')
ax[0, 0].axvline(1., color='r', lw=0.8, ls='--', label='$q = 2k_F$')
ax[0, 0].set_xlabel('$q / 2k_F$')
ax[0, 0].set_ylabel(r'$-\chi_0(q, 0)\,/\,\rho(E_F)$')
ax[0, 0].set_ylim(0, None)
ax[0, 0].set_title('static response')
ax[0, 0].legend()
im = ax[0, 1].pcolormesh(q_abs, omega, loss_function(eps).T, cmap='magma', shading='nearest',
                         vmin=0, vmax=5, rasterized=True)
fig.colorbar(im, ax=ax[0, 1], label=r'$-\mathrm{Im}\,1/\varepsilon$')
ax[0, 1].plot(q_abs, v * q_abs, '--w', lw=1)
ax[0, 1].plot(q_abs, 2 * e_f - v * q_abs, ':w', lw=1)
ax[0, 1].set_ylim(omega[0], omega[-1])
ax[0, 1].set_title('loss function')
ax[1, 0].plot(q_abs, plasmon, 'ob', label=r'$\varepsilon = 0$')
q_line = np.linspace(0, q_abs[-1], 200)
ax[1, 0].plot(q_line, np.sqrt(2 * e2 * e_f * q_line), '-k', lw=1, label=r'$\sqrt{2 e^2 E_F q / \kappa}$')
ax[1, 0].set_title('plasmon dispersion')
ax[1, 0].legend()
for a in (ax[0, 1], ax[1, 0]):
    a.set_xlabel('$q a$')
    a.set_ylabel(r'$\hbar\omega / |t|$')
ax[1, 1].loglog(density, energy, 'ob', label='RPA')
ax[1, 1].loglog(density, energy[-1] * (density / density[-1]) ** 0.25, '-k', lw=1, label='$n^{1/4}$')
ax[1, 1].loglog(density, energy[-1] * (density / density[-1]) ** 0.5, '--r', lw=1, label='$n^{1/2}$')
ax[1, 1].set_xlabel('$n a^2$')
ax[1, 1].set_ylabel(r'$\hbar\omega_p / |t|$')
ax[1, 1].set_title('density, at fixed $q$')
ax[1, 1].legend()
plt.show()
