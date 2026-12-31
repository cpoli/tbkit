r"""
Fitting Tight-Binding Parameters to Reference Bands
===================================================

Slater and Koster (1954) proposed Tight-Binding as an *interpolation*
scheme: the hopping integrals are not computed but fitted to accurate
bands known at a few k-points. :func:`~tbkit.fitting.fit_bands` does this
by nonlinear least squares, minimizing

.. math::

    \chi^2(p) = \sum_{\mathbf{k}, n} w_{n\mathbf{k}}^2
    \left[E_n(\mathbf{k}; p) - E^{\mathrm{ref}}_{n\mathbf{k}}\right]^2\, ,

with the slopes :math:`\partial_p E_n = \langle u_n|\partial_p H -
E_n\,\partial_p S|u_n\rangle` from the Hellmann-Feynman theorem.

The reference is the :math:`\pi` bands of graphene in a Wannier90 file.
Three models are fitted to them: first neighbours only, first neighbours
with an orbital overlap, and three shells of neighbours. The last part
fits noisy energies of the occupied band alone, as from photoemission, and
reads the error bars of the hoppings.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from tbkit.fitting import fit_bands
from tbkit.io import read_wannier90
from tbkit.kspace import KSpace, high_symmetry_path

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # run interactively
    HERE = os.getcwd()

# %%
# The reference
# -------------
# Energies (eV) on a coarse mesh of the Brillouin zone, as a
# first-principles code gives them.

gra = read_wannier90(os.path.join(HERE, 'graphene_hr.dat'), win=os.path.join(HERE, 'graphene.win'),
                     centres=os.path.join(HERE, 'graphene_centres.xyz'), tags=['a', 'b'], dim=2)
_, ks = gra.mesh_grid(10, monkhorst_pack=True)
energies = gra.get_bands(ks)

# %%
# Two models built by a function
# ------------------------------
# An onsite energy and an overlap are not hoppings, so these models are
# functions of the parameters that return a :class:`~tbkit.kspace.KSpace`.


def first_neighbours(e0, t):
    model = KSpace(gra.lat)
    model.set_onsite({'a': e0, 'b': e0})
    model.set_hopping([{'n': 1, 't': t}])
    return model


def with_overlap(e0, t, s):
    model = first_neighbours(e0, t)
    model.set_overlap([{'n': 1, 't': s}])
    return model


fit_1 = fit_bands(first_neighbours, {'e0': 0., 't': -2.5}, ks, energies)
fit_s = fit_bands(with_overlap, {'e0': 0., 't': -2.5, 's': 0.}, ks, energies)

# %%
# Three shells, as value functions
# --------------------------------
# Hoppings can be value functions of named parameters: the model itself is
# then given to the fit, which leaves it unchanged.

shells = KSpace(gra.lat)
shells.set_hopping([{'n': 1, 't': lambda si, sj, t: t},
                    {'n': 2, 't': lambda si, sj, t2: t2},
                    {'n': 3, 't': lambda si, sj, t3: t3}])
fit_3 = fit_bands(shells, {'t': -2.5, 't2': 0., 't3': 0.}, ks, energies)

fits = {'first neighbours': fit_1, 'first neighbours, overlap': fit_s, 'three shells': fit_3}
for name, fit in fits.items():
    print('{:26s} rms (eV) {}  {}'.format(name, fit.rms.round(4), {p: round(v, 4) for p, v in fit.params.items()}))

# %%
# The file holds three shells, which the last fit finds again. First
# neighbours alone give bands symmetric about :math:`\epsilon_0`, so they
# miss the electron-hole asymmetry. One more parameter, the overlap, gives
# most of it: :math:`\chi^2` drops by a factor of almost five, all of it in the
# upper band, the lower one being slightly worse.

assert all(fit.converged for fit in fits.values())
assert np.allclose(list(fit_3.params.values()), [-2.89, 0.24, -0.27], atol=1e-8)
assert fit_s.chi2 < fit_1.chi2 / 4
assert fit_s.rms[1] < fit_1.rms[1] and fit_s.rms[0] > fit_1.rms[0]
assert np.all(fit_3.rms < fit_1.rms) and np.all(fit_3.rms < fit_s.rms)

# %%
# Noisy energies of one band
# --------------------------
# Photoemission sees the occupied band only: ``bands=[0]``. With an
# uncertainty of 50 meV per energy, the hoppings come with standard
# errors, estimated from the scatter of the residuals.

SIGMA = 0.05
noisy = energies[:, :1] + SIGMA * np.random.default_rng(3).normal(size=(len(ks), 1))
fit_n = fit_bands(shells, {'t': -2.5, 't2': 0., 't3': 0.}, ks, noisy, bands=[0])
exact = np.array([-2.89, 0.24, -0.27])
values, errors = np.array(list(fit_n.params.values())), np.array(list(fit_n.errors.values()))
for name, v, e, x in zip(fit_n.params, values, errors, exact):
    print('{:3s} = {:.3f} +- {:.3f}  (exact {})'.format(name, v, e, x))
scatter = np.sqrt(fit_n.chi2 / fit_n.dof)
print('scatter: {:.3f} eV, noise: {} eV'.format(scatter, SIGMA))
assert np.all(np.abs(values - exact) < 3 * errors)
assert np.isclose(scatter, SIGMA, rtol=1e-6, atol=0.2 * SIGMA)

# %%
# The bands along :math:`\Gamma M K\Gamma`, away from the mesh of the fit, and the hoppings from the noisy band.

points, labels = high_symmetry_path(gra.lat)
x, reference = gra.k_path(points, 60)
fig, (ax, ax_n) = plt.subplots(1, 2, figsize=(11, 4.5), width_ratios=[2, 1])
ax.plot(x, reference, 'k', lw=4, alpha=0.25, label=['reference', None])
for (name, fit), c, ls in zip(fits.items(), ['tab:orange', 'tab:green', 'tab:blue'], [':', '--', '-']):
    ax.plot(x, fit.model.k_path(points, 60)[1], color=c, ls=ls, lw=1.5, label=[name, None])
ax.set_xticks(gra.nodes, labels)
ax.set_xlim(x[0], x[-1])
ax.set_ylabel('E (eV)')
ax.legend(fontsize=9)
ax_n.errorbar(range(3), (values - exact) * 1e3, yerr=errors * 1e3, fmt='o', color='tab:blue', capsize=4)
ax_n.axhline(0., color='k', lw=0.8)
ax_n.set_xticks(range(3), ['$t$', '$t_2$', '$t_3$'])
ax_n.set_xlim(-0.5, 2.5)
ax_n.set_ylabel('fitted - exact (meV)')
ax_n.set_title('Occupied band, 50 meV noise', fontsize=11)
fig.tight_layout()
plt.show()
