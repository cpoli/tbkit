r"""
Weak localization and universal conductance fluctuations
========================================================

In a disordered metal, an electron can return to its starting point along a
path or along the same path travelled backwards. The two waves have the same
length and interfere constructively, so the electron is more likely to come
back, and the conductance is smaller than Ohm's law says. This is weak
localization, found in 1979 by Abrahams, Anderson, Licciardello and
Ramakrishnan and by Gor'kov, Larkin and Khmel'nitskii. A magnetic flux
through the loops gives the two directions opposite phases. It removes the
effect, and the conductance rises with the field.

The same interference makes each sample different. In 1985 Lee and Stone, and
Altshuler, showed that the conductance of small metals varies from sample to
sample by about :math:`e^2/h`, whatever its mean value. For a long wire of
spinless electrons, random-matrix theory gives

.. math::

    \mathrm{var}\,G = \frac{2}{15}\left(\frac{e^2}{h}\right)^2\ (B = 0)\, ,\qquad
    \mathrm{var}\,G = \frac{1}{15}\left(\frac{e^2}{h}\right)^2\ (B \neq 0)\, .

These values hold for good metals. The wires here conduct a few
:math:`e^2/h`, so they come close to them without reaching them exactly.
"""
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from tbkit.transport import RecursiveTransport

# %%
# Disordered wires in a field
# ---------------------------
# Square-lattice wires of 20 sites across, with a random potential uniform in
# :math:`[-1, 1]` and the Fermi energy at :math:`E = -1`. The field enters as
# a phase on the bonds along the wire, in the leads as well. It is measured by
# the number of flux quanta through the sample.

width, disorder, energy = 20, 2., -1.


def conductances(length, flux, n_samples):
    '''Conductance (e^2/h) of *n_samples* wires with *flux* quanta through each.'''
    y = np.arange(width) - (width - 1) / 2
    across = -(np.eye(width, k=1) + np.eye(width, k=-1))
    along = -np.diag(np.exp(2j * np.pi * flux / (width * length) * y))
    forward = sp.kron(sp.eye(length, k=1), along)
    ham = (sp.kron(sp.eye(length), across) + forward + forward.conj().T).tocsr()
    slices = np.arange(width * length).reshape(length, width).tolist()
    back = along.conj().T

    def one(seed):
        potential = disorder * (np.random.default_rng(seed).random(width * length) - 0.5)
        wire = RecursiveTransport(ham + sp.diags(potential), slices,
                                  left=(across, back, back), right=(across, along, along))
        return wire.transmission(energy)[0]

    with ThreadPoolExecutor(4) as pool:
        return np.array(list(pool.map(one, range(n_samples))))


def summary(g):
    '''Mean and variance, each with its standard error.'''
    n = len(g)
    spread = (g - g.mean()) ** 2
    return g.mean(), g.std() / n ** 0.5, g.var(), spread.std() / n ** 0.5


# %%
# The conductance rises with the field
# ------------------------------------
# Averaged over 600 wires, the conductance grows as soon as a few flux quanta
# thread the sample, then saturates: the interference is gone.

length, n_samples = 80, 600
fluxes = [0., 0.5, 1., 2., 4., 6.]
samples = {flux: conductances(length, flux, n_samples) for flux in fluxes}
stats = np.array([summary(samples[flux]) for flux in fluxes])
for flux, (mean, error, var, var_error) in zip(fluxes, stats):
    print('{:.1f} flux quanta: <G> = {:.3f} +- {:.3f}, var G = {:.3f} +- {:.3f}'.format(
        flux, mean, error, var, var_error))
rise = stats[-1, 0] - stats[0, 0]
print('rise: {:.3f} e^2/h, {:.0f} standard errors'.format(rise, rise / np.hypot(stats[0, 1], stats[-1, 1])))
assert rise > 5 * np.hypot(stats[0, 1], stats[-1, 1])
assert abs(stats[-1, 0] - stats[-2, 0]) < 4 * np.hypot(stats[-1, 1], stats[-2, 1])      # saturated

# %%
# Every sample is different, by the same amount
# ---------------------------------------------
# A wire half as long conducts almost twice as much, but its conductance
# fluctuates by nearly the same amount. In both, the field cuts the variance,
# toward the factor of two of a good metal.

short = {0.: conductances(length // 2, 0., n_samples), 6.: conductances(length // 2, 6., n_samples)}
short_stats = np.array([summary(short[flux]) for flux in short])
print('half the length: <G> = {:.2f}, var G = {:.3f}; in the field var G = {:.3f}'.format(
    short_stats[0, 0], short_stats[0, 2], short_stats[1, 2]))
assert short_stats[0, 0] > 1.7 * stats[0, 0]
for table in (stats, short_stats):
    assert np.isclose(table[0, 2], 2 / 15, rtol=1e-6, atol=0.03)
    assert 0.4 < table[-1, 2] / table[0, 2] < 0.8

# %%
# The fingerprint of a sample
# ---------------------------
# A given wire has no random time dependence: its conductance against field is
# a fixed, reproducible curve, set by the positions of its impurities.

field = np.linspace(0., 12., 49)
prints = np.array([conductances(length, flux, 3) for flux in field])
assert np.allclose(prints[8], conductances(length, field[8], 3))
assert np.all(prints.std(axis=0) > 0.1)

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
ax = axs[0]
ax.errorbar(fluxes, stats[:, 0], yerr=stats[:, 1], fmt='bo-', capsize=3)
ax.set_xlabel('flux quanta through the wire')
ax.set_ylabel(r'$\langle G\rangle$ ($e^2/h$)')
ax.set_title('Weak localization')
ax = axs[1]
for i, (table, name) in enumerate([(short_stats, 'length 40'), (stats, 'length 80')]):
    ax.errorbar([i - 0.1], table[0, 2], yerr=table[0, 3], fmt='bo', capsize=3, label=None if i else '$B = 0$')
    ax.errorbar([i + 0.1], table[-1, 2], yerr=table[-1, 3], fmt='rs', capsize=3, label=None if i else r'$B \neq 0$')
ax.axhline(2 / 15, color='b', ls=':', label='2/15')
ax.axhline(1 / 15, color='r', ls=':', label='1/15')
ax.set_xticks([0, 1], ['length 40', 'length 80'])
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(0, 0.2)
ax.set_ylabel(r'var $G$ ($(e^2/h)^2$)')
ax.set_title('Universal fluctuations')
ax.legend(ncol=2)
ax = axs[2]
ax.plot(field, prints)
ax.set_xlabel('flux quanta through the wire')
ax.set_ylabel('$G$ ($e^2/h$)')
ax.set_title('Three samples')
fig.tight_layout()
plt.show()
