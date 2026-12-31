r"""
Corrections to Scaling at the Anderson Transition: Slevin and Ohtsuki
=======================================================================

The curves :math:`\Lambda_M(W) = \lambda_M/M` of bars of different widths
cross at the Anderson transition. The critical disorder and the critical
exponent come from a fit to one function of a single variable,

.. math::

    \Lambda_M(W) = F\!\left[(W - W_c)\,M^{1/\nu}\right] .

Slevin and Ohtsuki (1999) showed that data of high precision do not obey
it. The curves of small widths cross at a shifted point, because of
corrections that decay as :math:`M^y` with :math:`y < 0`. With these
corrections in the fit they found :math:`W_c = 16.54\,t` (95% interval
16.53 to 16.56) and :math:`\nu = 1.57` (1.55 to 1.59) for the cubic
lattice with onsite energies uniform in :math:`[-W/2, W/2]`.

The first part shows why the corrections matter, on synthetic data with the
sizes, the accuracy and the parameters of that work. The second part fits
transfer-matrix data of this example's own with the same function,
:func:`tbkit.localization.scaling_fit`. Its bars are what about a minute
allows, so its intervals are about twenty times wider than the published
ones.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.localization import lyapunov_exponents, scaling_fit
from tbkit.system import System

W_C, NU, Y, LAMBDA_C = 16.54, 1.57, -2.8, 0.576  # Slevin and Ohtsuki (1999), box distribution


def report(name, fit):
    print('{}: W_c = {:.3f} ({:.3f}, {:.3f}), nu = {:.3f} ({:.3f}, {:.3f}), chi2/dof = {:.0f}/{}, Q = {:.2g}'.format(
        name, fit.w_c, *fit.w_c_interval, fit.nu, *fit.nu_interval, fit.chi2, fit.dof, fit.goodness))


# %%
# Corrections to scaling at the published accuracy
# --------------------------------------------------
# The synthetic data are a scaling function with the published
# :math:`W_c`, :math:`\nu`, :math:`y` and critical value
# :math:`\Lambda_c`, plus one irrelevant term :math:`a\,M^y` and Gaussian
# noise of 0.1%. The other coefficients are chosen here, of the size seen in
# the bars below. The correction is 2.5% of :math:`\Lambda` at
# :math:`M = 4` and under 0.1% at :math:`M = 14`.

m_syn = np.array([4, 5, 6, 8, 10, 12, 14])[:, None]
w_syn = np.linspace(15., 18., 13)
x_syn = (w_syn - W_C) * m_syn ** (1 / NU)
clean = LAMBDA_C - 0.024 * x_syn + 0.0005 * x_syn ** 2 + 0.7 * m_syn ** Y
err_syn = 1e-3 * clean
syn = clean + err_syn * np.random.default_rng(0).standard_normal(clean.shape)

pure = scaling_fit(m_syn, w_syn, syn, err_syn, order=2, seed=0)
corrected = scaling_fit(m_syn, w_syn, syn, err_syn, order=2, order_irrelevant=1, seed=0)
report('synthetic, one-parameter scaling', pure)
report('synthetic, with corrections     ', corrected)

# %%
# One-parameter scaling is rejected by its goodness of fit *Q*, and its
# :math:`W_c` is too low, many times its own error bar away. With the
# irrelevant term, the fit is good and returns the parameters of the data.

assert pure.goodness < 1e-6 and pure.w_c_interval[1] < W_C
assert corrected.goodness > 0.01
assert np.isclose(corrected.w_c, W_C, rtol=1e-6, atol=0.05) and np.isclose(corrected.nu, NU, rtol=1e-6, atol=0.05)

# the crossing of two successive sizes moves towards W_c
fit_x = corrected.evaluate(m_syn, np.linspace(15., 18., 3001))
crossings = np.linspace(15., 18., 3001)[np.argmin(np.abs(np.diff(fit_x, axis=0)), axis=1)]
assert np.all(np.diff(crossings) > 0) and crossings[-1] < corrected.w_c

fig1, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, fit, title in ((axes[0], pure, 'one-parameter scaling'), (axes[1], corrected, 'with $M^y$ corrections')):
    pulls = (syn - fit.evaluate(m_syn, w_syn)) / err_syn
    for m, pull, c in zip(m_syn[:, 0], pulls, plt.cm.viridis(np.linspace(0, 0.9, len(m_syn)))):
        ax.plot(w_syn, pull, 'o-', ms=3, lw=0.8, color=c, label=f'$M = {m}$')
    ax.axhspan(-2, 2, color='0.9', zorder=0)
    ax.set_xlabel('$W/t$')
    ax.set_title(f'{title}: $W_c = {fit.w_c:.2f}\\,t$', fontsize=11)
axes[0].set_ylabel('(data $-$ fit) / error')
axes[1].sharey(axes[0])
axes[1].legend(fontsize=8, ncol=2, loc='upper right')
fig1.tight_layout()

# %%
# Transfer-matrix data
# --------------------
# Bars of :math:`M\times M` sites with periodic boundaries at :math:`E = 0`,
# for :math:`M = 4, 5, 6, 8`. The bars have 20000 slices for the two
# narrowest widths, 60000 for :math:`M = 6` and 25000 for :math:`M = 8`. Every point has its own disorder, so the errors are
# independent, as the fit assumes.


def cross_section(m):
    lat = lattices.square()
    lat.get_lattice(m, m)
    sys = System(lat, periodic=True)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.get_ham()
    return sys.ham.toarray()


n_slices = {4: 20000, 5: 20000, 6: 60000, 8: 25000}
sizes = np.array(list(n_slices))
disorders = np.linspace(14.5, 18.5, 7)
ratio = np.zeros((len(sizes), len(disorders)))
error = np.zeros_like(ratio)
for a, (m, n) in enumerate(n_slices.items()):
    h0 = cross_section(m)
    for b, w in enumerate(disorders):
        res = lyapunov_exponents(h0, np.eye(m * m), 0., disorder=w, n_slices=n, seed=[m, b], qr_every=4)
        ratio[a, b], error[a, b] = res.localization_length[0] / m, res.length_error[0] / m
    print(f'M = {m}: {n} slices, relative error {np.mean(error[a] / ratio[a]):.1%}')

# %%
# The fit
# -------
# At errors near 1% the correction term itself cannot be fitted. The
# alternative is to leave out the narrow bars, where it is largest: the fit
# takes :math:`M = 6` and :math:`8`. Its 95% intervals contain the published
# :math:`W_c` and :math:`\nu`. The best :math:`W_c` is on the low side, as in the
# first part: the intervals hold the statistical error only, not what is left
# of the corrections at :math:`M = 6`.

wide = sizes >= 6
fit = scaling_fit(sizes[wide, None], disorders, ratio[wide], error[wide], order=2, seed=0)
report('bars of width 6 and 8', fit)
assert fit.goodness > 0.05
assert fit.w_c_interval[0] < W_C < fit.w_c_interval[1]
assert fit.nu_interval[0] < NU < fit.nu_interval[1]

# %%
# Against :math:`(W - W_c)M^{1/\nu}`, the data of the two widths fall on
# one curve, the scaling function *F*. The open symbols are the narrower
# bars, which the fit did not use.

# sphinx_gallery_thumbnail_number = 2
w_fine = np.linspace(disorders[0], disorders[-1], 200)
fig2, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for m, r, e, used, c in zip(sizes, ratio, error, wide, ('C0', 'C2', 'C1', 'C3')):
    style = dict(fmt='o', ms=5, capsize=2, color=c, mfc=c if used else 'none', label=f'$M = {m}$')
    axes[0].errorbar(disorders, r, e, **style)
    axes[1].errorbar((disorders - fit.w_c) * m ** (1 / fit.nu), r, e, **style)
    if used:
        axes[0].plot(w_fine, fit.evaluate(m, w_fine), color=c, lw=1)
axes[0].axvspan(*fit.w_c_interval, color='0.9', zorder=0)
axes[0].axvline(W_C, color='0.5', ls='--', lw=1)
axes[0].set_xlabel('$W/t$')
axes[0].set_ylabel(r'$\Lambda_M = \lambda_M/M$')
axes[0].set_title('grey: 95% interval of $W_c$; dashed: published', fontsize=10)
axes[0].legend(fontsize=9)
axes[1].plot((w_fine - fit.w_c) * 8 ** (1 / fit.nu), fit.evaluate(8, w_fine), 'k', lw=1, zorder=0)
axes[1].set_xlabel(r'$(W - W_c)\,M^{1/\nu}$')
axes[1].set_title(rf'collapse with $W_c = {fit.w_c:.2f}\,t$, $\nu = {fit.nu:.2f}$', fontsize=11)
fig2.tight_layout()
plt.show()
