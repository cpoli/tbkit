r"""
Second-Order Optical Conductivity from Three-Index Chebyshev Moments
=====================================================================

A crystal without inversion symmetry answers a field
:math:`\mathbf{E}(\omega_1) + \mathbf{E}(\omega_2)` with a current at
:math:`\omega_1 + \omega_2`,
:math:`j^a = \sigma^{abc}(\omega_1, \omega_2)E^b(\omega_1)E^c(\omega_2)`:
second-harmonic generation at :math:`\omega_1 = \omega_2`, and at
:math:`\omega_2 = -\omega_1` a direct current, the shift current of
:doc:`/api/gallery/optics/plot_bulk_photovoltaic_shift_current`.

:func:`tbkit.kpm.nonlinear_optical_conductivity` computes the whole
tensor for a sample with no Brillouin zone, as KITE's
``conductivity_optical_nonlinear``. The field enters through the Peierls
phases (the velocity gauge), :math:`H(\mathbf{A}) = H + A_bh^b +
\frac12A_bA_ch^{bc} + \dots`, whose derivatives :math:`h^{b\dots}` come
from :meth:`~tbkit.kspace.KSpace.finite_derivatives`. The density matrix
to second order is a sum of traces such as
:math:`\mathrm{Tr}[\delta(\varepsilon-H)\,h^aG^R(\varepsilon+\omega_3)\,h^b
G^R(\varepsilon+\omega_2)\,h^c]`, which the kernel polynomial method
expands in the three-index moments
:math:`\mathrm{Tr}[T_m(\tilde H)h^aT_n(\tilde H)h^bT_p(\tilde H)h^c]`.

Two checks:

* On a small torus of gapped graphene with the exact trace, the Chebyshev
  series against the sum over eigenstates of the same density matrix,
  written out below: shift current and second harmonic. With the
  broadening :math:`\eta = 0.5t` and :math:`M = 128` moments the error,
  about :math:`(\pi a/M\eta)^2` (:math:`2a` the spectral width), is a
  few percent.
* In the tight-binding basis the velocity gauge is exact: as
  :math:`\eta \to 0` it gives the length-gauge shift conductivity of
  :func:`tbkit.optics.shift_current` (Sipe and Shkrebtii), here on the
  Rice-Mele chain, whose shift current has a closed form (Fregoso,
  Morimoto and Moore 2017).
"""
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as LA

import tbkit.kpm as kpm
import tbkit.models as models
import tbkit.optics as optics
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice


def sum_over_states(ham, der, component, w1, w2, eta, area):
    r'''
    sigma^abc(w1, w2) from the eigenstates: rho_1 = [h^c, f] / (w2 + i eta - E_nm),
    rho_2 = ([h^b, rho_1] + [h^bc, f]/2) / (w1 + w2 + 2 i eta - E_nm),
    j^a = -Tr[rho_2 h^a + rho_1 h^ab + f h^abc / 2] / area (charge -e),
    and A_b A_c = -E_b E_c / (w1 w2), symmetrized in (b, w1) <-> (c, w2).
    '''
    en, vec = LA.eigh(ham)
    f = (en < 0.).astype(float)
    h = {k: vec.conj().T @ v @ vec for k, v in der.items()}
    fmn, enm = f[None, :] - f[:, None], en[:, None] - en[None, :]

    def key(*letters):
        return ''.join(sorted(letters))

    def response(a, b, c, o1, o2):
        rho1 = h[c] * fmn / (o2 + 1j * eta - enm)
        rho2 = (h[b] @ rho1 - rho1 @ h[b] + h[key(b, c)] * fmn / 2) / (o1 + o2 + 2j * eta - enm)
        return (np.sum(rho2 * h[a].T) + np.sum(rho1 * h[key(a, b)].T)
                + np.sum(f * np.diag(h[key(a, b, c)]).real) / 2)

    a, b, c = component
    return (response(a, b, c, w1, w2) + response(a, c, b, w2, w1)) / (2 * area * w1 * w2)


# %%
# Gapped graphene: Chebyshev moments against the eigenstates
# ----------------------------------------------------------
# A staggered potential :math:`\pm0.4t` breaks inversion and opens a gap
# :math:`0.8t`; the mirror :math:`x \to -x` leaves
# :math:`\sigma^{yyy} = -\sigma^{yxx}` and :math:`\sigma^{xxx} = 0`.

hbn = models.haldane(t1=1., t2=0., M=0.4)
n, eta = 6, 0.5
area = n * n * optics.cell_area(hbn)
ham = hbn.finite_ham(n, periodic=True, sparse=True)
der = hbn.finite_derivatives(n, 'yyy', periodic=True, sparse=True)
dense = {k: v.toarray() for k, v in der.items()}
omega = np.linspace(0.5, 6., 12)

shift = kpm.nonlinear_optical_conductivity(ham, der, omega, -omega, 'yyy', eta=eta, n_moments=128,
                                           n_random=None, area=area)
shg = kpm.nonlinear_optical_conductivity(ham, der, omega, omega, 'yyy', eta=eta, n_moments=128,
                                         n_random=None, area=area)
shift_exact = np.array([sum_over_states(ham.toarray(), dense, 'yyy', w, -w, eta, area) for w in omega])
shg_exact = np.array([sum_over_states(ham.toarray(), dense, 'yyy', w, w, eta, area) for w in omega])
print('largest relative error: shift {:.1%}, second harmonic {:.1%}'.format(
    np.max(np.abs(shift / shift_exact - 1)), np.max(np.abs(shg / shg_exact - 1))))
assert np.allclose(shift / shift_exact, 1, rtol=1e-6, atol=0.06)
assert np.allclose(shg / shg_exact, 1, rtol=1e-6, atol=0.06)
# a direct current: real, for a linear polarization in a time-reversal-symmetric crystal
assert np.allclose(shift_exact.imag, 0., atol=1e-12 * np.abs(shift_exact.real).max())

der_x = hbn.finite_derivatives(n, 'yxx', periodic=True, sparse=True)
shift_yxx = kpm.nonlinear_optical_conductivity(ham, der_x, omega[:4], -omega[:4], 'yxx', eta=eta,
                                               n_moments=128, n_random=None, area=area)
assert np.allclose(shift_yxx, -shift[:4], atol=1e-10)

# %%
# Velocity gauge and length gauge
# -------------------------------
# The Rice-Mele chain of Fregoso, Morimoto and Moore (the 'b' site at
# half the cell, hoppings :math:`(t\pm\delta)/2`, onsite :math:`\pm m`),
# stacked along :math:`y` without coupling, as
# :func:`~tbkit.optics.shift_current` takes 2D models. A ring of 400 cells
# and :math:`\eta = 0.02t`: the two gauges agree to the order of
# :math:`\eta`, away from the edges of the absorption band, where the
# Lorentzian and Gaussian broadenings of the van Hove singularities differ.

t, delta, m = 1., 0.4, 0.3
lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0.5, 0.)}],
              prim_vec=[(1., 0.), (0., 1.)])
rm = KSpace(lat)
rm.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': (t + delta) / 2},
                {'i': 1, 'j': 0, 'R': (1, 0), 't': (t - delta) / 2}])
rm.set_onsite({'a': m, 'b': -m})
cells = 400
ham_rm = rm.finite_ham((cells, 1), periodic=True)
der_rm = rm.finite_derivatives((cells, 1), 'xxx', periodic=True)
omega_rm = np.linspace(1.2, 1.9, 8)  # inside the band, away from its edges at 1.0 and 2.09
eta_rm = 0.02
velocity = np.array([sum_over_states(ham_rm, der_rm, 'xxx', w, -w, eta_rm, cells) for w in omega_rm]).real
length = optics.shift_current(rm, omega_rm, eta=eta_rm, nk=(20000, 1))
print('velocity / length gauge: {:.3f} to {:.3f}'.format(np.min(velocity / length), np.max(velocity / length)))
assert np.allclose(velocity / length, 1, rtol=1e-6, atol=0.02)

# %%
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8))
ax1.plot(omega, shift_exact.real, 'k-', label='eigenstates')
ax1.plot(omega, shift.real, 'o', color='C0', label='KPM, $M = 128$')
ax1.set_title(r'shift current, Re $\sigma^{yyy}(\omega, -\omega)$', fontsize=10)
ax2.plot(omega, np.abs(shg_exact), 'k-', label='eigenstates')
ax2.plot(omega, np.abs(shg), 'o', color='C1', label='KPM, $M = 128$')
ax2.set_title(r'second harmonic, $|\sigma^{yyy}(\omega, \omega)|$', fontsize=10)
ax3.plot(omega_rm, length, 'k-', label='length gauge (optics.shift_current)')
ax3.plot(omega_rm, velocity, 'o', color='C2', label='velocity gauge')
ax3.set_title(r'Rice-Mele, $\sigma^{xxx}(\omega, -\omega)$, $\eta = 0.02t$', fontsize=10)
for ax in (ax1, ax2, ax3):
    ax.set_xlabel(r'$\hbar\omega/t$')
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
