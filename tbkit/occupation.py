"""
Occupation of single-particle states: the Fermi-Dirac distribution and the
Fermi level that holds a given number of electrons, at zero or finite
temperature. Used by :class:`tbkit.system.System` (a finite spectrum) and
:class:`tbkit.kspace.KSpace` (a Brillouin-zone mesh, with weights).

Energies and temperatures are in the same units (:math:`k_B = 1`). Each
state holds one electron: for spin-degenerate levels of a spinless model,
count two electrons per level.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

import tbkit.error_handling as error_handling


def fermi_dirac(energies: ArrayLike, mu: float, temperature: float = 0.) -> NDArray[np.float64]:
    r'''
    Get the Fermi-Dirac occupations

    .. math::

        f(E) = \frac{1}{e^{(E-\mu)/T} + 1}\, ,

    the step :math:`\Theta(\mu - E)` at :math:`T = 0` (with :math:`f = 1/2`
    exactly at :math:`E = \mu`).

    Parameters
    ----------
    energies : Array of real energies (for complex ones, the real part is used)
    mu : Real number
        Chemical potential.
    temperature : Positive real number or zero, default 0

    Returns
    -------
    f : Real ndarray, same shape as *energies*
    '''
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real_zero(temperature, 'temperature')
    energies = np.asarray(energies).real
    if temperature == 0:
        return np.heaviside(mu - energies, 0.5)
    x = mu - energies
    x /= temperature
    return expit(x, out=x)


def fermi_level(
    energies: ArrayLike, n_electrons: float, temperature: float = 0.,
    weights: ArrayLike | None = None,
) -> float:
    r'''
    Get the Fermi level :math:`\mu` at which :math:`\sum_n w_n f(E_n) = N_e`.

    At :math:`T = 0` with a gap above the last occupied level, :math:`\mu` is
    placed midway in that gap (one unit above the top level if every level
    is filled); if the last electrons only partly fill a (degenerate)
    level, :math:`\mu` is that level's energy, where *fermi_dirac* gives
    each state :math:`f = 1/2` -- the electron count is then exact only for
    a half-filled shell. For partly filled degenerate shells, use a small
    temperature.

    Parameters
    ----------
    energies
        Array of real energies, any shape (e.g. *System.en*, or
        the bands of *KSpace.mesh_bands*).
    n_electrons : Positive real number or zero
        Number of electrons
        :math:`N_e` (per unit cell, with the weights of a k-mesh).
    temperature : Positive real number or zero, default 0
    weights : Array of positive reals, same shape as *energies*
        Default value None (all 1). Weight of each level (e.g. 1/nk on a k-mesh).

    Returns
    -------
    mu : Real number
    '''
    energies = np.asarray(energies).real.ravel()
    error_handling.ndarray_empty(energies, 'energies')
    n = len(energies)
    if weights is None:
        w0, total = 1., float(n)
    else:
        weights = np.asarray(weights, dtype='f8').ravel()
        error_handling.weights(weights, n)
        w0, total = weights[0], weights.sum()
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.electrons(n_electrons, total)
    tol = 1e-9 * max(1., total)
    if weights is None or weights.min() == weights.max():
        # equal weights: the m-th level of the cumulative weight (m + 1) w0
        # is the m-th smallest energy, an O(n) selection with no full sort
        def index(x: float) -> int:
            return min(max(int(np.ceil(x / w0)) - 1, 0), n)

        def cum(m: int) -> float:
            return (m + 1) * w0

        def levels(*ms: int) -> list[float]:
            ks = sorted({min(m, n - 1) for m in ms})
            part = np.partition(energies, ks)
            return [float(part[min(m, n - 1)]) for m in ms]
        en, w = energies, None
    else:
        order = np.argsort(energies)
        en, w = energies[order], weights[order]
        cumw = np.cumsum(w)

        def index(x: float) -> int:
            return int(np.searchsorted(cumw, x))

        def cum(m: int) -> float:
            return float(cumw[m])

        def levels(*ms: int) -> list[float]:
            return [float(en[min(m, n - 1)]) for m in ms]
    if temperature == 0:
        if n_electrons <= tol:
            return float(energies.min() - 1.)
        m = min(index(n_electrons - tol), n - 1)
        if abs(cum(m) - n_electrons) > tol:
            # a partly filled level
            return levels(m)[0]
        if m == n - 1:
            # every level filled
            return float(energies.max() + 1.)
        e_m, e_next = levels(m, m + 1)
        if e_next - e_m <= 1e-12 + 1e-5 * abs(e_m):
            # the next level is degenerate with the last occupied one
            return e_m
        return (e_m + e_next) / 2
    # mu lies between the levels where the cumulative weight reaches
    # n_electrons -+ tol, give or take 25 T (50 T past the ends of the
    # spectrum); levels more than 36 T below (above) that bracket are filled
    # (empty) to within 1e-16
    pad, end, cut = 25. * temperature, 50. * temperature, 36. * temperature
    m1, m2 = index(n_electrons - tol), index(n_electrons + tol)
    e1, e2 = levels(m1, m2)
    e_min, e_max = float(energies.min()), float(energies.max())
    lo = e1 - (pad if m1 else end)
    hi = e2 + pad if m2 < n else e_max + end
    if w is None:
        wx = None
        if lo - cut <= e_min and hi + cut >= e_max:
            x, target = energies / temperature, n_electrons / w0
        else:
            below = energies <= lo - cut
            x = energies[~below & (energies < hi + cut)] / temperature
            target = n_electrons / w0 - np.count_nonzero(below)
    else:
        i, j = np.searchsorted(en, [lo - cut, hi + cut])
        x, wx = en[i:j] / temperature, w[i:j]
        target = n_electrons - float(w[:i].sum())
    return temperature * _solve_fermi(x, wx, target, lo / temperature, hi / temperature,
                                      1e-14 / temperature, check=(m1 == 0, m2 == n))


def _solve_fermi(
    x: NDArray[np.float64], wx: NDArray[np.float64] | None, target: float,
    lo: float, hi: float, xtol: float, check: tuple[bool, bool],
) -> float:
    r'''
    Private function. The root :math:`u` of
    :math:`g(u) = \sum_i w_i\, \sigma(u - x_i) - N` in :math:`[lo, hi]`
    (:math:`\sigma` = *expit*, all :math:`w_i = 1` for *wx* None), by Newton
    steps safeguarded with bisection. As :math:`|g''| \le g'`, the error
    after a Newton step :math:`s` is below :math:`s^2/2`: stop when that
    is below *xtol*. :math:`g(lo) < 0 < g(hi)` is checked only at the ends
    flagged by *check* (elsewhere it holds by construction): no electrons
    raise a ValueError, a full spectrum gives *hi*.
    '''
    buf = np.empty_like(x)

    def g(u: float) -> tuple[float, float]:
        f = expit(np.subtract(u, x, out=buf), out=buf)
        if wx is None:
            nf = float(f.sum())
            return nf - target, nf - float(f @ f)
        wf = wx * f
        nf = float(wf.sum())
        return nf - target, nf - float(wf @ f)

    if check[0] and g(lo)[0] > 0:
        raise ValueError('f(a) and f(b) must have different signs')
    if check[1] and g(hi)[0] <= 0:
        # every level filled (to rounding)
        return hi
    u = (lo + hi) / 2
    while True:
        val, der = g(u)
        if val < 0:
            lo = u
        else:
            hi = u
        if abs(val) < der * (hi - lo):
            # the Newton step stays inside the bracket
            step = val / der
            u -= step
            if step * step <= 2 * xtol or abs(step) <= 4e-16 * abs(u):
                return u
        else:
            u = (lo + hi) / 2
            if hi - lo <= 2 * xtol + 4e-16 * abs(u):
                return u
