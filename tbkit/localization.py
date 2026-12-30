r'''
Localization lengths of disordered quasi-1D strips by the transfer matrix
(MacKinnon and Kramer 1981, 1983).

The amplitudes :math:`A_i` on the slices of a strip obey

.. math::

    \sum_{l=1}^{l_0}\left(V_l^\dagger A_{i-l} + V_l A_{i+l}\right) + h_i A_i = E\,A_i\, ,

with :math:`h_i = h_0 + \mathrm{diag}(\epsilon_i)`, so that
:math:`A_{i+l_0} = -V_{l_0}^{-1}[\dots]` is propagated slice by slice. The
Lyapunov exponents of the product of transfer matrices are the averaged
logarithms of the diagonal of R in a QR factorization repeated along the
strip; at a real energy they come in pairs :math:`\pm\gamma`, and the
smallest positive one sets the localization length
:math:`\lambda_M = 1/\gamma_{\min}` of a strip of cross-section *M*.

*scaling_fit* gets the critical disorder and the exponent of the
localization length from such data at several sizes (Slevin and Ohtsuki
1999), and *level_spacing_ratio* measures the level statistics of finite
samples.
'''
from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np
import scipy.linalg as LA
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaincc

import tbkit.error_handling as error_handling
from tbkit.fitting import _least_squares


class Lyapunov(NamedTuple):
    r'''
    Result of *lyapunov_exponents*, one row per energy:

    * **exponents** -- Real ndarray, shape (n_e, l0*m). The positive
      Lyapunov exponents per slice, in decreasing order.
    * **error** -- Real ndarray, shape (n_e,). Standard error of the
      smallest one, from the scatter of its means over *n_chunks*
      consecutive pieces of the strip.
    * **localization_length** -- Real ndarray, shape (n_e,).
      :math:`\lambda = 1/\gamma_{\min}`, in slices.
    * **length_error** -- Real ndarray, shape (n_e,). Standard error of
      *localization_length*.
    '''
    exponents: NDArray[np.float64]
    error: NDArray[np.float64]
    localization_length: NDArray[np.float64]
    length_error: NDArray[np.float64]


def lyapunov_exponents(
    h0: ArrayLike, v, energies: ArrayLike, disorder: float = 0., n_slices: int = 10000,
    n_warmup: int = 200, n_chunks: int = 20, qr_every: int = 1, seed=None,
) -> Lyapunov:
    r'''
    Get the Lyapunov exponents and the localization length of a long strip
    with uniform onsite disorder (the transfer-matrix method of MacKinnon
    and Kramer), without building its Hamiltonian: every slice is drawn,
    used and discarded.

    Parameters
    ----------
    h0 : Hermitian matrix, shape (m, m)
        Hamiltonian of one slice of the clean strip (e.g. from
        *transport.lead_from_kspace*, or the ``ham`` of a *System* of the
        cross-section).
    v : Matrix of shape (m, m), or array of shape (l0, m, m)
        Coupling :math:`V_1 = H_{i,i+1}` to the next slice, or the couplings
        :math:`[V_1, \dots, V_{l_0}]` to the next :math:`l_0` slices. The
        last one must be invertible: group several cells into one slice if
        it is not (e.g. a zigzag ribbon).
    energies : Real number or array
        Several energies are propagated along the same strip (the same
        disorder), which correlates their errors.
    disorder : Positive real or zero, default 0
        Width *W*: onsite energies uniform in :math:`[-W/2, W/2]`,
        independent on every site of every slice.
    n_slices : Positive integer, default 10000
        Slices averaged over (rounded down to a multiple of
        ``n_chunks * qr_every``). The relative error of
        :math:`\gamma_{\min}` decreases as :math:`1/\sqrt{n\gamma_{\min}}`.
    n_warmup : Positive integer or zero, default 200
        Slices propagated first, to align the random initial basis.
    n_chunks : Integer, at least 2, default 20
        Pieces of the strip for the error estimate.
    qr_every : Positive integer, default 1
        Slices between two QR factorizations, which must keep
        :math:`e^{q(\gamma_1-\gamma_{\min})}` well below :math:`10^{16}`.
    seed : Integer or None, default None
        Seed of the disorder and of the initial basis.

    Returns
    -------
    result : :class:`Lyapunov`

    Examples
    --------
    Example usage::

        res = lyapunov_exponents([[0.]], [[1.]], [0.5, 1.], disorder=1., n_slices=10 ** 5)
        res.localization_length   # about 24 (4 - E^2) / W^2 sites (Thouless)
    '''
    h0 = np.atleast_2d(np.asarray(h0, dtype='c16'))
    error_handling.square_matrix(h0, 'h0')
    error_handling.hermitian_dense(h0)
    v = np.asarray(v, dtype='c16')
    vs = list(v) if v.ndim == 3 else [np.atleast_2d(v)]
    for c in vs:
        error_handling.lead(h0, c)
    error_handling.invertible_coupling(vs[-1])
    error_handling.frequencies(energies, 'energies')
    energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
    error_handling.positive_real_zero(disorder, 'disorder')
    error_handling.positive_int(n_slices, 'n_slices')
    error_handling.positive_int_zero(n_warmup, 'n_warmup')
    error_handling.positive_int(qr_every, 'qr_every')
    error_handling.transfer_chunks(n_chunks, n_slices, qr_every)

    # real slices are propagated in real arithmetic, on a real basis
    real = not (h0.imag.any() or np.any([c.imag for c in vs]))
    if real:
        h0, vs = h0.real, [c.real for c in vs]
    m, l0, n_e = len(h0), len(vs), len(energies)
    k = l0 * m
    rng = np.random.default_rng(seed)
    # the rows of the state hold A_{i+l0-1}, ..., A_{i-l0} (blocks of m), so
    # the equation at slice i is one product with [V_{l0-1} .. V_1 h0 V_1^+ .. V_l0^+]
    lu = LA.lu_factor(vs[-1])
    row = np.hstack(vs[-2::-1] + [h0] + [c.conj().T for c in vs])
    prop = LA.lu_solve(lu, row)
    inv = LA.lu_solve(lu, np.eye(m))
    # both parts are drawn in any case: the disorder of a seed does not depend on the arithmetic
    start = rng.standard_normal((2 * k, k)) + 1j * rng.standard_normal((2 * k, k))
    q0, _ = LA.qr(start.real if real else start, mode='economic')
    q = np.tile(q0, n_e)            # one basis per energy, side by side
    shift = np.repeat(energies, k)
    mid = slice((l0 - 1) * m, l0 * m)
    n_warmup = qr_every * -(-n_warmup // qr_every)
    chunk_len = n_slices // (n_chunks * qr_every) * qr_every
    logs = np.zeros((n_e, k))
    ends = []
    for i in range(n_warmup + chunk_len * n_chunks):
        eps = disorder * (rng.random(m) - 0.5)
        top = prop @ q + inv @ ((eps[:, None] - shift) * q[mid])
        q = np.vstack([-top, q[:-m]])
        if (i + 1) % qr_every:
            continue
        for e in range(n_e):
            q[:, e * k:(e + 1) * k], r = LA.qr(q[:, e * k:(e + 1) * k], mode='economic', check_finite=False)
            if i >= n_warmup:
                logs[e] += np.log(np.abs(np.diag(r)))
        if i >= n_warmup and (i + 1 - n_warmup) % chunk_len == 0:
            ends.append(logs[:, -1].copy())
    n = chunk_len * n_chunks
    means = np.diff(np.vstack([np.zeros(n_e)] + ends), axis=0) / chunk_len
    gammas = logs / n
    error = means.std(axis=0, ddof=1) / np.sqrt(n_chunks)
    length = 1 / gammas[:, -1]
    return Lyapunov(gammas, error, length, error * length ** 2)


def level_spacing_ratio(energies: ArrayLike, window: float = 0.4) -> NDArray[np.float64]:
    r'''
    Get the mean ratio of consecutive level spacings,
    :math:`r_n = \min(s_n, s_{n+1})/\max(s_n, s_{n+1})` with
    :math:`s_n = E_{n+1} - E_n`, which needs no unfolding of the spectrum
    (Oganesyan and Huse 2007). Its average is 0.5307 for the extended states
    of a real Hamiltonian (GOE) and :math:`2\ln 2 - 1 \approx 0.3863` for
    localized ones (Poisson).

    Parameters
    ----------
    energies : Real array, shape (..., n)
        Energy levels, one spectrum per row (e.g. one per disorder sample),
        in any order.
    window : Real number in (0, 1], default 0.4
        Fraction of the levels used, at the centre of the spectrum.

    Returns
    -------
    ratio
        Real ndarray, shape (...). The mean over the levels of each
        spectrum. Two zero spacings in a row (a degenerate level) count as
        a ratio of 0.

    Examples
    --------
    Example usage::

        r = level_spacing_ratio(energies)         # shape (n_samples, n)
        r.mean(), r.std(ddof=1) / np.sqrt(len(r))
    '''
    en = np.asarray(energies)
    error_handling.level_window(en, window)
    n = en.shape[-1]
    en = np.sort(en, axis=-1)[..., int(n * (1 - window) / 2):int(n * (1 + window) / 2)]
    s = np.diff(en, axis=-1)
    small, large = np.minimum(s[..., 1:], s[..., :-1]), np.maximum(s[..., 1:], s[..., :-1])
    return np.mean(small / np.where(large > 0, large, 1.), axis=-1)


class ScalingFit(NamedTuple):
    r'''
    Result of *scaling_fit*:

    * **w_c** -- Critical disorder :math:`W_c`.
    * **nu** -- Critical exponent :math:`\nu`.
    * **y** -- Irrelevant exponent, negative (nan without corrections to
      scaling).
    * **w_c_interval**, **nu_interval**, **y_interval** -- Bootstrap
      confidence intervals (low, high).
    * **coefficients** -- Real ndarray, shape (order_irrelevant + 1,
      order + 1). The :math:`a_{ij}`; ``coefficients[0, 0]`` is the critical
      value of the fitted quantity.
    * **chi2** -- Sum of the squared residuals divided by the errors.
    * **dof** -- Number of data minus number of fitted parameters.
    * **goodness** -- Probability that :math:`\chi^2` is at least this large
      if the model holds and the errors are right. A value under about 0.05
      rejects the fit: its intervals mean nothing.
    * **disorder_coefficients** -- Real ndarray, shape (order_disorder,). The
      :math:`b_n` of the scaling variable, :math:`b_1 = 1` first.
    '''
    w_c: float
    nu: float
    y: float
    w_c_interval: tuple[float, float]
    nu_interval: tuple[float, float]
    y_interval: tuple[float, float]
    coefficients: NDArray[np.float64]
    chi2: float
    dof: int
    goodness: float
    disorder_coefficients: NDArray[np.float64] = np.ones(1)

    def evaluate(self, sizes: ArrayLike, disorder: ArrayLike, corrections: bool = True) -> NDArray[np.float64]:
        r'''
        Get the fitted function.

        Parameters
        ----------
        sizes, disorder : Real numbers or arrays
            Sizes *M* and disorder strengths *W*, broadcast together.
        corrections : Boolean, default True
            False leaves out the irrelevant terms :math:`i > 0`. What
            remains depends on :math:`u(W)M^{1/\nu}` only.

        Returns
        -------
        values
            Real ndarray, of the broadcast shape.
        '''
        error_handling.boolean(corrections, 'corrections')
        m, w = np.broadcast_arrays(np.asarray(sizes, dtype='f8'), np.asarray(disorder, dtype='f8'))
        u = np.polynomial.polynomial.polyval(w - self.w_c, np.append(0., self.disorder_coefficients))
        x = u * m ** (1 / self.nu)
        out = np.polynomial.polynomial.polyval(x, self.coefficients[0])
        if corrections:
            for i, row in enumerate(self.coefficients[1:], start=1):
                out = out + m ** (i * self.y) * np.polynomial.polynomial.polyval(x, row)
        return out


def scaling_fit(
    sizes: ArrayLike, disorder: ArrayLike, values: ArrayLike, errors: ArrayLike, order: int = 3,
    order_irrelevant: int = 0, n_bootstrap: int = 200, confidence: float = 0.95, seed=None,
    order_disorder: int = 1,
) -> ScalingFit:
    r'''
    Fit finite-size data across a transition to one-parameter scaling with
    corrections (Slevin and Ohtsuki 1999),

    .. math::

        \Lambda(M, W) = \sum_{i=0}^{n_I}\sum_{j=0}^{n_R} a_{ij}\,
        \left[u(W)\,M^{1/\nu}\right]^j M^{iy}\, ,\qquad y < 0\, ,\qquad
        u(W) = (W - W_c) + \sum_{n=2}^{m_R} b_n (W - W_c)^n\, ,

    by least squares, weighted with the errors of the data. The curves of
    all sizes cross at :math:`W_c`, up to the irrelevant terms
    :math:`i > 0`, which vanish at large sizes.

    Parameters
    ----------
    sizes : Real array
        Sizes *M*, broadcast with *disorder* (``sizes[:, None]`` for a
        grid sizes x disorder).
    disorder : Real array
        Disorder strengths *W* (or any other driving parameter), broadcast
        with *sizes*. :math:`W_c` is searched for within their range.
    values : Real array
        The dimensionless quantity :math:`\Lambda`, of the broadcast shape:
        :math:`\lambda_M/M` from *lyapunov_exponents*, its logarithm, or a
        mean *level_spacing_ratio*.
    errors : Real array or number
        Standard errors of *values*, taken as absolute: they set the
        intervals and the goodness of fit.
    order : Positive integer, default 3
        Order :math:`n_R` of the polynomials. Raise it, or narrow the range
        of *disorder*, if the goodness of fit is poor.
    order_irrelevant : Positive integer or zero, default 0
        Order :math:`n_I` in the irrelevant variable :math:`M^y`. 0 for
        pure one-parameter scaling; 1 needs at least three sizes, and
        precise data.
    n_bootstrap : Integer, at least 2, default 200
        Synthetic data sets (the fitted function plus Gaussian noise of the
        given errors) refitted for the intervals.
    confidence : Real number in (0, 1), default 0.95
        Probability content of the intervals.
    seed : Integer or None, default None
        Seed of the synthetic data.
    order_disorder : Positive integer, default 1
        Order :math:`m_R` of the scaling variable :math:`u` in
        :math:`W - W_c`. Above 1 for data over a wide range of *W*: terms
        in :math:`b_n` do not grow with *M* as those in :math:`a_{ij}` do.

    Returns
    -------
    fit : :class:`ScalingFit`

    Notes
    -----
    The intervals hold the statistical error only. Compare fits that leave
    out the smallest sizes, or change the orders, for the systematic one.
    :math:`\nu` is searched for in [0.05, 20] and *y* in [-20, -0.01].

    Examples
    --------
    Example usage::

        fit = scaling_fit(sizes[:, None], disorders, ratio, ratio_err, seed=0)   # ratio[size, disorder]
        fit.w_c, fit.w_c_interval, fit.nu, fit.nu_interval, fit.goodness
    '''
    error_handling.positive_int(order, 'order')
    error_handling.positive_int_zero(order_irrelevant, 'order_irrelevant')
    error_handling.positive_int(order_disorder, 'order_disorder')
    error_handling.bootstrap(n_bootstrap, confidence)
    n_exp = 3 if order_irrelevant else 2      # W_c, 1 / nu and y
    n_lin = n_exp + order_disorder - 1        # then b_2, b_3, ... and the a_ij
    n_par = n_lin + (order + 1) * (order_irrelevant + 1)
    m, w, val, err = error_handling.scaling_data(sizes, disorder, values, errors, n_par, n_exp)

    # sizes relative to the smallest and disorder relative to its range, for conditioning
    m0, w0, span = float(m.min()), float(w.min()), float(np.ptp(w))
    log_m, t = np.log(m / m0), (w - w0) / span
    powers = np.arange(order + 1)
    powers_u = np.arange(1, order_disorder + 1)

    def basis(q):
        u = (t - q[0])[:, None] ** powers_u @ np.append(1., q[n_exp:n_lin])
        x = u * np.exp(q[1] * log_m)
        psi = np.exp(np.outer(log_m, np.arange(order_irrelevant + 1)) * (q[2] if order_irrelevant else 0.))
        return x, x[:, None] ** powers, psi

    def design(q):
        _, xj, psi = basis(q)
        return (psi[:, :, None] * xj[:, None, :]).reshape(len(m), -1) / err[:, None]

    def jacobian(p):
        x, xj, psi = basis(p)
        a = p[n_lin:].reshape(order_irrelevant + 1, order + 1)
        slope = np.sum(psi * (xj[:, :-1] @ (a[:, 1:] * powers[1:]).T), axis=1)
        s, grow = (t - p[0])[:, None], np.exp(p[1] * log_m) * slope
        cols = [-grow * (s ** (powers_u - 1) @ (powers_u * np.append(1., p[n_exp:n_lin]))), x * log_m * slope]
        if order_irrelevant:
            cols.append(log_m * np.sum(np.arange(order_irrelevant + 1) * psi * (xj @ a.T), axis=1))
        cols += list((s ** powers_u[1:]).T * grow)
        return np.hstack([np.stack(cols, axis=1) / err[:, None], design(p)])

    low = np.full(n_par, -np.inf)
    high = np.full(n_par, np.inf)
    low[:n_exp], high[:n_exp] = [0., 0.05, -20.][:n_exp], [1., 20., -0.01][:n_exp]

    def fit(data, start):
        return _least_squares(lambda p: design(p) @ p[n_lin:] - data / err, jacobian, start, len(m),
                              bounds=(low, high))

    # the model is linear in a_ij: scan the other parameters for the start
    best = np.inf
    for q in product(np.linspace(0.05, 0.95, 19), 1 / np.array([0.4, 0.7, 1., 1.5, 2.5, 4.]),
                     *[[-0.5, -1.5, -4.]] * (n_exp - 2)):
        q = q + (0.,) * (order_disorder - 1)
        mat = design(q)
        a = np.linalg.lstsq(mat, val / err, rcond=None)[0]
        cost = np.sum((mat @ a - val / err) ** 2)
        if cost < best:
            best, start = cost, np.concatenate([q, a])
    p, _, chi2, dof, _ = fit(val, start)

    rng = np.random.default_rng(seed)
    model = design(p) @ p[n_lin:] * err
    boot = np.array([fit(model + err * rng.standard_normal(len(m)), p)[0][:n_exp] for _ in range(n_bootstrap)])
    tail = 50 * (1 - confidence)
    lo, hi = np.percentile(boot, [tail, 100 - tail], axis=0).tolist()

    y, y_interval = (float(p[2]), (lo[2], hi[2])) if order_irrelevant else (np.nan, (np.nan, np.nan))
    i, j = np.indices((order_irrelevant + 1, order + 1))
    coef = p[n_lin:].reshape(i.shape) / span ** j * m0 ** (-j * p[1] - (i * y if order_irrelevant else 0.))
    return ScalingFit(w0 + span * float(p[0]), float(1 / p[1]), y, (w0 + span * lo[0], w0 + span * hi[0]),
                      (1 / hi[1], 1 / lo[1]), y_interval, coef, chi2, dof, float(gammaincc(dof / 2, chi2 / 2)),
                      np.append(1., p[n_exp:n_lin]) / span ** (powers_u - 1))
