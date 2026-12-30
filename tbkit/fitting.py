r'''
Fit the parameters of a model to reference bands (DFT, ARPES, Wannier90, ...).

*fit_bands* minimizes the weighted squared differences between the bands
of a **KSpace** and the reference energies,

.. math::

    \chi^2(p) = \sum_{\mathbf{k}, n} w_{n\mathbf{k}}^2
    \left[E_n(\mathbf{k}; p) - E^{\mathrm{ref}}_{n\mathbf{k}}\right]^2\, ,

with the derivatives of the energies from the Hellmann-Feynman theorem,
:math:`\partial_p E_n = \langle u_n|\partial_p H - E_n\,\partial_p S|u_n\rangle`
(*S* the overlap matrix of a non-orthogonal basis, normalized states
:math:`\langle u_n|S|u_n\rangle = 1`).
'''
from __future__ import annotations

import copy
from typing import Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares, linear_sum_assignment

import tbkit.error_handling as error_handling
from tbkit.kspace import KSpace

_STEP = 6e-6  # relative step of the central differences, about eps^(1/3)


class BandFit(NamedTuple):
    r'''
    Result of *fit_bands*:

    * **params** -- Dictionary {name: value}. The fitted parameters.
    * **errors** -- Dictionary {name: standard error}, the square roots of
      the diagonal of *covariance*.
    * **covariance** -- Real ndarray, shape (n_params, n_params), in the
      order of *params*: :math:`(J^TJ)^{-1}\chi^2/N_{\mathrm{dof}}`, with
      *J* the Jacobian of the weighted residuals. The scale of the errors
      is thus estimated from the scatter of the residuals; if the weights
      are the inverse standard errors of the energies, divide by
      ``chi2 / dof`` to use those instead. Infinite if the bands do not
      determine every parameter, or if there are no more energies than
      parameters.
    * **rms** -- Real ndarray, shape (n_bands,). Root-mean-square
      difference with each reference band, without the weights.
    * **chi2** -- Weighted sum of the squared residuals.
    * **dof** -- Number of energies with a nonzero weight (twice that for
      complex energies), minus the number of parameters.
    * **converged** -- False if the evaluations ran out first.
    * **model** -- **KSpace** with the fitted parameters.
    '''
    params: dict[str, float]
    errors: dict[str, float]
    covariance: NDArray[np.float64]
    rms: NDArray[np.float64]
    chi2: float
    dof: int
    converged: bool
    model: KSpace


def fit_bands(
    model: KSpace | Callable[..., KSpace], params: dict[str, float], k_points: ArrayLike,
    energies: ArrayLike, weights: ArrayLike | None = None, bands: list[int] | None = None,
    bounds: dict[str, tuple[float, float]] | None = None, follow: bool = False,
) -> BandFit:
    r'''
    Fit the parameters of a model to reference bands, by nonlinear least
    squares.

    The minimum found is the one closest to the start, so start from
    plausible values: bands often do not depend on the sign of a hopping,
    for instance. Energies are compared in increasing order at each
    k-point, so the reference ones must be sorted too, unless the bands are
    followed through their crossings (*follow*). The complex energies of a
    non-Hermitian model are in any order: at each k-point they are paired so
    that the sum of the squared distances is the smallest.

    Parameters
    ----------
    model : **KSpace**, or function returning one
        A **KSpace** whose hoppings are value functions of the
        fitted parameters (see *KSpace.set_hopping*); it is not modified.
        Or a function ``model(**params)`` that builds the **KSpace**, for
        parameters that are not in a value function: onsite energies,
        overlaps, Slater-Koster integrals (*slater_koster.sk_kspace*).
    params : Dictionary {name: real number}
        The parameters to fit and their starting values. The other
        parameters of a **KSpace** keep the values of *set_params*.
    k_points : Real array, shape (nk, dim)
        k-points of the reference (as in *KSpace.get_bands*).
    energies : Real array, shape (nk, n_bands)
        Reference energies, sorted in increasing order at each k-point.
        With *follow*, one column per connected band instead. Complex, in any
        order, for a non-Hermitian model.
    weights : Real array, default None
        Nonnegative weights :math:`w_{n\mathbf{k}}` of the residuals
        (e.g. inverse standard errors), of a shape that broadcasts to that
        of *energies*: (nk, 1) for one per k-point, (n_bands,) for one per
        band. An energy of weight 0 is ignored. Default: 1.
    bands : List of integers, default None
        The bands of the model that face the columns of *energies*, in
        increasing order (0 the lowest). Default: all of them. Not for a
        non-Hermitian model, whose reference may have fewer bands than it.
    bounds : Dictionary {name: (low, high)}, default None
        Limits of some of the parameters, -inf or inf for none on one side.
        The starting value must lie strictly between them. The *errors*
        mean nothing for a parameter that ends at a limit.
    follow : Boolean, default False
        Follow the bands of the model through their crossings by the overlap
        of the eigenvectors of consecutive k-points. *k_points* must then be
        a continuous path, with steps short against the avoided crossings;
        *bands*, and the columns of *energies*, are in increasing energy at
        the first k-point (which should not be a crossing).

    Returns
    -------
    fit : **BandFit**

    Notes
    -----
    The derivatives of *H* and *S* are central differences, which are
    exact to rounding for parameters that enter linearly, such as hopping
    amplitudes. In a degenerate level the Hellmann-Feynman matrix is
    diagonalized, parameter by parameter: its eigenvalues are the slopes
    of the levels as that parameter increases. The energies of a
    non-Hermitian model have no derivative at an exceptional point: leave
    such k-points out of the reference.

    Examples
    --------
    Example usage::

        gra.set_hopping([{'n': 1, 't': lambda si, sj, t: t},
                         {'n': 2, 't': lambda si, sj, t2: t2}])
        fit = fit_bands(gra, {'t': -2.5, 't2': 0.}, ks, energies)
        fit.params, fit.errors, fit.rms
        fit.model.plot_bands()

        # Slater-Koster integrals: a function that builds the model
        def model(e_p, pps, ppp):
            return sk_kspace(lat, {'a': ['px', 'py']}, {1: {'pp_sigma': pps, 'pp_pi': ppp}}, onsite={'a': e_p})
        fit = fit_bands(model, {'e_p': 0., 'pps': 1., 'ppp': -0.5}, ks, energies)
    '''
    error_handling.fit_params(params)
    names = list(params)
    x0 = np.array([params[name] for name in names], dtype='f8')
    build: Callable[..., KSpace]
    if isinstance(model, KSpace):
        error_handling.fit_value_params(names, [h[3] for h in model._hop_values])
        base = model

        def build(**p):
            ks = copy.copy(base)
            ks.params = {**base.params, **p}
            return ks
    else:
        error_handling.fit_callable(model)
        build = model

    def at(x) -> KSpace:
        return build(**dict(zip(names, map(float, x))))

    first = at(x0)
    error_handling.fit_kspace(first, KSpace)
    first._check_static()
    error_handling.boolean(follow, 'follow')
    limits = error_handling.fit_bounds(bounds, params)
    hermitian = first.is_hermitian()
    if follow or bands is not None:
        error_handling.hermitian_model(hermitian)
    k = np.asarray(k_points)
    error_handling.ks(k, first.dim)
    ref = np.asarray(energies)
    error_handling.fit_energies(ref, len(k), sort=hermitian and not follow, real=hermitian)
    if hermitian:
        bands = list(range(first.norb)) if bands is None else bands
        error_handling.fit_band_list(bands, first.norb, ref.shape[1])
    else:
        error_handling.fit_band_number(first.norb, ref.shape[1])
    w = np.ones(ref.shape) if weights is None else np.asarray(weights)
    error_handling.fit_weights(w, ref.shape)
    w = np.broadcast_to(w, ref.shape)

    def pairs(en):
        # the bands of the model that face the columns of the reference
        return np.array(bands)[None] if hermitian else _closest(en, ref, w)

    def bands_of(ks):
        en = _follow(ks, k)[0] if follow else ks._eigs(k)
        return np.take_along_axis(en, np.broadcast_to(pairs(en), ref.shape), axis=1)

    def parts(z):
        # real residuals: the real and the imaginary parts
        return z if hermitian else np.concatenate([z.real, z.imag])

    def residuals(x):
        return parts(w * (bands_of(at(x)) - ref)).ravel()

    def jacobian(x):
        en, slopes = _band_derivatives(at, x, k, follow)
        faced = np.broadcast_to(pairs(en), ref.shape)
        return parts(w[:, :, None] * np.take_along_axis(slopes, faced[:, :, None], axis=1)).reshape(-1, len(x))

    n_data = int(np.count_nonzero(w)) * (1 if hermitian else 2)
    x, cov, chi2, dof, converged = _least_squares(residuals, jacobian, x0, n_data, limits)
    # a copy, so that editing the result leaves the input model alone
    best = copy.deepcopy(at(x))
    rms = np.sqrt(np.mean(np.abs(bands_of(best) - ref) ** 2, axis=0))
    return BandFit(dict(zip(names, x.tolist())), dict(zip(names, np.sqrt(np.diag(cov)).tolist())),
                   cov, rms, chi2, dof, converged, best)


def _least_squares(
    residuals: Callable, jacobian: Callable, x0: NDArray[np.float64], n_data: int,
    bounds: tuple[ArrayLike, ArrayLike] = (-np.inf, np.inf),
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, int, bool]:
    r'''
    Private function. Minimize the sum of the squares of *residuals(x)*
    from *x0*, within *bounds* (lower, upper). Returns x, its covariance :math:`(J^TJ)^{-1}\chi^2/N_{dof}`
    (infinite if *J* is rank-deficient or without degrees of freedom),
    :math:`\chi^2`, the degrees of freedom (*n_data* minus the number of
    parameters) and whether it converged.
    '''
    res = least_squares(residuals, x0, jac=jacobian, bounds=bounds, x_scale='jac',
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    chi2, dof = float(2 * res.cost), n_data - len(x0)
    # unit columns: the rank must not depend on the units of the parameters
    norm = np.linalg.norm(res.jac, axis=0)
    cov = np.full((len(x0), len(x0)), np.inf)
    if dof > 0 and norm.all():
        _, s, vh = np.linalg.svd(res.jac / norm, full_matrices=False)
        if s[-1] > 1e-8 * s[0]:
            half = vh.T / s / norm[:, None]
            cov = half @ half.T * chi2 / dof
    return res.x, cov, chi2, dof, res.status > 0


def _closest(en: NDArray, ref: NDArray, w: NDArray[np.float64]) -> NDArray[np.int64]:
    '''
    Private function. At each k-point, the energies *en* (nk, norb) that face
    those of *ref* (nk, n): the pairing with the smallest sum of squares,
    weighted by *w*.
    '''
    cost = (w[:, :, None] * np.abs(ref[:, :, None] - en[:, None])) ** 2
    return np.array([linear_sum_assignment(c)[1] for c in cost])


def _follow(ks: KSpace, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    '''
    Private function. The energies and eigenvectors of *ks* along the path
    *k*, each band connected from a k-point to the next by the overlap of
    the eigenvectors. In a degenerate level the eigenvectors are turned to
    the closest ones of the previous k-point, so that the bands go straight
    through an exact crossing.
    '''
    en, v = ks._eigs(k, eigenvec=True)
    s = ks._overlaps(k) if ks._overlap_hop else None
    tol = 1e-8 * max(1e-300, np.abs(en).max())
    for p in range(1, len(k)):
        left = v[p - 1].conj().T if s is None else v[p - 1].conj().T @ s[p]
        link = left @ v[p]
        order = linear_sum_assignment(-np.abs(link) ** 2)[1]
        en[p], v[p], link = en[p][order], v[p][:, order], link[:, order]
        same = np.abs(en[p][:, None] - en[p]) < tol
        for a in np.flatnonzero(same.sum(axis=1) > 1):
            level = np.flatnonzero(same[a])
            if a == level[0]:
                u, _, wh = np.linalg.svd(link[np.ix_(level, level)].conj().T)
                v[p][:, level] = v[p][:, level] @ (u @ wh)
    return en, v


def _band_derivatives(
    at: Callable[[NDArray[np.float64]], KSpace], x: NDArray[np.float64], k: NDArray[np.float64],
    follow: bool = False,
) -> tuple[NDArray, NDArray]:
    r'''
    Private function. The energies of the model *at(x)* at the k-points *k*
    (see *_follow* with *follow*), and their derivatives with respect to
    each parameter, shape (nk, norb, len(x)), from the Hellmann-Feynman
    theorem; the slopes in a degenerate level are the eigenvalues, in
    increasing order, of the derivative projected onto it (those of the
    connected bands with *follow*). A non-Hermitian model takes the left
    eigenvectors.
    '''
    ks = at(x)
    hermitian = ks.is_hermitian()
    en, v = _follow(ks, k) if follow else ks._eigs(k, eigenvec=True)
    if hermitian:
        vh = v.conj().transpose(0, 2, 1)
    else:
        vh = np.linalg.pinv(ks._overlaps(k) @ v if ks._overlap_hop else v)
    # first and last + 1 band of every degenerate level, per k-point
    split = np.abs(np.diff(en, axis=1)) > 1e-8 * max(1e-300, np.abs(en).max())
    levels = []
    for p in np.nonzero(~split.all(axis=1))[0] if hermitian and not follow else ():
        edges = np.concatenate([[0], np.nonzero(split[p])[0] + 1, [en.shape[1]]])
        levels += [(p, a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]
    out = np.empty(en.shape + (len(x),), dtype=en.dtype)
    for n in range(len(x)):
        h = _STEP * max(1., abs(x[n]))
        plus, minus = x.copy(), x.copy()
        plus[n] += h
        minus[n] -= h
        up, down = at(plus), at(minus)
        width = plus[n] - minus[n]
        dv = (up._hams(k) - down._hams(k)) @ v / width
        if up._overlap_hop or down._overlap_hop:
            dv -= (up._overlaps(k) - down._overlaps(k)) @ (v * en[:, None, :]) / width
        slope = np.einsum('kni,kin->kn', vh, dv)
        out[:, :, n] = slope.real if hermitian else slope
        for p, a, b in levels:
            out[p, a:b, n] = np.linalg.eigvalsh(vh[p, a:b] @ dv[p][:, a:b])
    return en, out
