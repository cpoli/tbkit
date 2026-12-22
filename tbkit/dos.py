"""
Density of states from a set of eigenenergies, real-space
(:class:`tbkit.system.System`) or reciprocal-space
(:class:`tbkit.kspace.KSpace`, sampled over a k-mesh).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from math import lgamma
import os

import numpy as np
from numpy.typing import ArrayLike, NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import tbkit.error_handling as error_handling


def density_of_states(
    energies: ArrayLike,
    e_grid: ArrayLike | None = None,
    broadening: float = 0.05,
    kernel: str = 'gaussian',
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the density of states, broadened by a Gaussian or Lorentzian
    kernel of width *broadening*:

    .. math::

        \rho(E) = \sum_n g(E-E_n)\, ,\quad
        g(x) = \frac{1}{\sqrt{2\pi}\sigma}e^{-x^2/2\sigma^2}\ \text{(gaussian)}
        \ \text{or}\
        g(x) = \frac{1}{\pi}\frac{\sigma}{x^2+\sigma^2}\ \text{(lorentzian)}

    Each level contributes a kernel of unit area, so
    :math:`\int\rho(E)dE` equals the number of levels in *energies*,
    for an *e_grid* wide enough to contain the tails.

    Parameters
    ----------
    energies : Array of (real) eigenenergies
        Any shape (e.g. the
        *en* attribute of **System**, or of **KSpace** after *get_bands*
        over a k-mesh -- flattened automatically).
    e_grid : Real ndarray, default None
        Energies at which to
        evaluate the density of states. If None, a grid of 401 points
        spanning ``[min(energies)-3*broadening, max(energies)+3*broadening]``
        is used.
    broadening : Positive real number, default 0.05
        Kernel width
        :math:`\sigma`.
    kernel : String, default 'gaussian'
        'gaussian' or 'lorentzian'.

    Returns
    -------
    e_grid : Real ndarray
        The energy grid used.
    dos : Real ndarray, same shape as *e_grid*
        Density of states.
    '''
    error_handling.ndarray_empty(np.asarray(energies), 'energies')
    error_handling.positive_real(broadening, 'broadening')
    error_handling.dos_kernel(kernel)
    energies = np.asarray(energies).real.astype('f8').ravel()
    if e_grid is None:
        pad = 3 * broadening
        e_grid = np.linspace(energies.min() - pad, energies.max() + pad, 401)
    else:
        error_handling.ndarray_empty(np.asarray(e_grid), 'e_grid')
        e_grid = np.asarray(e_grid, dtype='f8')
    if kernel == 'gaussian' and _uniform_grid(e_grid, broadening):
        return e_grid, _gaussian_uniform(energies, e_grid, broadening)
    diff = e_grid[:, None] - energies[None, :]
    if kernel == 'gaussian':
        weight = np.exp(-diff**2 / (2*broadening**2)) / (broadening*np.sqrt(2*np.pi))
    else:
        weight = (broadening/np.pi) / (diff**2 + broadening**2)
    return e_grid, weight.sum(axis=1)


# Gaussian tails beyond GAUSS_CUT widths, below 1e-17 of the peak, are dropped.
GAUSS_CUT = np.sqrt(2 * np.log(1e17))


def _uniform_grid(e_grid: NDArray[np.float64], broadening: float) -> bool:
    '''
    Private function. Whether *e_grid* is a 1D grid of equally spaced
    energies (to within 1e-12 *broadening*), as from ``np.linspace``.
    '''
    if e_grid.ndim != 1 or len(e_grid) < 2 or e_grid[-1] == e_grid[0]:
        return False
    line = np.linspace(e_grid[0], e_grid[-1], len(e_grid))
    return bool(np.abs(e_grid - line).max() <= 1e-12 * broadening)


def _gaussian_terms(x: float) -> int:
    r'''
    Private function. Number of terms K of the series of
    :math:`e^{t}`, :math:`|t| \le x`, with remainder below 1e-17.
    '''
    n_terms = 1
    while n_terms * np.log(x) - lgamma(n_terms + 1) + x > np.log(1e-17):
        n_terms += 1
    return n_terms


def _gaussian_uniform(
    energies: NDArray[np.float64], e_grid: NDArray[np.float64], broadening: float,
) -> NDArray[np.float64]:
    r'''
    Private function. Gaussian density of states on a uniform grid
    :math:`E_i = E_0 + ih`, without the dense (grid x levels) array of
    *density_of_states*. Each level is written :math:`E_n = E_0 + (j_n+u_n)h`,
    :math:`j_n` the nearest grid index and :math:`|u_n| \le 1/2`; with
    :math:`m = i - j_n` and :math:`a = h^2/2\sigma^2`,

    .. math::

        e^{-(E_i-E_n)^2/2\sigma^2} = e^{-m^2a}\, e^{2mau_n}\, e^{-u_n^2a}\, .

    Only :math:`|m|\le M` (tails below 1e-17 of the peak dropped) is kept.
    When the grid resolves the Gaussian, :math:`e^{2mau_n}` is expanded in
    powers of :math:`u_n` (K terms, remainder below 1e-17): the moments
    :math:`\sum_{n\in j}e^{-u_n^2a}u_n^k` of each grid bin are convolved
    with :math:`e^{-m^2a}(2ma)^k/k!`, K histograms instead of grid x levels
    exponentials. Otherwise (:math:`M` small) each offset m is summed
    directly. Both agree with the dense sum to about 1e-15.
    '''
    n_grid = len(e_grid)
    step = (e_grid[-1] - e_grid[0]) / (n_grid - 1)
    a = step * step / (2 * broadening * broadening)
    reach = int(np.ceil(GAUSS_CUT * broadening / abs(step)))  # M
    y = (energies - e_grid[0]) / step
    j = np.rint(y)
    keep = (j >= -reach) & (j < n_grid + reach)  # levels within reach of the grid
    u = (y - j)[keep]
    j = j[keep].astype(np.int64) + reach  # bins 0 .. n_grid + 2M - 1
    n_bins = n_grid + 2 * reach
    m = np.arange(-reach, reach + 1)
    out = np.zeros(n_bins + 2 * reach)  # grid index i sits at i + 2M
    n_terms = _gaussian_terms(reach * a)
    if n_terms <= len(m):
        p = np.exp(-u * u * a)
        ker = np.exp(-m * m * a)
        for k in range(n_terms):
            out += np.convolve(np.bincount(j, p, n_bins), ker)
            p = p * u
            ker = ker * (2 * m * a) / (k + 1)
    else:
        for shift in m:
            out[:n_bins + reach + shift] += np.bincount(
                j + reach + shift, np.exp(-(shift - u) ** 2 * a), n_bins + reach + shift)
    return out[2 * reach:2 * reach + n_grid] / (broadening * np.sqrt(2 * np.pi))


def _mesh_simplices(dim: int) -> NDArray[np.int64]:
    '''
    Private function. Split each cell of a periodic *dim*-dimensional mesh
    (*dim* = 1, 2, 3) into *dim*! simplices of equal volume (segments,
    triangles, tetrahedra), all sharing the cell's main diagonal (the
    decomposition of Blochl et al.). The vertices are given as integer
    offsets from the cell's lowest corner: shape (dim!, dim+1, dim), the
    vertex m of simplex p being the sum of the first m unit vectors of
    the permutation p of the axes.
    '''
    eye = np.eye(dim, dtype=int)
    return np.array([np.cumsum([np.zeros(dim, int)] + [eye[a] for a in perm], axis=0)
                            for perm in permutations(range(dim))])


def _simplex_values(values: NDArray, offsets: NDArray[np.int64]) -> NDArray:
    '''
    Private function. Values of *values* (shape (n1, ..., n_dim, ...),
    periodic over its first dim axes) at the vertices of every simplex of
    *_mesh_simplices*: shape (dim+1, dim!, n1, ..., n_dim, ...).
    '''
    dim = offsets.shape[-1]
    axes = tuple(range(dim))
    return np.stack([np.stack([np.roll(values, tuple(-o), axis=axes) for o in simplex])
                           for simplex in offsets], axis=1)


def _sort_vertices(v: NDArray[np.float64]) -> NDArray[np.float64]:
    '''
    Private function. *v* (shape (dim+1, n), dim+1 = 2, 3 or 4) sorted
    along its first axis, by a sorting network of row minima and maxima
    (faster than ``np.sort(v, axis=0)`` for so few rows).
    '''
    rows = list(v)
    network = {2: [(0, 1)], 3: [(0, 1), (1, 2), (0, 1)],
               4: [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]}[len(rows)]
    for i, j in network:
        rows[i], rows[j] = np.minimum(rows[i], rows[j]), np.maximum(rows[i], rows[j])
    return np.array(rows)


def _pieces(v: NDArray[np.float64]) -> list[tuple[NDArray[np.float64], tuple]]:
    r'''
    Private function. The integrated density of states of each simplex
    (vertex values *v*, shape (dim+1, n), sorted along the first axis), as
    one polynomial per piece ``v[k] <= e < v[k+1]``: a list of dim pairs
    (origin, coefficients), each piece being
    ``c[0] + t * (c[1] + t * (c[2] + t * c[3]))`` (as many coefficients as
    given) in ``t = e - origin``, a coefficient being an array (one value
    per simplex) or a number. In 3D, the linear tetrahedron method of
    Blochl et al. 1994 (appendix). A piece of zero width (degenerate
    vertices) may divide by zero: it holds no energy, so it is never
    evaluated.
    '''
    dim = len(v) - 1
    with np.errstate(divide='ignore', invalid='ignore'):
        if dim == 1:
            a, b = v
            return [(a, (0., 1. / (b - a)))]
        if dim == 2:
            a, b, c = v
            ca = c - a
            return [(a, (0., 0., 1. / ((b - a) * ca))),
                    (c, (1., 0., -1. / (ca * (c - b))))]
        a, b, c, d = v
        ba, ca, da, db = b - a, c - a, d - a, d - b
        mid = 1. / (ca * da)
        return [(a, (0., 0., 0., 1. / (ba * ca * da))),
                (b, (ba * ba * mid, 3. * ba * mid, 3. * mid, -(ca + db) / ((c - b) * db) * mid)),
                (d, (1., 0., 0., 1. / (da * db * (d - c))))]


# Simplex-edge pairs evaluated at once by tetrahedron_dos (bounds its memory).
PAIR_CHUNK = 1 << 20
# Simplices per slab of the mesh, the unit of work of tetrahedron_dos's threads.
SLAB = 1 << 14
_workers = min(4, os.cpu_count() or 1)
_pool: ThreadPoolExecutor | None = None


def set_workers(workers: int) -> None:
    r'''
    Set the number of threads of *tetrahedron_dos* (default: the number of
    CPUs, at most 4). The mesh is split into fixed slabs, each processed by
    one thread (NumPy releases the GIL), and their counts are added in a
    fixed order, so the results do not depend on *workers*, not even by
    rounding.

    Parameters
    ----------
    workers : Positive integer
        Number of threads (1: no threads).
    '''
    global _workers, _pool
    error_handling.positive_int(workers, 'workers')
    _workers = workers
    if _pool is not None:
        _pool.shutdown()
        _pool = None


def _map(func, n_jobs: int) -> list:
    '''
    Private function. [func(i) for i in range(n_jobs)], in the threads of
    set_workers.
    '''
    global _pool
    if n_jobs == 1 or _workers == 1:
        return [func(i) for i in range(n_jobs)]
    if _pool is None:
        _pool = ThreadPoolExecutor(_workers)
    return list(_pool.map(func, range(n_jobs)))


def _slab_counts(
    padded: NDArray[np.float64],
    offsets: NDArray[np.int64],
    index: NDArray[np.int32],
    edges: NDArray[np.float64],
    rows: slice,
) -> NDArray[np.float64]:
    '''
    Private function. The simplices of the cells *rows* (along the first
    mesh axis) of *tetrahedron_dos*: the number of them wholly below each
    edge, counted at the first edge above them (to be accumulated), stacked
    on the fractions below each edge of the ones it cuts. *padded* holds the
    bands with each mesh axis wrapped by one point, *index* the number of
    edges below each of its values.
    '''
    dim = offsets.shape[-1]
    cells = (rows,) + tuple(slice(0, n - 1) for n in padded.shape[1:dim])

    def vertices(mesh):
        return _sort_vertices(np.array([[mesh[tuple(slice(c.start + k, c.stop + k)
                                                    for c, k in zip(cells, o))]
                                         for o in offsets[:, m]] for m in range(dim + 1)])
                              .reshape(dim + 1, -1))

    v = vertices(padded)
    # edges[index[k]:index[k+1]] lie in piece k (sorting the indices sorts
    # them as the values, which they increase with)
    index = vertices(index)
    out = np.zeros((2, len(edges) + 1))
    out[0] = np.bincount(index[-1], minlength=len(edges) + 1)
    for (lo, hi), (origin, coef) in zip(zip(index[:-1], index[1:]), _pieces(v)):
        cut = np.flatnonzero(hi > lo)
        n_cut = (hi - lo)[cut]
        bounds = np.searchsorted(np.cumsum(n_cut), np.arange(PAIR_CHUNK, n_cut.sum(), PAIR_CHUNK))
        for simplices, n in zip(np.split(cut, bounds), np.split(n_cut, bounds)):
            edge = np.repeat(lo[simplices] - np.cumsum(n) + n, n) + np.arange(n.sum())
            t = edges[edge] - np.repeat(origin[simplices], n)
            frac = np.repeat(coef[-1][simplices], n)
            for c in coef[-2::-1]:
                frac = frac * t
                if isinstance(c, np.ndarray):
                    frac += np.repeat(c[simplices], n)
                elif c:
                    frac += c
            out[1] += np.bincount(edge, frac, len(edges) + 1)
    return out[:, :-1]


def tetrahedron_dos(
    energies: ArrayLike,
    e_grid: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the density of states by the linear tetrahedron method (Jepsen and
    Andersen 1971, Lehmann and Taut 1972, Blochl et al. 1994): the bands
    are interpolated linearly inside the simplices (segments in 1D,
    triangles in 2D, tetrahedra in 3D) of a uniform mesh of the Brillouin
    zone, and the density of states of the interpolated bands is
    integrated exactly. There is no broadening: band edges and van Hove
    singularities (the logarithmic peak of the 2D square lattice, the
    :math:`\sqrt{E}` edges of 3D bands) come out sharp, and converge with
    the mesh instead of with a kernel width.

    The value at ``e_grid[i]`` is the exact average of that density of
    states over the bin between the midpoints to the neighbouring grid
    points, so a flat band (a delta function) still carries its full
    weight, in one or two bins. The normalization is that of
    *density_of_states* on the same energies: :math:`\int\rho(E)dE` equals
    the number of levels, ``energies.size``, for an *e_grid* that spans
    them all. This is the linear method, without Blochl's curvature
    correction. Complex energies (non-Hermitian bands) are replaced by
    their real part.

    Parameters
    ----------
    energies
        Real array, shape (n1, n2, ..., nbands): the bands on
        a periodic mesh of 1, 2 or 3 dimensions, ``energies[i1, i2, ..., n]``
        at the k-point :math:`\sum_d (i_d/n_d)\mathbf{b}_d` (as given by
        ``KSpace.mesh_bands(nk).reshape(*nk, norb)``).
    e_grid : Real ndarray, increasing, default None
        Energies at
        which to evaluate the density of states. If None, 401 points
        spanning the bands, with a 2% margin on each side.

    Returns
    -------
    e_grid : Real ndarray
        The energy grid used.
    dos : Real ndarray, same shape as *e_grid*
        Density of states.

    Examples
    --------
    Example usage::

        en = ks.mesh_bands((40, 40)).reshape(40, 40, ks.norb)
        e_grid, rho = dos.tetrahedron_dos(en)
    '''
    error_handling.mesh_energies(energies)
    energies = np.asarray(energies).real.astype('f8')
    dim = energies.ndim - 1
    if e_grid is None:
        span = energies.max() - energies.min()
        pad = 0.02 * (span if span > 0 else 1.)
        e_grid = np.linspace(energies.min() - pad, energies.max() + pad, 401)
    else:
        error_handling.increasing_grid(e_grid, 'e_grid')
        e_grid = np.asarray(e_grid, dtype='f8')
    offsets = _mesh_simplices(dim)
    mid = (e_grid[1:] + e_grid[:-1]) / 2
    edges = np.concatenate([[2 * e_grid[0] - mid[0]], mid, [2 * e_grid[-1] - mid[-1]]])
    # integrated density of states at the bin edges, halfway between grid
    # points, from fixed slabs of cells along the first mesh axis
    padded = np.pad(energies, [(0, 1)] * dim + [(0, 0)], mode='wrap')
    step = max(1, SLAB // (energies[0].size * len(offsets)))
    n_rows = energies.shape[0]
    index = np.searchsorted(edges, padded).astype(np.int32)
    slabs = _map(lambda s: _slab_counts(padded, offsets, index, edges,
                                        slice(s * step, min((s + 1) * step, n_rows))),
                 -(-n_rows // step))
    below, cut = np.sum(slabs, axis=0)  # fixed order: the same sums for any number of threads
    count = np.cumsum(below) + cut
    return e_grid, np.diff(count) / np.diff(edges) / len(offsets)  # 1/dim! levels per simplex


def _plot_density_of_states(
    energies: ArrayLike,
    e_grid: ArrayLike | None,
    broadening: float,
    kernel: str,
    fs: float,
    lw: float,
    figsize: tuple[float, float] | None,
) -> Figure:
    '''
    Private function. Plot *density_of_states* (shared by *Plot.dos* and
    *KSpace.plot_dos*, which validate the plotting parameters).
    '''
    e_grid, rho = density_of_states(energies, e_grid=e_grid, broadening=broadening, kernel=kernel)
    return _plot_dos_curve(e_grid, rho, fs, lw, figsize)


def _plot_dos_curve(
    e_grid: NDArray[np.float64],
    rho: NDArray[np.float64],
    fs: float,
    lw: float,
    figsize: tuple[float, float] | None,
) -> Figure:
    '''
    Private function. Plot a density of states *rho* on *e_grid*.
    '''
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(e_grid, rho, 'b', lw=lw)
    ax.fill_between(e_grid, rho, color='b', alpha=0.2)
    ax.set_xlim(e_grid[0], e_grid[-1])
    ax.set_ylim(0., None)
    ax.set_title('Density of states', fontsize=fs)
    ax.set_xlabel('$E$', fontsize=fs)
    ax.set_ylabel(r'$\rho(E)$', fontsize=fs)
    for label in ax.xaxis.get_majorticklabels():
        label.set_fontsize(fs)
    for label in ax.yaxis.get_majorticklabels():
        label.set_fontsize(fs)
    fig.set_layout_engine('tight')
    plt.draw()
    return fig
