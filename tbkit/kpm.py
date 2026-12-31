r"""
The kernel polynomial method (KPM; Silver and Roder 1994, Weisse,
Wellein, Alvermann and Fehske, Rev. Mod. Phys. 78, 275 (2006)): spectral
quantities of a large sparse Hamiltonian from its Chebyshev moments,
without diagonalizing it. The spectrum is first mapped into
:math:`(-1, 1)`, :math:`\tilde H = (H - b)/a`; then

.. math::

    \delta(E - H) = \sum_{m=0}^{M-1} c_m(E)\, T_m(\tilde H)\, ,\qquad
    c_m(E) = \frac{(2-\delta_{m0})\,g_m\,T_m(\epsilon)}{a\pi\sqrt{1-\epsilon^2}}\, ,

with :math:`\epsilon = (E-b)/a`, :math:`T_m` the Chebyshev polynomials
(computed by the recursion :math:`T_{m+1}(\tilde H)|r\rangle =
2\tilde H\,T_m(\tilde H)|r\rangle - T_{m-1}(\tilde H)|r\rangle`, one sparse
matrix-vector product each), and :math:`g_m` a kernel that damps the Gibbs
oscillations of the truncated series (Jackson: an almost Gaussian
broadening of width about :math:`\pi a/M`). Traces are estimated with a
few random-phase vectors, :math:`\mathrm{Tr}\,A \approx
\frac1R\sum_r\langle r|A|r\rangle`, whose error falls as :math:`1/\sqrt{RN}`:
the cost is :math:`O(MRN)` for :math:`N` sites, so millions of sites are
within reach.

The Hamiltonian must be Hermitian (*System.ham*, a sparse matrix).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
import os

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.sparse as sparse
from scipy.integrate import trapezoid
from scipy.sparse._sparsetools import csr_matvec, csr_matvecs
from scipy.special import jv

import tbkit.error_handling as error_handling
import tbkit.occupation as occupation


PI = np.pi
_BLOCK_WORK = 2 ** 18  # stored entries times columns per row block of an _Operator
_BLOCK_NNZ = 2 ** 16  # at most this many stored entries per row block (threads for few columns)
_STACK_BYTES = 2 ** 28  # memory for the stacks of Chebyshev vectors kept by the two-index moments
_workers = min(4, os.cpu_count() or 1)
_pool: ThreadPoolExecutor | None = None


def set_workers(workers: int) -> None:
    r'''
    Set the number of threads of the sparse matrix products of every KPM
    function (default: the number of CPUs, at most 4). The rows of the
    matrix are split into fixed blocks, each multiplied by one thread
    (SciPy releases the GIL), so the results do not depend on *workers*,
    not even by rounding.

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


class _Operator:
    '''
    Private class. A sparse matrix A multiplied by blocks of vectors X
    (shape (N, R)) in place, by row blocks shared among threads. A real matrix (e.g. a real
    Hamiltonian, or i times a velocity) is stored real, and acts on the
    real and imaginary parts of complex vectors as on 2R real columns: half
    the operations and memory traffic of a complex product. With
    *imaginary*, so is i times a real matrix (a velocity i[H, x] of a real
    H), for the products A @ X.
    '''

    def __init__(self, mat, scale: float = 1., imaginary: bool = False):
        mat = sparse.csr_matrix(mat, dtype='c16')
        mat.sum_duplicates()
        data = mat.data * scale
        self.phase: complex = 1.
        if not np.any(data.imag):
            data = data.real
        elif imaginary and not np.any(data.real):  # i times a real matrix: A X = i (A/i) X
            data, self.phase = data.imag, 1j
        self.real = data.dtype == np.float64
        self.shape = mat.shape
        self._mat = (mat.indptr, mat.indices, data)
        self._partitions: dict = {}

    def blocks(self, n_col: int, complex_: bool = False) -> list:
        '''
        The row blocks (lo, hi, indptr, indices, data, -data) of about
        _BLOCK_WORK stored entries times n_col (real) columns each (at most
        _BLOCK_NNZ stored entries), made once
        per size; with *complex_*, data complex (for csr_matvec on a
        complex vector).
        '''
        indptr, indices, data = self._mat
        n_blocks = int(max(1, len(data) * n_col // _BLOCK_WORK, len(data) // _BLOCK_NNZ))
        if (n_blocks, complex_) not in self._partitions:
            if complex_:
                data = data.astype('c16')
            cuts = np.searchsorted(indptr, np.linspace(0, len(data), n_blocks + 1), side='left')
            cuts[0], cuts[-1] = 0, self.shape[0]
            self._partitions[n_blocks, complex_] = [
                (lo, hi, indptr[lo:hi + 1] - indptr[lo], indices[indptr[lo]:indptr[hi]],
                 np.ascontiguousarray(data[indptr[lo]:indptr[hi]]), -data[indptr[lo]:indptr[hi]])
                for lo, hi in zip(cuts[:-1], cuts[1:]) if hi > lo]
        return self._partitions[n_blocks, complex_]

    def vectors(self, vec) -> NDArray:
        '''
        A contiguous copy of vec, 2D, complex unless vec and A are real.
        '''
        vec = np.asarray(vec)
        dtype = 'f8' if self.real and self.phase == 1. and not np.iscomplexobj(vec) else 'c16'
        return np.array(vec.reshape(len(vec), -1), dtype=dtype, order='C')

    def _real(self, x: NDArray) -> NDArray:
        # the array that csr_matvecs reads or writes: x itself, or its real view
        return x.view('f8') if self.real and x.dtype == np.complex128 else x

    def map(self, func, n_col: int, complex_: bool = False) -> list:
        '''
        [func(*block) for each row block of blocks(n_col)], the threads
        taking the next block as they finish one (so fast and slow cores
        share the work): the same blocks, results in the same order, for any
        number of threads.
        '''
        blocks = self.blocks(n_col, complex_)
        results = [None] * len(blocks)
        counter = itertools.count()  # next() on it is atomic

        def job(_):
            k = next(counter)
            while k < len(blocks):
                results[k] = func(*blocks[k])
                k = next(counter)
        _map(job, min(_workers, len(blocks)))
        return results

    def add(self, x: NDArray, y: NDArray, negate: bool = False, post=None, sign: int = 1) -> list:
        '''
        y <- sign A x + (-y if negate else y), x and y 2D contiguous arrays
        of the same dtype (that of vectors), phase 1; then post(lo, hi) on
        each row block of y while it is in cache. Returns the results of post.
        '''
        # a single vector goes through csr_matvec, faster than csr_matvecs
        # on one column (or on the two real columns of a complex one)
        single = x.shape[1] == 1
        xr, yr = (x, y) if single else (self._real(x), self._real(y))
        n_col = self._real(x).shape[1]
        x_flat = xr.ravel()

        def job(lo, hi, indptr, indices, data, neg_data):
            rows = yr[lo:hi]
            if negate:
                np.negative(rows, out=rows)
            if single:
                csr_matvec(hi - lo, self.shape[1], indptr, indices, data if sign > 0 else neg_data,
                           x_flat, rows.reshape(-1))
            else:
                csr_matvecs(hi - lo, self.shape[1], n_col, indptr, indices, data if sign > 0 else neg_data,
                            x_flat, rows.reshape(-1))
            return None if post is None else post(lo, hi)
        return self.map(job, n_col, single and self.real and x.dtype == np.complex128)

    def __matmul__(self, x: NDArray) -> NDArray:
        '''
        A x for a 2D contiguous array x (complex, or real for a real A).
        '''
        x = np.ascontiguousarray(x, dtype='f8' if self.real and x.dtype == np.float64 else 'c16')
        y = np.zeros((self.shape[0], x.shape[1]), x.dtype)
        self.add(x, y)
        return y if self.phase == 1. else self.phase * y

    @staticmethod
    def dots(u: NDArray, w: NDArray, summed: bool = False):
        '''
        post function for add: the partial sums of Re <u|w> over a row block,
        each column of a complex array as two real ones; summed over the
        columns too (one BLAS dot) with *summed*.
        '''
        ur, wr = (u.view('f8'), w.view('f8')) if u.dtype == np.complex128 else (u, w)
        if summed:
            return lambda lo, hi: np.array([np.dot(ur[lo:hi].ravel(), wr[lo:hi].ravel())])
        return lambda lo, hi: np.einsum('ij,ij->j', ur[lo:hi], wr[lo:hi])

    @staticmethod
    def total(partials: list, complex_: bool) -> NDArray[np.float64]:
        '''
        The sum of the partial sums of dots over the row blocks, in their
        order, per column (a single column when summed).
        '''
        total = np.sum(partials, axis=0)
        return total.reshape(-1, 2).sum(axis=1) if complex_ and len(total) > 1 else total

    def dot(self, u: NDArray, w: NDArray, summed: bool = False) -> NDArray[np.float64]:
        '''
        Re <u|w> for each column of the 2D arrays u, w (same dtype), or
        their sum with *summed*.
        '''
        dots = self.dots(u, w, summed)
        partials = self.map(lambda lo, hi, *_: dots(lo, hi), self._real(u).shape[1])
        return self.total(partials, u.dtype == np.complex128)


def spectral_bounds(ham) -> tuple[float, float]:
    r'''
    Get bounds on the spectrum of a Hermitian matrix from Gershgorin's
    circle theorem: every eigenvalue lies within
    :math:`H_{ii} \pm \sum_{j\neq i}|H_{ij}|` for some :math:`i`.

    Parameters
    ----------
    ham : Square sparse (or dense) Hermitian matrix

    Returns
    -------
    e_min, e_max : Real numbers
    '''
    ham = sparse.csr_matrix(ham)
    diag = ham.diagonal().real
    radii = np.asarray(abs(ham).sum(axis=1)).ravel() - np.abs(ham.diagonal())
    return float(np.min(diag - radii)), float(np.max(diag + radii))


def jackson_kernel(n_moments: int) -> NDArray[np.float64]:
    r'''
    Get the Jackson kernel

    .. math::

        g_m = \frac{(M-m+1)\cos\frac{\pi m}{M+1}
              + \sin\frac{\pi m}{M+1}\cot\frac{\pi}{M+1}}{M+1}\, ,

    the optimal choice for spectral densities (positive, and resolution
    about :math:`\pi/M` in the scaled energy).

    Parameters
    ----------
    n_moments : Positive integer :math:`M`

    Returns
    -------
    g : Real ndarray, shape (n_moments,)
    '''
    error_handling.positive_int(n_moments, 'n_moments')
    m = np.arange(n_moments)
    q = PI / (n_moments + 1)
    return ((n_moments - m + 1) * np.cos(q * m) + np.sin(q * m) / np.tan(q)) / (n_moments + 1)


def lorentz_kernel(n_moments: int, lam: float = 4.) -> NDArray[np.float64]:
    r'''
    Get the Lorentz kernel :math:`g_m = \sinh[\lambda(1 - m/M)]/\sinh\lambda`,
    which gives Lorentzian broadening (the better choice for Green's
    functions).

    Parameters
    ----------
    n_moments : Positive integer :math:`M`
    lam : Positive real, default 4

    Returns
    -------
    g : Real ndarray, shape (n_moments,)
    '''
    error_handling.positive_int(n_moments, 'n_moments')
    error_handling.positive_real(lam, 'lam')
    return np.sinh(lam * (1. - np.arange(n_moments) / n_moments)) / np.sinh(lam)


def _setup(
    ham, n_moments, kernel, bounds, e_grid, n_grid=1001,
) -> tuple[sparse.csr_matrix, NDArray[np.float64], NDArray[np.float64], float, float]:
    '''
    Private function. Validate, rescale the Hamiltonian, and build the
    coefficients c_m(E) (shape (n_moments, len(e_grid))).
    '''
    error_handling.positive_int(n_moments, 'n_moments')
    error_handling.kpm_kernel(kernel)
    op, a, b = _rescale(ham, bounds)
    if e_grid is None:
        e_grid = b + a * np.cos(PI * (np.arange(n_grid) + 0.5) / n_grid)[::-1]
    e_grid = np.atleast_1d(np.asarray(e_grid, dtype='f8'))
    error_handling.ndarray_empty(e_grid, 'e_grid')
    eps = (e_grid - b) / a
    error_handling.kpm_grid(eps)
    return op, e_grid, _coefficients(eps, n_moments, kernel, a), a, b


def _coefficients(eps, n_moments, kernel, a) -> NDArray[np.float64]:
    '''
    Private function. The coefficients c_m(E) of delta(E - H) at the scaled
    energies eps, shape (n_moments, len(eps)).
    '''
    g = jackson_kernel(n_moments) if kernel == 'jackson' else lorentz_kernel(n_moments)
    tm = np.cos(np.arange(n_moments)[:, None] * np.arccos(eps)[None, :])
    weight = np.where(np.arange(n_moments) == 0, 1., 2.)
    return (weight * g)[:, None] * tm / (a * PI * np.sqrt(1. - eps ** 2))[None, :]


def _rescale(ham, bounds) -> tuple[_Operator, float, float]:
    '''
    Private function. Validate a Hermitian Hamiltonian and map its spectrum
    into (-0.99, 0.99): H~ = (H - b)/a; return 2H~ as an _Operator (the
    matrix of the Chebyshev recursion).
    '''
    ham = sparse.csr_matrix(ham, dtype='c16')
    error_handling.square_matrix(ham, 'ham')
    error_handling.hermitian(ham)
    if bounds is None:
        bounds = spectral_bounds(ham)
    error_handling.lims(bounds)
    e_min, e_max = bounds
    a = (e_max - e_min) / (2. - 0.02)  # keep the scaled spectrum inside (-0.99, 0.99)
    b = (e_max + e_min) / 2.
    return _Operator(ham - b * sparse.identity(ham.shape[0], format='csr'), 2. / a), a, b


def _vectors(n: int, n_random: int | None, seed) -> NDArray[np.complex128]:
    '''
    Private function. Random-phase vectors (columns, |r_i| = 1), or, if
    n_random is None, the full basis (the exact trace).
    '''
    if n_random is None:
        return np.eye(n, dtype='c16')
    error_handling.positive_int(n_random, 'n_random')
    rng = np.random.default_rng(seed)
    return np.exp(2j * PI * rng.random((n, n_random)))


def _distant_colours(ham: sparse.csr_matrix, n_colours: int) -> NDArray[np.int64]:
    '''
    Private function. One of *n_colours* colours for every orbital, two
    orbitals of the same colour being more than d bonds of *ham* apart, for
    the largest d that a greedy colouring reaches.
    '''
    n = ham.shape[0]
    bonds = sparse.csr_matrix((np.ones(ham.nnz, 'f4'), ham.indices, ham.indptr), shape=ham.shape)
    bonds = bonds + sparse.identity(n, dtype='f4', format='csr')
    colours, near = np.zeros(n, 'i8'), bonds
    while True:
        trial, sizes = np.full(n, -1), np.zeros(n_colours, 'i8')
        for i in range(n):
            taken = np.zeros(n_colours + 1, bool)  # the last one for the orbitals without a colour (-1)
            taken[trial[near.indices[near.indptr[i]:near.indptr[i + 1]]]] = True
            free = np.flatnonzero(~taken[:-1])
            if not len(free):
                return colours
            trial[i] = free[np.argmin(sizes[free])]
            sizes[trial[i]] += 1
        colours, before = trial, near.nnz
        near = near @ bonds
        near.data[:] = 1.
        if near.nnz == before:  # every orbital within reach: nothing farther
            return colours


def _probing_vectors(ham: sparse.csr_matrix, n_random: int | None, seed) -> NDArray[np.complex128]:
    '''
    Private function. *_vectors* whose errors cancel between orbitals close to
    each other: one random phase per orbital, times the characters
    exp(2 pi i r c / R) of its colour c (see *_distant_colours*). Averaged over the
    R vectors, <r|A|r> then holds only the elements A_ij between orbitals of
    the same colour, all far apart (exact from R = n on).
    '''
    n = ham.shape[0]
    if n_random is None:
        return _vectors(n, n_random, seed)
    colours = _distant_colours(ham, n_random)
    return _vectors(n, 1, seed) * np.exp(2j * PI * colours[:, None] * np.arange(n_random) / n_random)


def _chebyshev(op: _Operator, vec, n_moments: int):
    '''
    Private function. Yield T_m(H~) vec for m < n_moments (2D arrays, see
    _Operator.vectors), op = 2H~, keeping two vectors in memory: each array
    yielded is overwritten two steps later (copy what is kept).
    '''
    prev = op.vectors(vec)
    yield prev
    if n_moments == 1:
        return
    cur = np.zeros_like(prev)
    op.add(prev, cur)
    cur *= 0.5  # T_1 = H~ T_0, exactly half of 2H~ T_0
    yield cur
    for _ in range(2, n_moments):
        op.add(cur, prev, negate=True)  # T_m+1 = 2H~ T_m - T_m-1, in place of T_m-1
        prev, cur = cur, prev
        yield cur


def _sign(m: int) -> int:
    '''
    Private function. c_m = 1, 1, -1, -1, 1, 1, ... : u_m = c_m T_m(H~) v
    obey u_m+1 = c_m+1 c_m 2H~ u_m + u_m-1, a recursion that adds to u_m-1
    rather than subtracting it (no pass to negate it).
    '''
    return 1 if m % 4 < 2 else -1


def _chebyshev_sum(op: _Operator, vec: NDArray[np.complex128], coef: NDArray[np.complex128]) -> NDArray:
    '''
    Private function. sum_m coef_m T_m(H~) vec, each term added to the sum on
    a row block of T_m vec as soon as it is computed.
    '''
    prev = op.vectors(vec)
    total = coef[0] * prev
    if len(coef) == 1:
        return total
    cur = np.zeros_like(prev)
    op.add(prev, cur)
    cur *= 0.5  # T_1 = H~ T_0
    total += coef[1] * cur
    for m in range(1, len(coef) - 1):
        def accumulate(lo, hi, c=coef[m + 1] * _sign(m + 1), new=prev):
            total[lo:hi] += c * new[lo:hi]
        op.add(cur, prev, sign=_sign(m + 1) * _sign(m), post=accumulate)  # u_m+1 in place of u_m-1
        prev, cur = cur, prev
    return total


def _diagonal_moments(op: _Operator, vecs, n_moments: int, summed: bool = False) -> NDArray[np.float64]:
    '''
    Private function. mu_m = <v|T_m(H~)|v> for every column v of vecs, shape
    (n_moments, n_columns), or summed over the columns (shape (n_moments, 1)),
    from half as many products: mu_2m = 2<t_m|t_m> - mu_0, mu_2m+1 =
    2<t_m+1|t_m> - mu_1 (Weisse et al., Eq. (48)), both scalar products taken
    on each row block of t_m+1 as soon as it is computed.
    '''
    prev = op.vectors(vecs)
    complex_ = prev.dtype == np.complex128
    mu = np.empty((n_moments + 2, 1 if summed else prev.shape[1]))
    mu[0] = op.dot(prev, prev, summed)
    cur = np.zeros_like(prev)
    op.add(prev, cur)
    cur *= 0.5  # T_1 = H~ T_0, exactly half of 2H~ T_0
    mu[1] = op.dot(prev, cur, summed)
    mu[2] = 2 * op.dot(cur, cur, summed) - mu[0]
    for m in range(1, n_moments // 2):
        # u_m+1 = s 2H~ u_m + u_m-1 (see _sign) in place of u_m-1, with
        # <t_m+1|t_m+1> = <u_m+1|u_m+1> and <t_m+1|t_m> = s <u_m+1|u_m>
        s = _sign(m + 1) * _sign(m)
        square, cross = op.dots(prev, prev, summed), op.dots(prev, cur, summed)
        partials = op.add(cur, prev, sign=s, post=lambda lo, hi: (square(lo, hi), cross(lo, hi)))
        mu[2 * m + 1] = 2 * s * op.total([p[1] for p in partials], complex_) - mu[1]
        mu[2 * m + 2] = 2 * op.total([p[0] for p in partials], complex_) - mu[0]
        prev, cur = cur, prev
    return mu[:n_moments]


def _two_index_moments(op: _Operator, pairs, vec: NDArray[np.complex128], n_moments: int,
                       real: bool = False) -> list:
    '''
    Private function. mu_mn = sum_r <r| v_a T_m(H~) v_b T_n(H~) |r> over the
    columns r of vec (not divided by their number), for each pair
    (v_a, v_b) of _Operators: as many columns at a time as fit in
    _STACK_BYTES (the stacks v_b T_n |r>), sharing the recursion T_n |r>.
    With *real*, only Re mu_mn (half the operations of the products).
    '''
    n, n_vec = vec.shape
    mus = [np.zeros((n_moments, n_moments), 'f8' if real else 'c16') for _ in pairs]
    chunk = int(np.clip(_STACK_BYTES // (16 * n_moments * n * len(pairs)), 1, n_vec))
    block = 32
    for c0 in range(0, n_vec, chunk):
        r = vec[:, c0:c0 + chunk]
        rights = [np.empty((n_moments, n, r.shape[1]), 'c16') for _ in pairs]
        for m, t in enumerate(_chebyshev(op, r, n_moments)):
            for right, (_, vb) in zip(rights, pairs):
                right[m] = vb @ t  # v_b T_n |r>
        left = np.empty((block, n * r.shape[1]), 'c16')  # T_m v_a |r>, a block of m at a time
        for mu, right, (va, _) in zip(mus, rights, pairs):
            right_t = (right.reshape(n_moments, -1).view('f8') if real else right.reshape(n_moments, -1)).T
            for m, t in enumerate(_chebyshev(op, va @ r, n_moments)):
                left[m % block] = t.ravel()
                if m % block == block - 1 or m == n_moments - 1:
                    start = m - m % block
                    rows = left[:m % block + 1]
                    mu[start:m + 1] += rows.view('f8') @ right_t if real else rows.conj() @ right_t
    return mus


def dos(
    ham, n_moments: int = 256, n_random: int | None = 10, e_grid: ArrayLike | None = None,
    kernel: str = 'jackson', seed=None, bounds: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the density of states :math:`\rho(E) = \mathrm{Tr}\,\delta(E - H)`
    (normalized, like *tbkit.dos.density_of_states*, to integrate to the
    number of states).

    Parameters
    ----------
    ham : Square sparse Hermitian matrix (e.g. *System.ham*)
    n_moments : Positive integer, default 256
        Number of
        Chebyshev moments (the energy resolution is about
        :math:`\pi a/M`, :math:`2a` the spectral width).
    n_random : Positive integer, or None, default 10
        Number of
        random vectors for the trace; None for the exact trace (N vectors:
        small systems only).
    e_grid : Real array
        Default value None: 1001 Chebyshev nodes over
        the spectrum. Energies, inside the spectral bounds.
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'.
    seed : Integer, default None
        Seed of the random vectors.
    bounds : Pair of reals
        Default value None (Gershgorin bounds, see
        *spectral_bounds*). Bounds enclosing the whole spectrum.

    Returns
    -------
    e_grid : Real ndarray
    rho : Real ndarray, same shape
    '''
    op, e_grid, coef, _, _ = _setup(ham, n_moments, kernel, bounds, e_grid)
    vec = _vectors(op.shape[0], n_random, seed)
    mu = _diagonal_moments(op, vec, n_moments, summed=True)[:, 0]
    if n_random is not None:
        mu = mu / n_random  # E<r|A|r> = Tr A for random phases
    return e_grid, mu @ coef


def dos_from_levels(
    levels: ArrayLike, n_moments: int, bounds: tuple[float, float], e_grid: ArrayLike,
    kernel: str = 'jackson',
) -> NDArray[np.float64]:
    r'''
    Get the KPM density of states of a *known* spectrum: every level
    broadened by exactly the truncated, kernel-damped Chebyshev series that
    *dos* uses. It is the reference *dos* converges to (up to the random
    trace), e.g. for the bands of a periodic model on a k-mesh.

    Parameters
    ----------
    levels : Real array
        Energy levels.
    n_moments : Positive integer
        Number of Chebyshev moments.
    bounds : Pair of reals
        Spectral bounds (those of *dos*, e.g.
        *spectral_bounds* of the Hamiltonian it is compared with).
    e_grid : Real array
        Energies.
    kernel : String, default 'jackson'

    Returns
    -------
    rho
        Real ndarray, same shape as *e_grid* (integrating to the number of levels).
    '''
    levels = np.asarray(levels, dtype='f8').ravel()
    error_handling.ndarray_empty(levels, 'levels')
    _, e_grid, coef, a, b = _setup(sparse.identity(1, format='csr'), n_moments, kernel, bounds, e_grid)
    error_handling.kpm_grid((levels - b) / a)
    tm = np.cos(np.arange(n_moments)[:, None] * np.arccos((levels - b) / a)[None, :])
    return coef.T @ tm.sum(axis=1)


def ldos(
    ham, site: int, n_moments: int = 256, e_grid: ArrayLike | None = None,
    kernel: str = 'jackson', bounds: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the local density of states on one site (or orbital),
    :math:`\rho_i(E) = \langle i|\delta(E-H)|i\rangle`, exactly (no random vectors).

    Parameters
    ----------
    ham : Square sparse Hermitian matrix
    site : Integer
        Site (row) index.
    n_moments : Positive integer, default 256
    e_grid : Real array, default None
        Energies, inside the spectral bounds. None: 1001 Chebyshev nodes over
        the spectrum.
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).

    Returns
    -------
    e_grid : Real ndarray
    rho : Real ndarray, same shape
    '''
    op, e_grid, coef, _, _ = _setup(ham, n_moments, kernel, bounds, e_grid)
    error_handling.site_index(site, op.shape[0])
    vec = np.zeros(op.shape[0])
    vec[site] = 1.
    mu = _diagonal_moments(op, vec, n_moments, summed=True)[:, 0]
    return e_grid, mu @ coef


def conductivity(
    ham, x: ArrayLike, n_moments: int = 128, n_random: int | None = 10,
    e_grid: ArrayLike | None = None, kernel: str = 'jackson', seed=None,
    bounds: tuple[float, float] | None = None, area: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the zero-temperature DC conductivity along :math:`x` from the
    Kubo-Greenwood formula,

    .. math::

        \sigma_{xx}(E) = \frac{\pi}{\Omega}\,
        \mathrm{Tr}\left[v_x\,\delta(E-H)\,v_x\,\delta(E-H)\right]\, ,\qquad
        v_x = i[H, x]\, ,

    in units of :math:`e^2/\hbar` (:math:`\hbar = e = 1`), by the
    two-dimensional Chebyshev expansion of Weisse et al. (the moments
    :math:`\mu_{mn} = \mathrm{Tr}[v_x T_m(\tilde H) v_x T_n(\tilde H)]`,
    :math:`O(M N)` memory, the DOS needing only :math:`O(N)`).

    Parameters
    ----------
    ham : Square sparse Hermitian matrix
    x : Real array, one coordinate per site (e.g. *lat.coor['x']*)
    n_moments : Positive integer, default 128
    n_random : Positive integer, or None, default 10
        Number of random vectors for the trace. None: the exact trace (small
        systems only).
    e_grid : Real array, default None
        Energies, inside the spectral bounds. None: 1001 Chebyshev nodes over
        the spectrum.
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    seed : Integer, default None
        Seed of the random vectors.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).
    area : Positive real
        Default value None (the number of sites):
        the area (volume) :math:`\Omega` of the sample.

    Returns
    -------
    e_grid : Real ndarray
    sigma : Real ndarray, same shape
    '''
    op, e_grid, coef, a, b = _setup(ham, n_moments, kernel, bounds, e_grid)
    n = op.shape[0]
    x = np.asarray(x, dtype='f8')
    error_handling.ndarray(x, 'x', n)
    if area is None:
        area = float(n)
    error_handling.positive_real(area, 'area')
    # v = i [H, x]: v_ij = i H_ij (x_j - x_i); the scale a comes back below
    ham_c = sparse.csr_matrix(ham, dtype='c16')
    vel = _Operator(1j * (ham_c @ sparse.diags(x) - sparse.diags(x) @ ham_c), imaginary=True)
    mu, = _two_index_moments(op, [(vel, vel)], _vectors(n, n_random, seed), n_moments, real=True)
    if n_random is not None:
        mu = mu / n_random
    sigma = PI / area * np.sum(coef * (mu @ coef), axis=0)
    return e_grid, sigma


def hall_conductivity(
    ham, vx, vy, n_moments: int = 256, n_random: int | None = 10,
    e_grid: ArrayLike | None = None, kernel: str = 'jackson', seed=None,
    bounds: tuple[float, float] | None = None, area: float | None = None,
    temperature: float = 0.,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the Hall conductivity :math:`\sigma_{xy}(\mu)` of a large sample, at
    any Fermi level and temperature, from the Kubo-Bastin formula expanded
    in Chebyshev polynomials (Garcia, Covaci and Rappoport, Phys. Rev. Lett.
    114, 116602 (2015), Eqs. (1)-(5)). Bastin's formula,

    .. math::

        \sigma^{B}_{\alpha\beta}(\mu) = \frac{ie^2\hbar}{\Omega}\int d\varepsilon\,f(\varepsilon)\,
        \mathrm{Tr}\left[v_\alpha\,\delta(\varepsilon-H)\,v_\beta\,\frac{dG^+}{d\varepsilon}
        - v_\alpha\,\frac{dG^-}{d\varepsilon}\,v_\beta\,\delta(\varepsilon-H)\right]\, ,

    :math:`G^\pm = (\varepsilon - H \pm i0)^{-1}`, becomes, with the spectrum
    rescaled into :math:`(-1, 1)`, :math:`\tilde H = (H-b)/a`,

    .. math::

        \sigma^{B}_{\alpha\beta}(\mu) = \frac{4e^2\hbar}{\pi\Omega a^2}\int_{-1}^{1}
        d\tilde\varepsilon\,\frac{f(\tilde\varepsilon)}{(1-\tilde\varepsilon^2)^2}
        \sum_{m,n}\Gamma_{nm}(\tilde\varepsilon)\,\mu^{\alpha\beta}_{nm}\, ,

    .. math::

        \mu^{\alpha\beta}_{mn} = \frac{g_mg_n}{(1+\delta_{m0})(1+\delta_{n0})}
        \mathrm{Tr}\left[v_\alpha T_m(\tilde H)\,v_\beta T_n(\tilde H)\right]\, ,

    .. math::

        \Gamma_{mn}(\tilde\varepsilon) = (\tilde\varepsilon - in\sqrt{1-\tilde\varepsilon^2})\,
        e^{in\theta}\,T_m(\tilde\varepsilon)
        + (\tilde\varepsilon + im\sqrt{1-\tilde\varepsilon^2})\,e^{-im\theta}\,T_n(\tilde\varepsilon)\, ,

    :math:`\theta = \arccos\tilde\varepsilon`, :math:`g_m` the kernel. The
    moments :math:`\mu_{mn}` (the expensive part: :math:`5MR` sparse
    products, :math:`O(MN)` memory) serve every Fermi level and temperature.
    The energy integral runs over :math:`|\tilde\varepsilon|\le 0.995`
    (the spectrum lies within :math:`\pm0.99`): at the ends,
    :math:`(1-\tilde\varepsilon^2)^{-2}` would only amplify rounding errors.

    **Hall part.** The value is computed from the antisymmetric moments
    :math:`(\mu^{xy}_{mn} - \mu^{yx}_{mn})/2`, i.e. it is the Hall
    conductivity proper, :math:`(\sigma^B_{xy} - \sigma^B_{yx})/2`, the part
    that the Berry curvature gives (*KSpace.hall_conductivity*). The
    symmetric part :math:`(\sigma^B_{xy} + \sigma^B_{yx})/2` is a
    Fermi-surface term, like :math:`\sigma_{xx}` (see *conductivity*): it
    vanishes by symmetry in many lattices (e.g. with a :math:`C_3` axis),
    but in a clean metal of lower symmetry it grows as the kernel's
    broadening :math:`\pi a/M` shrinks (the Drude weight), and with random
    vectors it is the main source of noise. Leaving it out removes that
    noise too. In a clean metal the random-vector estimate is still noisy
    inside the bands (increase *n_random*, or the size of the sample);
    disorder, which makes the Fermi-surface terms finite, and gaps, where
    they vanish, are much quieter.

    **Sign and units.** The value returned is :math:`-(\sigma^B_{xy}-\sigma^B_{yx})/2` in units
    of :math:`e^2/h` (:math:`\hbar = e = 1`), the sign of
    *KSpace.hall_conductivity*: :math:`C` in the gap of a Chern insulator
    of Chern number :math:`C` (*KSpace.chern_number*). Bastin's
    :math:`\sigma^B_{xy}` is the Ohm's-law tensor, :math:`j_x = \sigma^B_{xy}E_y`
    (see *KSpace.hall_conductivity*).

    **Sample.** The trace must run over a sample without edges -- a torus
    (*KSpace.finite_ham* and *KSpace.finite_velocity* with
    ``periodic=True``): over a whole open flake, the edge currents cancel
    the bulk and the trace vanishes in a gap.

    Parameters
    ----------
    ham : Square sparse Hermitian matrix
    vx : Square sparse (or dense) Hermitian matrix, like *ham*
        Velocity
        :math:`v_x = i[H, x]` (see *KSpace.finite_velocity*). For a spin
        Hall conductivity, pass the spin current :math:`\{s, v_x\}/2`
        instead (units :math:`e/2\pi`, see *KSpace.spin_hall_conductivity*).
    vy : Square sparse (or dense) Hermitian matrix
        Velocity :math:`v_y`.
    n_moments : Positive integer, default 256
        Number of
        Chebyshev moments :math:`M` (energy resolution about :math:`\pi a/M`).
    n_random : Positive integer, or None, default 10
        Number of random vectors for the trace. None: the exact trace (small
        systems only).
    e_grid : Real array
        Default value None: 1001 Chebyshev nodes over
        the spectrum. Fermi energies :math:`\mu`.
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    seed : Integer, default None
        Seed of the random vectors.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).
    area : Positive real
        Default value None (the number of orbitals).
        Area :math:`\Omega` of the sample (e.g. number of cells times the
        cell area).
    temperature : Positive real or zero, default 0
        In energy units.

    Returns
    -------
    e_grid : Real ndarray
    sigma : Real ndarray, same shape, in units of :math:`e^2/h`
    '''
    op, e_grid, _, a, b = _setup(ham, n_moments, kernel, bounds, e_grid)
    n = op.shape[0]
    error_handling.velocity(vx, n, 'vx')
    error_handling.velocity(vy, n, 'vy')
    vx = sparse.csr_matrix(vx, dtype='c16')
    vy = sparse.csr_matrix(vy, dtype='c16')
    error_handling.hermitian(vx)
    error_handling.hermitian(vy)
    if area is None:
        area = float(n)
    error_handling.positive_real(area, 'area')
    error_handling.positive_real_zero(temperature, 'temperature')
    g = jackson_kernel(n_moments) if kernel == 'jackson' else lorentz_kernel(n_moments)
    w = g / np.where(np.arange(n_moments) == 0, 2., 1.)
    # <r| v_x T_m = (T_m v_x |r>)^dagger and v_y T_n |r>, for mu^xy; the
    # same with x and y swapped, for mu^yx
    op_x, op_y = _Operator(vx, imaginary=True), _Operator(vy, imaginary=True)
    mu_xy, mu_yx = _two_index_moments(op, [(op_x, op_y), (op_y, op_x)], _vectors(n, n_random, seed), n_moments)
    mu = (mu_xy - mu_yx) / 2
    if n_random is not None:
        mu = mu / n_random
    mu = w[:, None] * mu * w[None, :]
    # the energy integrand on a grid uniform in theta = arccos(eps)
    n_int = max(2001, 8 * n_moments + 1)
    theta = np.linspace(np.arccos(-0.995), np.arccos(0.995), n_int)
    eps = np.cos(theta)
    root = np.sin(theta)
    m = np.arange(n_moments)[:, None]
    cheb = np.cos(m * theta[None, :])
    plus = (eps[None, :] - 1j * m * root[None, :]) * np.exp(1j * m * theta[None, :])
    minus = (eps[None, :] + 1j * m * root[None, :]) * np.exp(-1j * m * theta[None, :])
    # sum_{n,m} Gamma_nm mu_nm, Gamma_nm = plus_m T_n + minus_n T_m
    gamma_mu = np.sum(cheb * (mu @ plus), axis=0) + np.sum(minus * (mu @ cheb), axis=0)
    integrand = (gamma_mu / (1. - eps ** 2) ** 2).real
    prefactor = -2 * PI * 4. / (PI * area * a ** 2)  # e^2/hbar = 2 pi e^2/h, TKNN sign
    energies = a * eps + b
    if temperature == 0:
        cum = np.concatenate([[0.], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(eps))])
        sigma = prefactor * np.interp(e_grid, energies, cum)
    else:
        f = np.array([occupation.fermi_dirac(energies, float(e), temperature) for e in e_grid])
        sigma = prefactor * trapezoid(f * integrand[None, :], eps, axis=1)
    return e_grid, sigma



def time_evolution(
    ham, psi_init: NDArray, times: ArrayLike, bounds: tuple[float, float] | None = None,
    tol: float = 1e-14,
) -> NDArray[np.complex128]:
    r'''
    Get the time evolution :math:`|\psi(t)\rangle = e^{-iHt}|\psi(0)\rangle`
    (:math:`\hbar = 1`) of a large sparse Hamiltonian from its Chebyshev
    expansion (Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967 (1984)),

    .. math::

        e^{-iH\Delta t} = e^{-ib\Delta t}\sum_{m\ge0}(2-\delta_{m0})\,(-i)^m
        J_m(a\Delta t)\,T_m(\tilde H)\, ,\qquad \tilde H = (H-b)/a\, ,

    :math:`J_m` the Bessel functions of the first kind. The series converges
    exponentially once :math:`m > a\Delta t`: it is truncated where
    :math:`|J_m(a\Delta t)|` falls below *tol*, so the result is exact to
    machine precision and unitary, whatever the time step, at the cost of
    about :math:`a\Delta t` sparse matrix-vector products per interval
    (:math:`2a` the spectral width). Nothing is factorized or stored but a
    few vectors: unlike the Crank-Nicolson step of
    *tbkit.propagation.Propagation* (a sparse LU factorization, whose
    fill-in grows quickly in 2D and 3D, and an :math:`O(\Delta t^2)`
    error), it reaches millions of sites at machine precision.

    Parameters
    ----------
    ham : Square sparse Hermitian matrix (e.g. *System.ham*)
    psi_init : Complex ndarray, shape (N,)
        Initial state.
    times : Real array, non-decreasing
        Times at which the state is returned, counted from the initial
        state (at :math:`t = 0`). Each interval between two of them is one
        Chebyshev expansion.
    bounds : Pair of reals
        Default value None (Gershgorin bounds, see *spectral_bounds*).
        Bounds enclosing the whole spectrum.
    tol : Positive real, default 1e-14
        Truncation of the Bessel coefficients.

    Returns
    -------
    psi : Complex ndarray, shape (N, len(times))
        The states :math:`\psi(t)`, one column per time.
    '''
    op, a, b = _rescale(ham, bounds)
    n = op.shape[0]
    error_handling.ndarray(psi_init, 'psi_init', n)
    times = np.atleast_1d(np.asarray(times, dtype='f8'))
    error_handling.kpm_times(times)
    error_handling.positive_real(tol, 'tol')
    psi = np.empty((n, len(times)), 'c16')
    cur = np.asarray(psi_init, dtype='c16').reshape(n, 1)
    for i, dt in enumerate(np.diff(np.concatenate([[0.], times]))):
        if dt != 0:
            x = a * dt
            n_terms = int(abs(x) + 10. * abs(x) ** (1. / 3.) + 20.)
            coef = jv(np.arange(n_terms), x) * (-1j) ** np.arange(n_terms)
            coef[1:] *= 2.
            n_terms = int(np.nonzero(np.abs(coef) > tol)[0][-1]) + 1
            cur = np.exp(-1j * b * dt) * _chebyshev_sum(op, cur, coef[:n_terms])
        psi[:, i] = cur[:, 0]
    return psi


def spectral_function(
    ham, positions: ArrayLike, k: ArrayLike, orbitals: ArrayLike | None = None,
    n_moments: int = 256, e_grid: ArrayLike | None = None, kernel: str = 'jackson',
    bounds: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the spectral function :math:`A(\mathbf{k}, E)` of a large sample
    (disordered, with vacancies, ...), what angle-resolved photoemission
    measures, from the Chebyshev moments of plane waves,

    .. math::

        A(\mathbf{k}, E) = \sum_o\langle\mathbf{k}, o|\delta(E-H)|\mathbf{k}, o\rangle\, ,\qquad
        |\mathbf{k}, o\rangle = \frac{1}{\sqrt{N_o}}\sum_{i\in o}
        e^{i\mathbf{k}\cdot\mathbf{r}_i}|i\rangle\, ,

    the sum running over the :math:`N_o` sites of each sublattice (orbital)
    *o*: one recursion of *n_moments* products per k-point and sublattice,
    all of them done together. :math:`\int A\,dE` is the number of
    sublattices, and in a clean crystal :math:`A` is peaked on the bands
    :math:`E_n(\mathbf{k})`; disorder broadens and shifts the peaks. It is
    the spectral function that *tbkit.moire.spectral_function* unfolds from
    the eigenstates of a supercell (the same, for a torus of that
    supercell), without diagonalizing. On a torus, take :math:`\mathbf{k}`
    on its mesh (the plane waves are then periodic); in an open flake the
    edges add a broadening of the order of the inverse size.

    Parameters
    ----------
    ham : Square sparse Hermitian matrix, N rows
    positions : Real array, shape (N,) or (N, dim)
        Position of each site (row), e.g.
        ``np.column_stack([lat.coor['x'], lat.coor['y']])``. Cell origins
        give the same result.
    k : Real array, shape (nk, dim) (or (nk,) in 1D)
        Cartesian wavevectors.
    orbitals : Array of N labels, default None
        The sublattice (orbital) of each row, e.g. ``lat.coor['tag']``;
        None: a single one (one orbital per cell).
    n_moments : Positive integer, default 256
        Number of Chebyshev moments: the energy resolution is about :math:`\pi
        a/M`, with :math:`a` the half-width of the spectrum.
    e_grid : Real array, default None
        Energies, inside the spectral bounds. None: 1001 Chebyshev nodes over
        the spectrum.
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).

    Returns
    -------
    e_grid : Real ndarray
    A : Real ndarray, shape (nk, len(e_grid))
    '''
    op, e_grid, coef, _, _ = _setup(ham, n_moments, kernel, bounds, e_grid)
    n = op.shape[0]
    positions = np.asarray(positions, dtype='f8')
    if positions.ndim == 1:
        positions = positions[:, None]
    error_handling.ndarray(positions, 'positions', n)
    k = np.asarray(k, dtype='f8')
    if k.ndim == 1 and positions.shape[1] == 1:
        k = k[:, None]
    error_handling.ks(k, positions.shape[1])
    if orbitals is None:
        orbitals = np.zeros(n, int)
    orbitals = np.asarray(orbitals)
    error_handling.ndarray(orbitals, 'orbitals', n)
    _, label = np.unique(orbitals, return_inverse=True)
    label = label.ravel()
    n_orb = label.max() + 1
    # one plane wave per (k, orbital): column k*n_orb + o
    mask = (label[:, None] == np.arange(n_orb)[None, :]) / np.sqrt(np.bincount(label))[None, :]
    waves = (np.exp(1j * positions @ k.T)[:, :, None] * mask[:, None, :]).reshape(n, -1)
    mu = _diagonal_moments(op, waves, n_moments).reshape(n_moments, len(k), n_orb).sum(axis=2)
    return e_grid, mu.T @ coef


def optical_conductivity(
    ham, vel, omega: float | ArrayLike, e_fermi: float = 0., temperature: float = 0.,
    n_moments: int = 256, n_random: int | None = 10, kernel: str = 'jackson', seed=None,
    bounds: tuple[float, float] | None = None, area: float | None = None,
    vel_b=None, part: str = 'real',
) -> NDArray[np.float64] | NDArray[np.complex128]:
    r'''
    Get the optical conductivity :math:`\sigma_{ab}(\omega)` of a large
    sample from the Kubo-Greenwood formula,

    .. math::

        \sigma_{ab}(\omega) = \frac{ie^2}{\hbar\,\Omega}\int\!\!\int dE_1\,dE_2\,
        j_{ab}(E_1, E_2)\,\frac{f(E_1) - f(E_2)}{E_2 - E_1}\,
        \frac{1}{\hbar\omega - (E_1 - E_2) + i0}\, ,\qquad
        j_{ab}(E_1, E_2) = \mathrm{Tr}\left[v_a\,\delta(E_1-H)\,v_b\,\delta(E_2-H)\right]\, ,

    the trace expanded in two-index Chebyshev moments
    :math:`\mu_{mn} = \mathrm{Tr}[v_b T_m(\tilde H) v_a T_n(\tilde H)]`
    (Weisse et al., Sec. IV; those of *conductivity*, which is the
    :math:`\omega\to0` limit of :math:`\mathrm{Re}\,\sigma_{xx}` at zero
    temperature). It is *tbkit.optics.optical_conductivity* (the same
    tensor and sign: :math:`j_a = \sigma_{ab}E_b`, both inter- and
    intraband, the Drude peak broadened by the kernel to a width
    :math:`\sim\pi a/M` instead of :math:`\eta`), for a sample of any size,
    clean or disordered. The moments (the expensive part, :math:`O(MR)`
    sparse products, :math:`O(MN)` memory) serve every frequency, Fermi
    level and temperature.

    With the spectral function of the transitions,
    :math:`S_{ab}(\nu) = \frac1\Omega\int dE\,j_{ab}(E+\nu, E)\,
    \frac{f(E) - f(E+\nu)}{\nu}`, it is
    :math:`\sigma_{ab}(\omega) = \frac{e^2}{\hbar}\left[\pi S_{ab}(\omega)
    + i\,\mathrm{P}\!\!\int d\nu\,\frac{S_{ab}(\nu)}{\omega - \nu}\right]`:
    the absorptive part :math:`\pi S_{ab}(\omega)` (the vertical
    transitions at :math:`\hbar\omega`, for ``part='real'`` and
    :math:`a = b`) and the reactive part, a principal value over all
    :math:`\nu`, positive and negative (Kramers-Kronig). The principal
    value needs :math:`S_{ab}` on a grid of :math:`8M` frequencies; it is
    skipped when only :math:`\mathrm{Re}\,\sigma_{aa}` is asked for.

    * :math:`\mathrm{Re}\,\sigma_{xx}`: for graphene at neutrality, the
      universal :math:`\pi/4\,e^2/h` (spinless, two valleys) for
      :math:`\pi a/M \ll \omega \ll t`.
    * :math:`\mathrm{Im}\,\sigma_{xx}`: the reactive response, negative
      below the gap of an insulator (in the sign convention of
      *tbkit.optics*).
    * Hall components (*vel* = :math:`v_y`, *vel_b* = :math:`v_x`): in the
      gap of a Chern insulator, :math:`\mathrm{Re}\,\sigma_{yx}(\omega\to0)`
      is its Chern number :math:`C`, the value of *hall_conductivity* and
      *KSpace.hall_conductivity*; at finite frequency, the Faraday and Kerr
      rotations.

    The random trace is noisier than that of *dos*: its relative error
    falls as :math:`1/\sqrt{RN}` but from a larger prefactor, about 10% for
    :math:`R = 4` random vectors on 45,000 orbitals of graphene at
    :math:`\omega \sim 0.3t`, 2% for :math:`R = 16`.

    The trace must run over a sample without edges, a torus
    (*KSpace.finite_ham* and *KSpace.finite_velocity* with
    ``periodic=True``), or over one large enough for its edges not to matter.

    Parameters
    ----------
    ham : Square sparse Hermitian matrix
    vel : Square sparse (or dense) Hermitian matrix, like *ham*
        Velocity :math:`v_a = i[H, r_a]` (*KSpace.finite_velocity*), or any
        current operator.
    omega : Positive real, or array of positive reals
        Photon energies :math:`\hbar\omega`.
    e_fermi : Real number, default 0
        Fermi energy, inside the spectral bounds.
    temperature : Positive real or zero, default 0
        In energy units.
    n_moments : Positive integer, default 256
        Number of Chebyshev moments :math:`M` (energy resolution about
        :math:`\pi a/M`).
    n_random : Positive integer, or None, default 10
        Number of random vectors for the trace. None: the exact trace (small
        systems only).
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    seed : Integer, default None
        Seed of the random vectors.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).
    area : Positive real
        Default value None (the number of orbitals). Area (volume)
        :math:`\Omega` of the sample.
    vel_b : Square sparse (or dense) Hermitian matrix, like *ham*
        Default value None (*vel*: :math:`\sigma_{aa}`). Velocity
        :math:`v_b`, for an off-diagonal (Hall) component :math:`\sigma_{ab}`.
    part : String, default 'real'
        'real' (:math:`\mathrm{Re}\,\sigma_{ab}`), 'imag'
        (:math:`\mathrm{Im}\,\sigma_{ab}`) or 'complex' (both).

    Returns
    -------
    sigma
        Real ndarray (complex for ``part='complex'``), shape
        (len(omega),), in units of :math:`e^2/h`.
    '''
    op, _, _, a, b = _setup(ham, n_moments, kernel, bounds, [0.])
    n = op.shape[0]
    error_handling.velocity(vel, n, 'vel')
    vel = sparse.csr_matrix(vel, dtype='c16')
    error_handling.hermitian(vel)
    diagonal = vel_b is None
    if not diagonal:
        error_handling.velocity(vel_b, n, 'vel_b')
        vel_b = sparse.csr_matrix(vel_b, dtype='c16')
        error_handling.hermitian(vel_b)
    error_handling.frequencies(omega, 'omega')
    w_arr = np.atleast_1d(np.asarray(omega, dtype='f8')).ravel()
    error_handling.positive_frequencies(w_arr)
    error_handling.real_number(e_fermi, 'e_fermi')
    error_handling.kpm_grid(np.array([(e_fermi - b) / a]), 'e_fermi')
    error_handling.positive_real_zero(temperature, 'temperature')
    if area is None:
        area = float(n)
    error_handling.positive_real(area, 'area')
    error_handling.optical_part(part)
    # mu_mn = Tr[v_b T_m v_a T_n]: k(E1, E2) = Tr[v_b delta(E1 - H) v_a delta(E2 - H)]
    # = j_ab(E2, E1), so that j_ab(E + nu, E) = k(E, E + nu)
    op_a = _Operator(vel, imaginary=True)
    op_b = op_a if diagonal else _Operator(vel_b, imaginary=True)
    mu, = _two_index_moments(op, [(op_b, op_a)], _vectors(n, n_random, seed), n_moments)
    if n_random is not None:
        mu = mu / n_random
    # on a fine energy grid; j_aa is real (sum_nm |v_nm|^2 delta delta)
    n_grid = max(1001, 8 * n_moments + 1)
    eps = np.linspace(-0.995, 0.995, n_grid)
    energies = a * eps + b
    coef = _coefficients(eps, n_moments, kernel, a)
    joint = coef.T @ (mu.real if diagonal else mu) @ coef
    lo, hi = energies[0], energies[-1]
    step = (hi - lo) / (n_grid - 1)

    def bilinear(x, y):
        # joint at (x, y), linear between the grid points in both directions
        fx = np.clip((x - lo) / step, 0., n_grid - 1.)
        fy = np.clip((y - lo) / step, 0., n_grid - 1.)
        i = np.minimum(fx.astype(int), n_grid - 2)
        j = np.minimum(fy.astype(int), n_grid - 2)
        tx, ty = fx - i, fy - j
        return ((1 - tx) * ((1 - ty) * joint[i, j] + ty * joint[i, j + 1])
                + tx * ((1 - ty) * joint[i + 1, j] + ty * joint[i + 1, j + 1]))

    def spectral(nu):
        # S(nu) = 1/Omega int dE j_ab(E + nu, E) [f(E) - f(E + nu)] / nu, for nu != 0
        if temperature == 0:
            e_lo = np.maximum(np.maximum(lo, lo - nu), e_fermi - np.maximum(nu, 0.))
            e_hi = np.minimum(np.minimum(hi, hi - nu), e_fermi + np.maximum(-nu, 0.))
        else:
            e_lo, e_hi = np.maximum(lo, lo - nu), np.minimum(hi, hi - nu)
        width = np.maximum(e_hi - e_lo, 0.)
        out = np.zeros(len(nu), 'c16')
        frac = np.linspace(0., 1., n_grid)
        rows = max(1, 2 ** 20 // n_grid)
        for c0 in range(0, len(nu), rows):
            sl = slice(c0, c0 + rows)
            e = e_lo[sl, None] + width[sl, None] * frac[None, :]
            if temperature == 0:
                occ = np.sign(nu[sl])[:, None] * np.ones_like(e)
            else:
                occ = (occupation.fermi_dirac(e, e_fermi, temperature)
                       - occupation.fermi_dirac(e + nu[sl, None], e_fermi, temperature))
            val = bilinear(e, e + nu[sl, None])
            out[sl] = trapezoid(occ * val, dx=1., axis=1) * width[sl] / (n_grid - 1)
        return out / (area * nu)

    s_w = spectral(w_arr)  # the absorptive part, pi S(omega)
    if part == 'real' and diagonal:
        return 2 * PI * PI * s_w.real  # e^2/hbar = 2 pi e^2/h
    # the reactive part, i P int S(nu) / (omega - nu), on a grid of
    # midpoints (never nu = 0) over the whole range of transition energies
    span = hi - lo
    n_half = max(512, 4 * n_moments)
    nu = -span + (np.arange(2 * n_half) + 0.5) * span / n_half
    s_nu = spectral(nu)
    reactive = np.zeros(len(w_arr), 'c16')
    for i, w in enumerate(w_arr):
        if w >= nu[-1]:  # no transition: S(omega) = 0, and no singularity
            reactive[i] = trapezoid(s_nu / (w - nu), nu)
            continue
        s0 = np.interp(w, nu, s_nu.real) + 1j * np.interp(w, nu, s_nu.imag)
        # subtract the pole: (S(nu) - S(omega)) / (omega - nu) is smooth (0 at
        # a grid point nu = omega), and P int dnu / (omega - nu) is a log
        d = w - nu
        integrand = (s_nu - s0) / np.where(d == 0, 1., d)
        reactive[i] = trapezoid(integrand, nu) + s0 * np.log((w + span) / (span - w))
    sigma = 2 * PI * (PI * s_w + 1j * reactive)
    if part == 'real':
        return sigma.real
    if part == 'imag':
        return sigma.imag
    return sigma


def _resolvent_coefficients(z: NDArray[np.complex128], n_moments: int) -> NDArray[np.complex128]:
    r'''
    Private function. The Chebyshev coefficients of the scaled resolvent,
    :math:`(z - \tilde H)^{-1} = \sum_n c_n(z)\,T_n(\tilde H)`,
    :math:`c_n = (2-\delta_{n0})\,w^n/\sqrt{z^2-1}`, :math:`w = z - \sqrt{z^2-1}`
    (:math:`|w| < 1`, the branch of the root that behaves as :math:`z` at
    infinity), at the complex scaled energies *z*, shape (n_moments, len(z)).
    '''
    root = np.sqrt(z - 1.) * np.sqrt(z + 1.)
    w = z - root
    coef = w[None, :] ** np.arange(n_moments)[:, None] / root[None, :]
    coef[1:] *= 2.
    return coef


def _three_index_moments(op: _Operator, va, vb, vc, vec: NDArray[np.complex128], n_moments: int) -> NDArray[np.complex128]:
    '''
    Private function. Gamma_mnp = sum_r <r| T_m(H~) v_a T_n(H~) v_b T_p(H~) v_c |r>
    over the columns r of vec (not divided by their number), for Hermitian
    v_a, v_b, v_c: O(M^2) sparse products and O(M^3 N) operations per vector.
    '''
    gamma = np.zeros((n_moments, n_moments, n_moments), 'c16')
    for r in vec.T:
        r = r[:, None]
        left = np.array([(va @ t)[:, 0] for t in _chebyshev(op, r, n_moments)]).conj()  # (v_a T_m |r>)^*
        right = np.array([t[:, 0].copy() for t in _chebyshev(op, vc @ r, n_moments)]).T  # T_p v_c |r>, columns p
        for nn, t in enumerate(_chebyshev(op, vb @ right, n_moments)):  # T_n v_b T_p v_c |r>
            gamma[:, nn, :] += left @ t
    return gamma


def _real_pairs(gamma: NDArray[np.complex128]) -> NDArray[np.float64]:
    '''
    Private function. A complex array (M, M, M) as a real matrix (M, 2M^2), the
    real and imaginary parts side by side.
    '''
    return np.ascontiguousarray(gamma).reshape(len(gamma), -1).view('f8')


def _sandwich(x: NDArray, mats: NDArray, y: NDArray) -> complex:
    '''
    Private function. sum_e x_e^T mats_e y_e, for vectors along the rows of x and y.
    '''
    return complex(np.sum(x * (mats @ y[:, :, None])[:, :, 0]))


def nonlinear_optical_conductivity(
    ham, derivatives: dict, omega1: float | ArrayLike, omega2: float | ArrayLike,
    component: str = 'xxx', e_fermi: float = 0., temperature: float = 0., eta: float = 0.05,
    n_moments: int = 128, n_random: int | None = 10, kernel: str = 'jackson', seed=None,
    bounds: tuple[float, float] | None = None, area: float | None = None, probing: bool = True,
) -> NDArray[np.complex128]:
    r'''
    Get the second-order optical conductivity :math:`\sigma^{abc}(\omega_1, \omega_2)`
    of a large sample, :math:`j^a(\omega_1+\omega_2) = \sum\sigma^{abc}(\omega_1,\omega_2)
    E^b(\omega_1)E^c(\omega_2)` (the sum running over the ordered pairs of
    frequencies of the field), from three-index Chebyshev moments, as KITE's
    ``conductivity_optical_nonlinear`` (Joao and Lopes, J. Phys.: Condens.
    Matter 32, 125901 (2020)). It covers second-harmonic generation
    (:math:`\omega_1 = \omega_2`), the shift and injection currents
    (:math:`\omega_2 = -\omega_1`) and optical rectification, in clean or
    disordered samples.

    **Velocity gauge.** The field enters through the Peierls phases,
    :math:`H(\mathbf{A}) = H + A_bh^b + \frac12A_bA_ch^{bc} + \dots`, with
    the derivatives :math:`h^{b\dots}` of *KSpace.finite_derivatives* and
    :math:`\mathbf{E} = -\partial_t\mathbf{A}`; the current is
    :math:`j^a = -\frac1\Omega\langle\partial H/\partial A_a\rangle` (charge
    :math:`-e`, :math:`\hbar = e = 1`). The density matrix to second order
    gives, after the occupations are moved onto one state at a time,

    .. math::

        \sigma^{abc}(\omega_1,\omega_2) = \frac{1}{2\Omega\,\omega_1\omega_2}
        \left[S^{abc}(\omega_1,\omega_2) + S^{acb}(\omega_2,\omega_1)\right]\, ,

    .. math::

        S^{abc}(\omega_1,\omega_2) = \int d\varepsilon\,f(\varepsilon)\Big\{
        \tfrac12\mathrm{Tr}[\delta\,h^{abc}]
        + \tfrac12\mathcal{T}(h^{bc}, h^a; \omega_3)
        + \mathcal{T}(h^c, h^{ab}; \omega_2)
        + \mathrm{Tr}[\delta\,h^aG^R_{\omega_3}h^bG^R_{\omega_2}h^c]
        + \mathrm{Tr}[G^A_{-\omega_2}h^aG^R_{\omega_1}h^b\,\delta\,h^c]
        + \mathrm{Tr}[G^A_{-\omega_3}h^a\,\delta\,h^bG^A_{-\omega_1}h^c]\Big\}\, ,

    with :math:`\delta = \delta(\varepsilon - H)`,
    :math:`G^{R}_{\omega} = (\varepsilon + \omega + i\eta - H)^{-1}`,
    :math:`G^{A}_{-\omega} = (\varepsilon - \omega - i\eta - H)^{-1}`,
    :math:`\omega_3 = \omega_1 + \omega_2` (with :math:`2\eta`: each
    field is switched on as :math:`e^{\eta t}`) and
    :math:`\mathcal{T}(P, Q; \omega) = \mathrm{Tr}[P\,\delta\,Q\,G^R_\omega]
    + \mathrm{Tr}[Q\,\delta\,P\,G^A_{-\omega}]`. The delta functions are
    expanded with the kernel, the Green's functions with the broadening
    :math:`\eta`. The result tends to the sum over eigenstates with
    Lorentzian broadening :math:`\eta` as the width of the kernel,
    :math:`\pi a/M` (:math:`2a` the spectral width), becomes small next to
    :math:`\eta`, with a relative error of about :math:`(\pi a/M\eta)^2`:
    20% for :math:`\pi a/M\eta = 0.34`, 2-5% for 0.17, 0.6-1.3% for 0.085.
    The moments :math:`\mathrm{Tr}[T_m h^aT_n h^bT_p h^c]` cost
    :math:`O(M^2R)` sparse products and :math:`O(M^3RN)` operations,
    :math:`O(M^3)` memory. The energy integral sums the index of the delta
    function first, once for all frequencies (:math:`O(M^4)` operations);
    each frequency pair then costs :math:`O(M^3)` only.

    In the tight-binding basis the velocity gauge is exact, and equal to
    the length gauge of *tbkit.optics* with ``positions=True``: for a
    linear polarization in a time-reversal-symmetric crystal,
    :math:`\mathrm{Re}\,\sigma^{abb}(\omega, -\omega)` is the shift
    conductivity of *tbkit.optics.shift_current* (up to the Lorentzian
    instead of the Gaussian broadening). The cancellations between the
    terms are exact only as :math:`\eta \to 0` and :math:`M \to \infty`; at
    low frequency, where the prefactor :math:`1/\omega_1\omega_2` grows,
    they need more moments.

    The random trace is much noisier than that of *dos* or
    *optical_conductivity*: on gapped graphene, about 20% for
    :math:`RN \sim 10^4` (:math:`R` random vectors, :math:`N` orbitals),
    falling as :math:`1/\sqrt{RN}`. With *probing* the :math:`R` vectors are
    not independent: the orbitals get :math:`R` colours, those of one colour
    as far apart as possible, and the vectors are orthogonal between colours,
    so only matrix elements between distant orbitals add noise. From
    :math:`R \approx 30` on (in 2D), the error is 2 to 3 times smaller for the same
    :math:`R`; one call with a large *n_random* is then much better than the
    average of several with a small one.

    The trace must run over a sample without edges, a torus
    (*KSpace.finite_ham* and *KSpace.finite_derivatives* with
    ``periodic=True``).

    Parameters
    ----------
    ham : Square sparse Hermitian matrix
    derivatives : Dict
        The derivatives :math:`h^a, h^b, h^c, h^{ab}, h^{ac}, h^{bc}, h^{abc}`
        of *ham*, Hermitian matrices of its shape, keyed by their axes in
        alphabetical order, as *KSpace.finite_derivatives* returns them.
    omega1, omega2 : Nonzero real numbers, or arrays of them (broadcast together)
        Frequencies :math:`\hbar\omega_1`, :math:`\hbar\omega_2` (negative
        for the conjugate field).
    component : String, default 'xxx'
        Three letters among 'x', 'y', 'z': :math:`a, b, c`.
    e_fermi : Real number, default 0
        Fermi energy, inside the spectral bounds.
    temperature : Positive real or zero, default 0
        In energy units.
    eta : Positive real, default 0.05
        Broadening of the Green's functions.
    n_moments : Positive integer, default 128
        Number of Chebyshev moments :math:`M`.
    n_random : Positive integer, or None, default 10
        Number of random vectors for the trace. None: the exact trace (small
        systems only).
    kernel : String, default 'jackson'
        'jackson' or 'lorentz'. See *dos*.
    seed : Integer, default None
        Seed of the random vectors.
    bounds : Pair of real numbers, default None
        Energies enclosing the whole spectrum. None: the Gershgorin bounds
        (see *spectral_bounds*).
    area : Positive real
        Default value None (the number of orbitals). Area (volume)
        :math:`\Omega` of the sample.
    probing : Boolean, default True
        Vectors orthogonal between nearby orbitals; False for independent
        random vectors.

    Returns
    -------
    sigma
        Complex ndarray, the broadcast shape of *omega1* and *omega2*
        (raveled), in units of :math:`e^3/\hbar^2` times length per energy
        (:math:`\hbar = e = 1`), the units of *tbkit.optics.shift_current*.
    '''
    op, _, _, a, b = _setup(ham, n_moments, kernel, bounds, [0.])
    n = op.shape[0]
    error_handling.cartesian_axes(component, 3, length=3)
    ca, cb, cc = component[0], component[1], component[2]
    key = lambda *letters: ''.join(sorted(letters))  # noqa: E731
    keys = [key(ca), key(cb), key(cc), key(ca, cb), key(ca, cc), key(cb, cc), key(ca, cb, cc)]
    error_handling.nonlinear_derivatives(derivatives, keys, n)
    h = {k: sparse.csr_matrix(derivatives[k], dtype='c16') for k in keys}
    for k in keys:
        error_handling.hermitian(h[k])
    h = {k: _Operator(h[k], imaginary=True) for k in keys}
    error_handling.nonzero_frequencies(omega1, 'omega1')
    error_handling.nonzero_frequencies(omega2, 'omega2')
    w1, w2 = np.broadcast_arrays(np.asarray(omega1, dtype='f8'), np.asarray(omega2, dtype='f8'))
    w1, w2 = w1.ravel(), w2.ravel()
    error_handling.real_number(e_fermi, 'e_fermi')
    error_handling.kpm_grid(np.array([(e_fermi - b) / a]), 'e_fermi')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_real(eta, 'eta')
    if area is None:
        area = float(n)
    error_handling.positive_real(area, 'area')
    error_handling.boolean(probing, 'probing')
    if n_random is not None:
        error_handling.positive_int(n_random, 'n_random')
    vec = _probing_vectors(sparse.csr_matrix(ham), n_random, seed) if probing else _vectors(n, n_random, seed)
    # the moments: Tr[h^abc T_m]; Tr[P T_m Q T_n] for the pairs (P, Q) of
    # the T terms; Tr[T_m h^a T_n h^b T_p h^c] (that of h^a, h^c, h^b is
    # its conjugate with m and n exchanged)
    h_vec = h[keys[6]] @ vec
    mu1 = np.array([np.vdot(h_vec, t) for t in _chebyshev(op, vec, n_moments)])
    pq = ((keys[2], keys[3]), (keys[1], keys[4]), (keys[5], keys[0]))
    pairs = dict(zip(pq, _two_index_moments(op, [(h[p], h[q]) for p, q in pq], vec, n_moments)))
    gamma = _three_index_moments(op, h[keys[0]], h[keys[1]], h[keys[2]], vec, n_moments)
    if n_random is not None:
        mu1 = mu1 / n_random
        pairs = {pq: mu / n_random for pq, mu in pairs.items()}
        gamma = gamma / n_random
    # the energy integral, on a grid uniform in theta = arccos(eps), where
    # delta(eps - H~) d eps = sum_m (2 - delta_m0) g_m cos(m theta) T_m d theta / pi
    n_int = max(201, 4 * n_moments + 1, int(4 * PI * a / eta) + 1)
    if temperature == 0:
        theta = np.linspace(np.arccos((e_fermi - b) / a), PI, n_int)
        occ = np.ones(n_int)
    else:
        theta = np.linspace(0., PI, n_int)
        occ = occupation.fermi_dirac(a * np.cos(theta) + b, e_fermi, temperature)
    weights = occ * np.full(n_int, theta[1] - theta[0])
    weights[[0, -1]] /= 2.  # trapezoid
    g = jackson_kernel(n_moments) if kernel == 'jackson' else lorentz_kernel(n_moments)
    m = np.arange(n_moments)
    delta = (np.where(m == 0, 1., 2.) * g)[:, None] * np.cos(m[:, None] * theta[None, :]) / PI * weights[None, :]
    eps = np.cos(theta)

    def green(omega, n_eta=1):
        # coefficients of G^R(eps + omega) = c(z)/a, z = eps~ + (omega + i n_eta eta)/a
        # (G^A(eps - omega) is the conjugate of G^R at -omega); each field
        # is switched on as exp(eta t), so omega_3 carries 2 eta
        return _resolvent_coefficients(eps + (omega + 1j * n_eta * eta) / a, n_moments) / a

    def pair(p, q, omega, n_eta):
        # T(P, Q; omega) = Tr[P delta Q G^R_omega] + Tr[Q delta P G^A_-omega]
        mu = pairs[(p, q)]
        return np.sum(delta * (mu @ green(omega, n_eta) + mu.T @ green(-omega, n_eta).conj()))

    # The three terms of Tr[. h^a . h^b . h^c] with G and delta in turn, for
    # every frequency pair. Summing the index of delta first leaves matrices
    # that depend on the energy alone; those of the swapped moments
    # (h^b <-> h^c) are the conjugates of the same three.
    greens = {}
    for om, n_eta in {(s * om, k) for x, y in zip(w1, w2) for s in (1., -1.) for om, k in ((x, 1), (y, 1), (x + y, 2))}:
        greens[om, n_eta] = green(om, n_eta)
    triples = np.zeros((2, len(w1)), 'c16')
    by_m = _real_pairs(gamma)
    by_n = _real_pairs(gamma.transpose(1, 0, 2))
    by_p = _real_pairs(gamma.transpose(2, 0, 1))
    for e0 in range(0, n_int, 64):  # 64 energies at a time
        sl = slice(e0, e0 + 64)
        first, second, third = ((delta[:, sl].T @ mat).view('c16').reshape(-1, n_moments, n_moments)
                                              for mat in (by_m, by_n, by_p))
        for i, (om1, om2) in enumerate(zip(w1, w2)):
            for j, (o1, o2) in enumerate(((om1, om2), (om2, om1))):
                g_b, g_c, g_3 = (greens[o, k][:, sl].T for o, k in ((o1, 1), (o2, 1), (o1 + o2, 2)))
                a_b, a_c, a_3 = (greens[-o, k][:, sl].T.conj() for o, k in ((o1, 1), (o2, 1), (o1 + o2, 2)))
                if j == 0:
                    terms = (g_3, first, g_c), (a_c, third, g_b), (a_3, second, a_b)
                    triples[j, i] += sum(_sandwich(x, mat, y) for x, mat, y in terms)
                else:  # Tr with h^b <-> h^c: x^T mat^* y = (x^dagger mat y^*)^*
                    terms = (g_3, second, g_c), (g_b, third, a_c), (a_3, first, a_b)
                    triples[j, i] += sum(_sandwich(x.conj(), mat, y.conj()).conjugate() for x, mat, y in terms)

    one = 0.5 * np.sum(delta * mu1.real[:, None])  # Tr[delta h^abc] is real
    sigma = np.zeros(len(w1), 'c16')
    for i, (om1, om2) in enumerate(zip(w1, w2)):
        rect = 0.5 * pair(keys[5], keys[0], om1 + om2, 2)
        s_abc = one + rect + pair(keys[2], keys[3], om2, 1) + triples[0, i]
        s_acb = one + rect + pair(keys[1], keys[4], om1, 1) + triples[1, i]
        sigma[i] = (s_abc + s_acb) / (2. * area * om1 * om2)
    return sigma
