r'''
Exact diagonalization of small interacting clusters: the reference against
which the mean-field solvers of :mod:`tbkit.meanfield` are checked.

The Hamiltonian is the extended Hubbard model of any single-particle
matrix :math:`t_{ij}` (e.g. *System.ham*, or *KSpace.finite_ham* for a
torus),

.. math::

    H = \sum_{ij\sigma} t_{ij}c^\dagger_{i\sigma}c_{j\sigma}
        + \sum_i U_i\,n_{i\uparrow}n_{i\downarrow}
        + \sum_{i<j} V_{ij}\,n_i n_j\, ,\qquad n_i = n_{i\uparrow} + n_{i\downarrow}\, ,

or its spinless version (one species, no *U*). It conserves
:math:`N_\uparrow` and :math:`N_\downarrow`, so it is built in one sector
at a time (:class:`FockSector`). A basis state is a pair of bit patterns,
bit *i* the occupation of site *i*, in increasing order; the fermion
operators are ordered by site, all spins up before all spins down, so
:math:`c^\dagger_i c_j` carries the sign :math:`(-1)^m`, *m* the number of
occupied sites strictly between *i* and *j*. Every hopping is applied to
all basis states at once (one vectorized pass per bond). The ground state
of a large sector comes from Lanczos, and several states from
``scipy.sparse.linalg.eigsh``, both on sparse products shared among threads
(:func:`set_workers`): about 12 sites at half filling (853776 states) take
under a second.
'''
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import functools
import itertools
from math import comb
import os

import numpy as np
import scipy.linalg as LA
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from numpy.typing import ArrayLike, NDArray
from scipy.sparse._sparsetools import coo_tocsr, csr_matvec, csr_matvecs, csr_tocsc

import tbkit.error_handling as error_handling

#: Largest sector diagonalized densely (all eigenvalues), above it Lanczos or eigsh.
DENSE_MAX = 1500

_BLOCK_NNZ = 2 ** 20  # stored entries per row block of a threaded product
_CHUNK = 2 ** 22  # states times created pairs per vectorized pass of _two_body_entries
_LANCZOS_STEPS = 3000  # beyond this, the ground state falls back to eigsh
_VECTOR = 2 ** 17  # vector elements per piece of a threaded pass
_KEEP = 2 ** 23  # vector elements of the Lanczos vectors kept for the Ritz vector
_workers = min(8, os.cpu_count() or 1)
_pool: ThreadPoolExecutor | None = None


def set_workers(workers: int) -> None:
    r'''
    Set the number of threads of the sparse products of
    *exact_diagonalization* (default: the number of CPUs, at most 8). The
    rows of the Hamiltonian are split into fixed blocks, each multiplied by
    one thread (SciPy releases the GIL), so the results do not depend on
    *workers*, not even by rounding.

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


def _map(func, items: list) -> list:
    '''
    Private function. [func(*item) for item in items], in the threads of
    set_workers, each taking the next item as it finishes one.
    '''
    global _pool
    n_jobs = min(_workers, len(items))
    if n_jobs <= 1:
        return [func(*item) for item in items]
    results: list = [None] * len(items)
    counter = itertools.count()  # next() on it is atomic

    def job(_):
        k = next(counter)
        while k < len(items):
            results[k] = func(*items[k])
            k = next(counter)
    if _pool is None:
        _pool = ThreadPoolExecutor(_workers)
    list(_pool.map(job, range(n_jobs)))
    return results


def _row_blocks(mat: sp.csr_matrix, size: int) -> list:
    '''
    Private function. The rows of *mat* in fixed blocks of about *size*
    stored entries: (lo, hi, indptr, indices, data) of each.
    '''
    indptr = mat.indptr
    n_blocks = max(1, mat.nnz // size)
    cuts = np.searchsorted(indptr, np.linspace(0, mat.nnz, n_blocks + 1), side='left')
    cuts[0], cuts[-1] = 0, mat.shape[0]
    return [(lo, hi, indptr[lo:hi + 1] - indptr[lo], mat.indices[indptr[lo]:indptr[hi]],
             mat.data[indptr[lo]:indptr[hi]]) for lo, hi in zip(cuts[:-1], cuts[1:]) if hi > lo]


def _ranges(n: int, size: int) -> list:
    '''
    Private function. [0, n) in fixed pieces of *size* (the last one shorter).
    '''
    cuts = list(range(0, n, size)) + [n]
    return list(zip(cuts[:-1], cuts[1:]))


class _Sparse:
    '''
    Private class. The product by a CSR matrix, in fixed row blocks of about
    _BLOCK_NNZ stored entries shared among the threads of set_workers: the
    same blocks, so the same sums, for any number of threads.
    '''

    def __init__(self, mat: sp.csr_matrix) -> None:
        self.shape, self.dtype = mat.shape, mat.dtype
        self.blocks = _row_blocks(mat, _BLOCK_NNZ)

    def apply(self, x: NDArray, y: NDArray) -> None:
        '''
        y = A x, both contiguous of the dtype of A.
        '''
        def product(lo, hi, indptr, indices, data):
            y[lo:hi] = 0.
            csr_matvec(hi - lo, self.shape[1], indptr, indices, data, x, y[lo:hi])
        _map(product, self.blocks)


class _Kron:
    r'''
    Private class. The spinful Hamiltonian
    :math:`h_\uparrow\otimes 1 + 1\otimes h_\downarrow + D` without its
    matrix: on the wave function :math:`X` (shape (len(up), len(dn))),
    :math:`h_\uparrow X + (h_\downarrow X^T)^T + D\circ X`, three passes
    over fixed blocks of rows shared among the threads of set_workers.
    '''

    def __init__(self, h_up: sp.csr_matrix, h_dn: sp.csr_matrix, diag: NDArray) -> None:
        self.dtype = np.result_type(h_up.dtype, h_dn.dtype, diag.dtype)
        n_up, n_dn = diag.shape
        self.shape = (n_up * n_dn, n_up * n_dn)
        self.diag = diag
        self.up = _row_blocks(h_up.astype(self.dtype), max(1, _VECTOR // n_dn))
        self.dn = _row_blocks(h_dn.astype(self.dtype), max(1, _VECTOR // n_up))
        self.columns = _ranges(n_dn, max(1, _VECTOR // n_up))
        self.xt = np.empty((n_dn, n_up), self.dtype)
        self.zt = np.empty((n_dn, n_up), self.dtype)

    def apply(self, x: NDArray, y: NDArray) -> None:
        '''
        y = H x, both contiguous of self.dtype.
        '''
        n_up, n_dn = self.diag.shape
        X, Y, xt, zt = x.reshape(n_up, n_dn), y.reshape(n_up, n_dn), self.xt, self.zt

        def transpose(lo, hi):
            xt[lo:hi] = X[:, lo:hi].T

        def down(lo, hi, indptr, indices, data):
            zt[lo:hi] = 0.
            csr_matvecs(hi - lo, n_dn, n_up, indptr, indices, data, xt, zt[lo:hi])

        def up(lo, hi, indptr, indices, data):
            block = Y[lo:hi]
            np.multiply(self.diag[lo:hi], X[lo:hi], out=block)
            block += zt[:, lo:hi].T
            csr_matvecs(hi - lo, n_up, n_dn, indptr, indices, data, X, block)
        _map(transpose, self.columns)
        _map(down, self.dn)
        _map(up, self.up)


def _matvec(op):
    '''
    Private function. x -> A x for *eigsh*.
    '''
    def apply(x):
        x = np.ascontiguousarray(np.ravel(x), dtype=op.dtype)
        y = np.empty(op.shape[0], op.dtype)
        op.apply(x, y)
        return y
    return apply


def _lanczos(op, v0: NDArray, tol: float = 1e-12):
    r'''
    Private function. Lowest eigenpair of the Hermitian *op* by Lanczos
    without reorthogonalization (loss of orthogonality only duplicates
    converged Ritz values, never shifts the lowest one), stopped when the
    residual estimate :math:`\beta_m|y_m|` is below *tol* times
    :math:`\max(1, |\theta|)`. The Ritz vector is summed from the Lanczos
    vectors kept while they fit in _KEEP numbers, else by a second pass of
    the same recurrence. Each step is one product and two passes over fixed
    pieces of the vectors, shared among the threads. None if not converged,
    or if the residual of the vector is above
    :math:`10^{-8}\max(1, |\theta|)`.
    '''
    dim = op.shape[0]
    pieces = _ranges(dim, _VECTOR)
    axpy = LA.get_blas_funcs('axpy', dtype=op.dtype)  # in place, no temporary vector

    def run(n_steps, coef=None):
        q = v0 / np.linalg.norm(v0)
        prev, w = np.zeros_like(q), np.empty_like(q)
        x = None if coef is None else np.zeros_like(q)
        kept: list | None = [] if coef is None else None
        alphas: list = []
        betas: list = []
        beta = 0.
        for step in range(n_steps):
            op.apply(q, w)
            if kept is not None:
                kept = kept + [q.copy()] if (len(kept) + 1) * dim <= _KEEP else None

            def first(lo, hi):
                block = axpy(prev[lo:hi], w[lo:hi], a=-beta)
                if x is not None:
                    axpy(q[lo:hi], x[lo:hi], a=coef[step])
                return np.vdot(q[lo:hi], block).real
            alpha = sum(_map(first, pieces))

            def second(lo, hi):
                block = axpy(q[lo:hi], w[lo:hi], a=-alpha)
                return np.vdot(block, block).real
            beta = float(np.sqrt(sum(_map(second, pieces))))
            alphas.append(alpha)
            if coef is None:
                if betas:
                    theta, y = LA.eigh_tridiagonal(np.array(alphas), np.array(betas), select='i', select_range=(0, 0))
                else:  # SciPy 1.10 refuses an empty off-diagonal
                    theta, y = np.array(alphas), np.ones((1, 1))
                if beta * abs(y[-1, 0]) <= tol * max(1., abs(theta[0])):
                    return theta[0], y[:, 0], kept
            if step == n_steps - 1:
                break
            betas.append(beta)
            prev, q, w = q, w, prev
            q /= beta
        return x
    found = run(min(dim, _LANCZOS_STEPS))
    if not isinstance(found, tuple):
        return None
    theta, y, kept = found
    if kept is None:
        vec = run(len(y), y)
    else:
        vec = np.zeros_like(v0)
        for c, q in zip(y, kept):
            axpy(q, vec, a=c)
    vec /= np.linalg.norm(vec)
    residual = np.empty_like(vec)
    op.apply(vec, residual)
    if np.linalg.norm(residual - theta * vec) > 1e-8 * max(1., abs(theta)):
        return None
    return theta, vec


def _csr(rows: list, cols: list, vals: list, dim: int) -> sp.csr_matrix:
    '''
    Private function. The CSR matrix of the entries (concatenated lists,
    possibly empty), duplicates summed. Grouped by column, then transposed: sorted indices
    without sorting each row.
    '''
    empty = np.zeros(0, np.int64)
    r, c = np.concatenate([empty, *rows]), np.concatenate([empty, *cols])
    v = np.concatenate(vals) if vals else np.zeros(0)
    idx = np.int32 if max(len(v), dim) < 2 ** 31 - 1 else np.int64
    r, c = r.astype(idx, copy=False), c.astype(idx, copy=False)
    t_ptr, t_ind, t_val = np.empty(dim + 1, idx), np.empty(len(v), idx), np.empty(len(v), v.dtype)
    coo_tocsr(dim, dim, len(v), c, r, v, t_ptr, t_ind, t_val)  # the transpose
    ptr, ind, val = np.empty(dim + 1, idx), np.empty(len(v), idx), np.empty(len(v), v.dtype)
    csr_tocsc(dim, dim, t_ptr, t_ind, t_val, ptr, ind, val)
    mat = sp.csr_matrix((val, ind, ptr), shape=(dim, dim))
    mat.has_sorted_indices = True
    mat.sum_duplicates()
    return mat

_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_H01 = np.uint64(0x0101010101010101)


def _popcount(x: NDArray) -> NDArray[np.int64]:
    '''
    Private function. Number of set bits of every element of an integer array.
    '''
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return ((x * _H01) >> np.uint64(56)).astype(np.int64)


@functools.lru_cache(maxsize=8)
def _all_patterns(n_sites: int, n_particles: int) -> NDArray[np.int64]:
    '''
    Private function. Cached (read-only) result of *_patterns*, reused by
    the momentum sectors of one cluster.
    '''
    count = comb(n_sites, n_particles)
    if n_particles == 0:
        out = np.zeros(1, np.int64)
    else:
        sites = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n_sites), n_particles)),
                            dtype=np.int64, count=count * n_particles).reshape(count, n_particles)
        out = np.sort(np.sum(np.left_shift(1, sites), axis=1))
    out.flags.writeable = False
    return out


def _patterns(n_sites: int, n_particles: int) -> NDArray[np.int64]:
    '''
    Private function. Every way to put *n_particles* fermions on *n_sites*
    sites, as bit patterns in increasing order.
    '''
    return _all_patterns(n_sites, n_particles).copy()


def _occupations(patterns: NDArray[np.int64], n_sites: int) -> NDArray[np.float64]:
    '''
    Private function. Occupation numbers, shape (len(patterns), n_sites).
    '''
    return ((patterns[:, None] >> np.arange(n_sites)[None, :]) & 1).astype('f8')


def _hop(patterns: NDArray[np.int64], i: int, j: int):
    r'''
    Private function. :math:`c^\dagger_i c_j` (i != j) on every pattern: the
    patterns it acts on (indices), their images (indices) and the signs.
    '''
    occ_j = (patterns >> j) & 1
    occ_i = (patterns >> i) & 1
    cols = np.flatnonzero(occ_j & (1 - occ_i))
    src = patterns[cols]
    lo, hi = min(i, j), max(i, j)
    between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    signs = 1 - 2 * (_popcount(src & between) & 1)
    rows = np.searchsorted(patterns, src ^ ((1 << i) | (1 << j)))
    return rows, cols, signs


def _hopping_entries(patterns: NDArray[np.int64], h: NDArray, diag: NDArray) -> tuple[list, list, list]:
    '''
    Private function. One species' kinetic energy in the basis *patterns*,
    plus the diagonal *diag*: lists of rows, columns and values.
    '''
    dim = len(patterns)
    rows, cols, vals = [np.arange(dim)], [np.arange(dim)], [diag]
    for i, j in zip(*np.nonzero(h - np.diag(np.diag(h)))):
        r, c, s = _hop(patterns, int(i), int(j))
        rows.append(r)
        cols.append(c)
        vals.append(s * h[i, j])
    return rows, cols, vals



def _pair_coefficients(w: NDArray, tol: float = 1e-12):
    r'''
    Private function. The two-body operator
    :math:`\tfrac12\sum W_{abcd}a^\dagger_aa^\dagger_ba_da_c` as
    :math:`\sum_{a<b,\,c<d} C_{ab,cd}\,a^\dagger_aa^\dagger_ba_da_c`: the
    pairs (c, d) annihilated, and for each the pairs (a, b) created with
    their nonzero coefficients.
    '''
    c = (w - w.transpose(1, 0, 2, 3) - w.transpose(0, 1, 3, 2) + w.transpose(1, 0, 3, 2)) / 2
    n = len(w)
    lo, hi = np.triu_indices(n, 1)
    block = c[lo[:, None], hi[:, None], lo[None, :], hi[None, :]]  # (created pair, annihilated pair)
    scale = max(1., float(np.max(np.abs(block)))) if block.size else 1.
    out = []
    for q in range(len(lo)):
        keep = np.flatnonzero(np.abs(block[:, q]) > tol * scale)
        if len(keep):
            out.append((int(lo[q]), int(hi[q]), lo[keep], hi[keep], block[keep, q]))
    return out


def _two_body_entries(patterns: NDArray[np.int64], w: NDArray) -> tuple[list, list, list]:
    '''
    Private function. A two-body operator of spinless fermions in the basis
    *patterns* (each annihilated pair applied to every state at once, with
    all the pairs it creates): lists of rows, columns and values.
    '''
    rows: list = [np.zeros(0, np.int64)]
    cols: list = [np.zeros(0, np.int64)]
    vals: list = [np.zeros(0, w.dtype)]
    for c, d, created_a, created_b, coef in _pair_coefficients(w):
        cols0 = np.flatnonzero(((patterns >> c) & 1) & ((patterns >> d) & 1))
        if not len(cols0):
            continue
        s = patterns[cols0]
        # a_d a_c: (-1)^(occupied below c) (-1)^(occupied below d, after removing c)
        sign0 = _popcount(s & ((1 << c) - 1)) + _popcount(s & ((1 << d) - 1)) - 1
        s2 = s ^ ((1 << c) | (1 << d))
        width = max(1, _CHUNK // len(s2))
        for k in range(0, len(coef), width):
            a, b = created_a[k:k + width], created_b[k:k + width]
            state, pair = np.nonzero((((s2[:, None] >> a) | (s2[:, None] >> b)) & 1) == 0)
            t, a, b = s2[state], a[pair], b[pair]
            # a+_a a+_b: (-1)^(occupied below b) (-1)^(occupied below a), a < b
            sign = sign0[state] + _popcount(t & ((1 << b) - 1)) + _popcount(t & ((1 << a) - 1))
            rows.append(np.searchsorted(patterns, t | (1 << a) | (1 << b)))
            cols.append(cols0[state])
            vals.append((1 - 2 * (sign & 1)) * coef[k:k + width][pair])
    return rows, cols, vals


def project_interaction(states: ArrayLike, V) -> NDArray[np.complex128]:
    r'''
    Get a density-density interaction projected onto a set of
    single-particle states :math:`\phi_a` (e.g. the Bloch states of one
    band of a torus): with :math:`c_r \to \sum_a\phi_a(r)\,a_a`,

    .. math::

        \sum_{r<r'}V_{rr'}n_rn_{r'} \to \frac12\sum_{abcd}W_{abcd}\,
        a^\dagger_aa^\dagger_ba_da_c\, ,\qquad
        W_{abcd} = \sum_{rr'}V_{rr'}\,\phi^*_a(r)\phi^*_b(r')\phi_c(r)\phi_d(r')\, .

    Pass *W* to *exact_diagonalization*, with the projected one-body
    Hamiltonian (``diag`` of the band energies) as *ham*. This is how a
    partially filled flat band is studied on clusters too large for the
    full Fock space (e.g. a fractional Chern insulator).

    Parameters
    ----------
    states : Complex array, shape (N, n)
        Orthonormal single-particle states (columns) on the N sites.
    V : Real symmetric (N, N) matrix with zero diagonal
        Density-density interaction on the sites.

    Returns
    -------
    W : Complex ndarray, shape (n, n, n, n)
    '''
    phi = np.asarray(states, dtype='c16')
    error_handling.orthonormal_states(phi)
    v = V.toarray() if hasattr(V, 'toarray') else np.asarray(V)
    error_handling.density_interaction(v, len(phi))
    v = v.astype('f8')
    n = phi.shape[1]
    pair = (phi.conj()[:, :, None] * phi[:, None, :]).reshape(len(phi), n * n)  # (r, (a, c))
    w = (pair.T @ v @ pair).reshape(n, n, n, n)  # (a, c, b, d)
    return w.transpose(0, 2, 1, 3)


class FockSector():
    r'''
    Basis of the many-body states with :math:`N_\uparrow` spin-up and
    :math:`N_\downarrow` spin-down fermions on *n_sites* sites (or
    :math:`N_\uparrow` spinless ones, with ``n_dn=None``).

    The state of index ``a * len(dn) + b`` has spin-up pattern ``up[a]``
    and spin-down pattern ``dn[b]``: a wave function reshaped to
    ``(len(up), len(dn))`` has the spin-up configurations along its rows.

    Parameters
    ----------
    n_sites : Positive integer, at most 62
    n_up : Integer from 0 to *n_sites*
        Spin-up fermions (or spinless ones).
    n_dn : Integer from 0 to *n_sites*, or None, default None
        Spin-down fermions; None for spinless fermions.
    momentum : Tuple (labels, n_cells, total), or None, default None
        Spinless fermions only: keep the states of one total crystal
        momentum. *labels* (integers, shape (n_sites, d)) is the momentum
        :math:`(m_1, \dots)` of each orbital, in units of
        :math:`\mathbf{b}_\alpha/N_\alpha`, *n_cells* the
        :math:`(N_1, \dots)` of the torus and *total* the sector
        :math:`\sum m \bmod N`. The orbitals are then Bloch states (see
        *project_interaction*), and the Hamiltonian must conserve momentum.

    Attributes
    ----------
    up : Integer ndarray
        Spin-up (or spinless) occupation patterns, bit *i* for site *i*,
        in increasing order.
    dn : Integer ndarray
        Spin-down patterns (the single empty pattern ``[0]`` when spinless).
    dim : Integer
        Number of basis states.
    spinless : Boolean
    '''

    def __init__(self, n_sites: int, n_up: int, n_dn: int | None = None, momentum: tuple | None = None) -> None:
        if isinstance(n_up, np.integer):
            n_up = int(n_up)
        if isinstance(n_dn, np.integer):
            n_dn = int(n_dn)
        error_handling.fock_sector(n_sites, n_up, n_dn)
        self.n_sites, self.n_up = n_sites, n_up
        #: Number of spin-down fermions, None for spinless ones.
        self.n_dn: int | None = n_dn
        self.spinless = n_dn is None
        self.up = _patterns(n_sites, n_up)
        self.dn = _patterns(n_sites, 0 if n_dn is None else n_dn)
        self.momentum = None
        if momentum is not None:
            error_handling.momentum_sector(momentum, n_sites, self.spinless)
            labels = np.asarray(momentum[0], dtype=np.int64).reshape(n_sites, -1)
            cells = np.broadcast_to(np.asarray(momentum[1], dtype=np.int64), labels.shape[1:])
            total = np.broadcast_to(np.asarray(momentum[2], dtype=np.int64), labels.shape[1:])
            self.momentum = (labels, cells, total % cells)
            k = (_occupations(self.up, n_sites) @ labels).astype(np.int64) % cells
            self.up = self.up[np.all(k == total % cells, axis=1)]
        self.dim = len(self.up) * len(self.dn)

    @property
    def sz(self) -> float:
        r'''
        :math:`S_z = (N_\uparrow - N_\downarrow)/2` (0 when spinless).
        '''
        return 0. if self.n_dn is None else (self.n_up - self.n_dn) / 2

    def occupations(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        '''
        Occupation numbers of the spin-up and spin-down patterns.

        Returns
        -------
        occ_up, occ_dn
            Real ndarrays, shapes (len(up), n_sites) and (len(dn), n_sites).
        '''
        return _occupations(self.up, self.n_sites), _occupations(self.dn, self.n_sites)

    def hamiltonian(self, ham, U: float | ArrayLike = 0., V=None, W: ArrayLike | None = None) -> sp.csr_matrix:
        r'''
        Get the sparse Hamiltonian of the sector.

        Parameters
        ----------
        ham : Hermitian matrix, shape (N, N), sparse or dense
            The hoppings :math:`t_{ij}` and onsite energies :math:`t_{ii}`, the
            same for both spins.
        U : Real number, or array of one per site, default 0
            Onsite repulsion :math:`U_i n_{i\uparrow}n_{i\downarrow}`
            (must be 0 for spinless fermions).
        V : Real symmetric (N, N) matrix with zero diagonal, or None, default None
            Density-density interaction :math:`\sum_{i<j}V_{ij}n_in_j`
            (e.g. a constant on the nearest-neighbour bonds).
        W : Complex array, shape (N, N, N, N), or None, default None
            Spinless fermions only: a general two-body interaction
            :math:`\tfrac12\sum_{abcd}W_{abcd}c^\dagger_ac^\dagger_bc_dc_c`,
            Hermitian (:math:`W_{abcd} = W^*_{cdab}`), e.g. from
            *project_interaction*.

        Returns
        -------
        ham : CSR matrix
            Of shape (dim, dim). Real when *ham* and *W* are real, else complex.
        '''
        h, u, v = self._interactions(ham, U, V)
        if self.spinless:
            occ_up = _occupations(self.up, self.n_sites)
            diag_up = 0.5 * np.sum((occ_up @ v) * occ_up, axis=1)
            entries = _hopping_entries(self.up, h, occ_up @ np.diag(h) + diag_up)
            if W is not None:
                w = np.asarray(W)
                error_handling.two_body(w, self.n_sites)
                if self.momentum is not None:
                    error_handling.conserves_momentum(h, w, *self.momentum)
                for part, more in zip(entries, _two_body_entries(self.up, w.real if np.allclose(w.imag, 0.) else w)):
                    part.extend(more)
            return _csr(*entries, self.dim)
        error_handling.spinless_two_body(W)
        h_up, h_dn, diag = self._spinful(h, u, v)
        n_dn = len(self.dn)
        # the hoppings of one spin, the other's pattern a spectator: kron(h_up, 1) and kron(1, h_dn)
        r_up, r_dn = (np.repeat(np.arange(m.shape[0]), np.diff(m.indptr)) for m in (h_up, h_dn))
        rows = [np.arange(self.dim), (r_up[:, None] * n_dn + np.arange(n_dn)).ravel(),
                (np.arange(len(self.up))[:, None] * n_dn + r_dn).ravel()]
        cols = [np.arange(self.dim), (h_up.indices[:, None] * n_dn + np.arange(n_dn)).ravel(),
                (np.arange(len(self.up))[:, None] * n_dn + h_dn.indices).ravel()]
        vals = [diag.ravel(), np.repeat(h_up.data, n_dn), np.tile(h_dn.data, len(self.up))]
        return _csr(rows, cols, vals, self.dim)

    def _spinful(self, h, u, v):
        '''
        Private method. The spinful Hamiltonian as kron(h_up, 1) + kron(1,
        h_dn) + diag: the hoppings of each spin (CSR) and the diagonal,
        shape (len(up), len(dn)).
        '''
        occ_up, occ_dn = self.occupations()
        diag_up = 0.5 * np.sum((occ_up @ v) * occ_up, axis=1)
        diag_dn = 0.5 * np.sum((occ_dn @ v) * occ_dn, axis=1)
        diag = (diag_up[:, None] + diag_dn[None, :] + (occ_up * u) @ occ_dn.T + occ_up @ v @ occ_dn.T
                + (occ_up @ np.diag(h))[:, None] + (occ_dn @ np.diag(h))[None, :])
        h_up, h_dn = (_csr(*(part[1:] for part in _hopping_entries(p, h, np.zeros(0))), len(p))
                      for p in (self.up, self.dn))
        return h_up, h_dn, diag

    def _interactions(self, ham, U, V):
        '''
        Private method. Check and densify the hoppings and interactions.
        '''
        h = ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)
        error_handling.square_matrix(h, 'ham')
        error_handling.ndarray(h, 'ham', self.n_sites)
        error_handling.hermitian_dense(h)
        if np.allclose(h.imag, 0.):
            h = h.real.astype('f8')
        if self.momentum is not None:
            error_handling.conserves_momentum(h, None, *self.momentum)
        u = np.broadcast_to(np.asarray(U, dtype='f8'), (self.n_sites,)).copy() if np.ndim(U) == 0 \
            else np.asarray(U, dtype='f8')
        error_handling.ndarray(u, 'U', self.n_sites)
        error_handling.spinless_onsite(u, self.spinless)
        if V is None:
            v = np.zeros((self.n_sites, self.n_sites))
        else:
            v = V.toarray() if hasattr(V, 'toarray') else np.asarray(V)
        error_handling.density_interaction(v, self.n_sites)
        return h, u, v.astype('f8')


class ExactResult():
    r'''
    Lowest eigenstates of a sector, from *exact_diagonalization*.

    Attributes
    ----------
    energies : Real ndarray
        The lowest energies, in increasing order.
    states : ndarray
        The eigenvectors (columns, shape (dim, n_states)), in the basis of
        *sector*.
    sector : :class:`FockSector`
    '''

    def __init__(self, energies, states, sector) -> None:
        self.energies, self.states, self.sector = energies, states, sector
        self._occ = sector.occupations()

    def _psi(self, state):
        '''
        Private method. Wave function *state*, shape (len(up), len(dn)).
        '''
        error_handling.state_index(state, len(self.energies))
        return self.states[:, state].reshape(len(self.sector.up), len(self.sector.dn))

    def densities(self, state: int = 0):
        r'''
        Get the densities :math:`\langle n_{i\uparrow}\rangle` and
        :math:`\langle n_{i\downarrow}\rangle` of an eigenstate.

        Parameters
        ----------
        state : Integer, default 0
            Index of the eigenstate (0 the lowest).

        Returns
        -------
        n_up, n_dn : Real ndarrays
            The densities on every site (*n_dn* all zero when spinless).
        '''
        p = np.abs(self._psi(state)) ** 2
        return p.sum(axis=1) @ self._occ[0], p.sum(axis=0) @ self._occ[1]

    def density_correlation(self, state: int = 0) -> NDArray[np.float64]:
        r'''
        Get :math:`\langle n_in_j\rangle` (:math:`n_i` summed over spin).

        Parameters
        ----------
        state : Integer, default 0

        Returns
        -------
        corr : Real ndarray, shape (N, N)
        '''
        p = np.abs(self._psi(state)) ** 2
        occ_up, occ_dn = self._occ
        uu = occ_up.T @ (p.sum(axis=1)[:, None] * occ_up)
        dd = occ_dn.T @ (p.sum(axis=0)[:, None] * occ_dn)
        ud = occ_up.T @ p @ occ_dn
        return uu + dd + ud + ud.T

    def double_occupancy(self, state: int = 0) -> NDArray[np.float64]:
        r'''
        Get :math:`\langle n_{i\uparrow}n_{i\downarrow}\rangle` on every site.
        The local moment is
        :math:`\langle (n_{i\uparrow} - n_{i\downarrow})^2\rangle = \langle n_i\rangle - 2\langle n_{i\uparrow}n_{i\downarrow}\rangle`.

        Parameters
        ----------
        state : Integer, default 0

        Returns
        -------
        d : Real ndarray
        '''
        error_handling.spinful_sector(self.sector.spinless)
        p = np.abs(self._psi(state)) ** 2
        return np.sum((p @ self._occ[1]) * self._occ[0], axis=0)

    def spin_correlation(self, state: int = 0) -> NDArray[np.float64]:
        r'''
        Get :math:`\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle`. The sum of
        all its elements is :math:`S(S+1)`; its diagonal is
        :math:`\tfrac34\langle(n_{i\uparrow} - n_{i\downarrow})^2\rangle`.

        Parameters
        ----------
        state : Integer, default 0

        Returns
        -------
        corr : Real ndarray, shape (N, N)
        '''
        error_handling.spinful_sector(self.sector.spinless)
        psi = self._psi(state)
        p = np.abs(psi) ** 2
        occ_up, occ_dn = self._occ
        uu = occ_up.T @ (p.sum(axis=1)[:, None] * occ_up)
        dd = occ_dn.T @ (p.sum(axis=0)[:, None] * occ_dn)
        ud = occ_up.T @ p @ occ_dn
        corr = (uu + dd - ud - ud.T) / 4
        n = self.sector.n_sites
        for i in range(n):
            for j in range(i + 1, n):
                # S+_i S-_j = -(c+_{i up} c_{j up})(c+_{j dn} c_{i dn})
                ru, cu, su = _hop(self.sector.up, i, j)
                rd, cd, sd = _hop(self.sector.dn, j, i)
                if not (len(ru) and len(rd)):
                    continue
                moved = (su[:, None] * sd[None, :]) * psi[np.ix_(cu, cd)]
                x = -np.vdot(psi[np.ix_(ru, rd)], moved)
                # <S_i.S_j> gets (<S+_i S-_j> + <S-_i S+_j>)/2 = Re <S+_i S-_j>
                corr[i, j] += x.real
                corr[j, i] += x.real
        occ = self.densities(state)
        corr[np.diag_indices(n)] = 0.75 * (occ[0] + occ[1] - 2 * self.double_occupancy(state))
        return corr

    def total_spin(self, state: int = 0) -> float:
        r'''
        Get the total spin *S*, from
        :math:`S(S+1) = \|S^+\psi\|^2 + S_z(S_z+1)`. Within a degenerate
        multiplet the eigensolver may return a mixture of spins, whose *S*
        is then not a half-integer.

        Parameters
        ----------
        state : Integer, default 0

        Returns
        -------
        S : Real number
        '''
        error_handling.spinful_sector(self.sector.spinless)
        psi = self._psi(state)
        sec = self.sector
        sz = sec.sz
        norm = 0.
        if sec.n_dn and sec.n_up < sec.n_sites:
            up2, dn2 = _patterns(sec.n_sites, sec.n_up + 1), _patterns(sec.n_sites, sec.n_dn - 1)
            target = np.zeros((len(up2), len(dn2)), dtype=psi.dtype)
            for i in range(sec.n_sites):
                cu = np.flatnonzero(((sec.up >> i) & 1) == 0)
                cd = np.flatnonzero((sec.dn >> i) & 1)
                below = (1 << i) - 1
                su = 1 - 2 * (_popcount(sec.up[cu] & below) & 1)
                sd = 1 - 2 * (_popcount(sec.dn[cd] & below) & 1)
                ru = np.searchsorted(up2, sec.up[cu] | (1 << i))
                rd = np.searchsorted(dn2, sec.dn[cd] ^ (1 << i))
                target[np.ix_(ru, rd)] += (su[:, None] * sd[None, :]) * psi[np.ix_(cu, cd)]
            norm = float(np.sum(np.abs(target) ** 2))
        s_s1 = norm + sz * (sz + 1)
        return float((np.sqrt(1 + 4 * s_s1) - 1) / 2)


def exact_diagonalization(
    ham, n_up: int, n_dn: int | None = None, U: float | ArrayLike = 0., V=None, n_states: int = 1,
    W: ArrayLike | None = None, momentum: tuple | None = None,
) -> ExactResult:
    r'''
    Get the lowest eigenstates of the (extended) Hubbard model of a small
    cluster, exactly, in the sector of :math:`N_\uparrow` and
    :math:`N_\downarrow` electrons (see :mod:`tbkit.manybody`).

    The spin-up and spin-down hoppings are those of *ham*, so this is the
    exact counterpart of :func:`tbkit.meanfield.hubbard_mean_field` on the
    same matrix and *U*. Sectors of up to :data:`DENSE_MAX` states are
    diagonalized densely; larger ones by Lanczos (the ground state) or
    ``eigsh`` (several states), from a fixed starting vector so that results
    are reproducible, with sparse products in the threads of
    :func:`set_workers`.

    Parameters
    ----------
    ham : Hermitian matrix, shape (N, N), sparse or dense
        Single-particle Hamiltonian, e.g. *System.ham*.
    n_up : Integer from 0 to N
        Spin-up electrons (or spinless fermions, with ``n_dn=None``).
    n_dn : Integer from 0 to N, or None, default None
        Spin-down electrons; None for spinless fermions.
    U : Real number, or array of one per site, default 0
        Onsite repulsion (0 for spinless fermions).
    V : Real symmetric (N, N) matrix with zero diagonal, or None, default None
        Density-density interaction :math:`\sum_{i<j}V_{ij}n_in_j`.
    n_states : Positive integer, default 1
        Number of lowest states, at most the dimension of the sector.
    W : Complex array, shape (N, N, N, N), or None, default None
        Spinless fermions only: a general two-body interaction (see
        *FockSector.hamiltonian*), e.g. from *project_interaction*.
    momentum : Tuple (labels, n_cells, total), or None, default None
        Spinless fermions only: the sector of one total crystal momentum
        (see :class:`FockSector`).

    Returns
    -------
    result : :class:`ExactResult`

    Examples
    --------
    The Hubbard dimer at half filling::

        res = exact_diagonalization([[0., -1.], [-1., 0.]], 1, 1, U=4.)
        res.energies[0]             # (U - sqrt(U^2 + 16 t^2)) / 2 = -0.828
        res.total_spin()            # 0, a singlet
    '''
    h = ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)
    error_handling.square_matrix(h, 'ham')
    sector = FockSector(len(h), n_up, n_dn, momentum)
    error_handling.positive_int(n_states, 'n_states')
    error_handling.n_states(n_states, sector.dim)
    if sector.dim <= DENSE_MAX or n_states >= sector.dim - 1:
        energies, states = LA.eigh(sector.hamiltonian(h, U, V, W).toarray(), subset_by_index=(0, n_states - 1))
    else:
        if sector.spinless:
            op: _Sparse | _Kron = _Sparse(sector.hamiltonian(h, U, V, W))
        else:
            parts = sector._interactions(h, U, V)
            error_handling.spinless_two_body(W)
            op = _Kron(*sector._spinful(*parts))
        v0 = np.random.default_rng(0).standard_normal(sector.dim).astype(op.dtype)
        found = _lanczos(op, v0) if n_states == 1 else None
        if found is not None:
            energies, states = np.array([found[0]]), found[1][:, None]
        else:
            linear = sla.LinearOperator(op.shape, matvec=_matvec(op), dtype=op.dtype)
            energies, states = sla.eigsh(linear, k=n_states, which='SA', v0=v0, tol=1e-12)
            order = np.argsort(energies)
            energies, states = energies[order], states[:, order]
    return ExactResult(energies, states, sector)
