r"""
Tight-Binding models on finite lattices, in real space.

A :class:`System` is a finite lattice with its onsite energies and hoppings. It
gives the energy levels, the states and what follows from them: Green's
functions, occupations, local Chern marker.

The hoppings are stored in *System.hop*, a structured array with one row per
bond, and the Hamiltonian in *System.ham*, a sparse matrix. The modifiers
(disorder, defects, magnetic field) edit the hoppings: call them after
*set_hopping* and before *get_ham*, then *get_eig*.
"""
from __future__ import annotations

from typing import Callable

from numpy.typing import ArrayLike

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sparse
import scipy.linalg as LA
import scipy.sparse.linalg as SLA
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee
from scipy.spatial import cKDTree
import numpy.random as rand
npc = np.char  # `import numpy.char` needs NumPy >= 2.0
from itertools import product
from math import sin, cos
import tbkit.error_handling as error_handling
import tbkit.occupation as occupation
import tbkit.values as values
from tbkit.lattice import Lattice, COOR_DTYPE, TAG_LEN, _tag_pair


PI = np.pi
ATOL = 1e-3
#: Hopping dtype (neighbour order, sites *i* and *j*, angle (degrees), tags of
#: the two sites, amplitude).
HOP_DTYPE = [('n', 'u2'), ('i', 'u4'), ('j', 'u4'),
                       ('ang', 'f8'), ('tag', 'U{}'.format(2 * TAG_LEN)), ('t', 'c16')]


def _upper(ang: NDArray) -> NDArray:
    '''
    Private function.
    Mask of the bond angles (in degrees, from np.arctan2) that point into the
    half-plane :math:`[0, 180)`, within ATOL: a bond at -1e-14 degrees counts as
    horizontal (0), one at 179.99999 as pointing the other way.
    '''
    return (ang >= -ATOL) & (ang < 180. - ATOL)


def _vector_angles(d: NDArray[np.float64]) -> NDArray[np.float64]:
    '''
    Private function. Angles (degrees) of the bond vectors *d* (shape
    (bonds, space_dim)), with the vertical-bond rule of *System.get_distances*.
    '''
    ang = 180 / PI * np.arctan2(d[:, 1], d[:, 0])
    if d.shape[1] == 3:
        vertical = np.hypot(d[:, 0], d[:, 1]) < 1e-6 * np.maximum(np.linalg.norm(d, axis=1), 1.)
        ang[vertical & (d[:, 2] > 0)] = 0.
        ang[vertical & (d[:, 2] <= 0)] = -180.
    return ang


def _banded_eigvals(ham: sparse.csr_matrix) -> NDArray[np.float64] | None:
    '''
    Private function. All the eigenvalues of the sparse Hermitian *ham* from
    its bands, once reverse Cuthill-McKee has gathered the matrix elements
    around the diagonal, or None if they fill more than 1/40 of the matrix,
    where the dense solver takes over. A sample of width W and length L has
    about W bands: the cost is of order W (W L)^2 instead of (W L)^3, and the
    memory W^2 L instead of (W L)^2.
    '''
    n = ham.shape[0]
    perm = reverse_cuthill_mckee(ham, symmetric_mode=True)
    coo = ham[perm][:, perm].tocoo()
    row, col = coo.row.astype(int), coo.col.astype(int)
    width = int(np.max(row - col, initial=0))
    if 40 * (width + 1) > n:
        return None
    data = coo.data if coo.data.imag.any() else coo.data.real
    lower = row >= col
    bands = np.zeros((width + 1, n), data.dtype)
    bands[row[lower] - col[lower], col[lower]] = data[lower]
    return LA.eigvals_banded(bands, lower=True)


def _inertia(ham: sparse.csc_matrix, sigma: float, overlap: sparse.csc_matrix | None = None) -> int:
    '''
    Private function. The number of eigenvalues of the Hermitian *ham* below
    *sigma* (Sylvester's law of inertia): the negative pivots of the sparse
    LDL^dagger factorization of ham - sigma, from SuperLU with a symmetric
    permutation and diagonal pivots. Should SuperLU still exchange rows (or
    find an exactly zero pivot), the count comes from the dense spectrum.
    With an *overlap* S (positive definite), the eigenvalues are those of
    H v = E S v, and ham - sigma S has the same inertia as their E - sigma.
    '''
    metric = sparse.identity(ham.shape[0], format='csc') if overlap is None else overlap
    shifted = (ham - sigma * metric).tocsc()
    try:
        lu = SLA.splu(shifted, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                      options={'SymmetricMode': True})
    except RuntimeError:  # exactly singular
        lu = None
    if lu is None or not np.array_equal(lu.perm_r, lu.perm_c):
        return int(np.sum(LA.eigvalsh(ham.toarray(), metric.toarray()) < sigma))
    return int(np.sum(lu.U.diagonal().real < 0))


def _slice_pairs(
    ham: sparse.csc_matrix, lo: float, hi: float, count: int, sigma: float,
    overlap: sparse.csc_matrix | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    r'''
    Private function. The *count* eigenpairs of the Hermitian *ham* in
    [lo, hi), by shift-invert Lanczos about *sigma* with deflation: one
    factorization of ham - sigma, then passes of ARPACK on
    :math:`P(H - \sigma)^{-1}P`, *P* projecting out the eigenvectors already
    found. Lanczos from one start vector finds one vector of a degenerate
    eigenspace at a time (it may also return a vector twice); deflation
    makes the missing ones dominant. Every candidate is orthogonalized
    against those kept, and kept only if it is independent of them. With an
    *overlap* S, all of this holds in the scalar product of S:
    :math:`P = 1 - XX^\dagger S` for the eigenvectors *X* found.
    '''
    n = ham.shape[0]
    metric = sparse.identity(n, format='csc') if overlap is None else overlap
    lu = SLA.splu((ham - sigma * metric).tocsc())
    found = np.zeros((n, 0), 'c16')
    values: list[float] = []
    rng = np.random.default_rng(0)
    for _ in range(count + 2):
        if len(values) == count:
            break

        def solve(x, basis=found):
            x = np.asarray(x, dtype='c16')
            y = lu.solve(x - metric @ (basis @ (basis.conj().T @ x)))
            return y - basis @ (basis.conj().T @ (metric @ y))

        op = SLA.LinearOperator((n, n), matvec=solve, dtype='c16')
        v0 = rng.standard_normal(n) + 0j
        v0 -= found @ (found.conj().T @ (metric @ v0))
        k = min(count - len(values) + 2, n - found.shape[1] - 2)
        en, vec = SLA.eigsh(ham, k=k, M=overlap, sigma=sigma, OPinv=op, v0=v0)
        for e, v in zip(en, vec.T):
            if lo <= e < hi:
                v = v / np.sqrt(np.vdot(v, metric @ v).real)
                v = v - found @ (found.conj().T @ (metric @ v))
                norm = np.sqrt(np.vdot(v, metric @ v).real)
                if norm > 0.5:
                    found = np.column_stack([found, v / norm])
                    values.append(float(e))
    error_handling.slice_count(len(values), count, lo, hi)
    return np.array(values), found


def _window_pairs(
    ham, e_min: float, e_max: float, eigenvec: bool, n_slice: int, overlap: sparse.csc_matrix | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128] | None]:
    '''
    Private function. All the eigenvalues in [e_min, e_max] of the sparse
    Hermitian *ham*, sorted, and with *eigenvec* their eigenvectors
    (columns), by spectrum slicing (see *System.get_eig_window*), for
    H v = E S v with an *overlap* S.
    '''
    ham = sparse.csc_matrix(ham, dtype='c16')
    n = ham.shape[0]
    # the ends move out by delta, so that no count factorizes H - sigma
    # at an eigenvalue (see get_eig_sparse), and the split points by
    # delta from the midpoints, where symmetric spectra have levels
    delta = 1e-9 * (1. + max(abs(e_min), abs(e_max)) + abs(ham).max())
    lo, hi = e_min - delta, e_max + delta
    counts = {lo: _inertia(ham, lo, overlap), hi: _inertia(ham, hi, overlap)}
    total = counts[hi] - counts[lo]
    if total + 2 > n - 2:  # the window holds (almost) the whole spectrum
        metric = None if overlap is None else overlap.toarray()
        if eigenvec:
            en, vec = LA.eigh(ham.toarray(), metric)
        else:
            en, vec = LA.eigvalsh(ham.toarray(), metric), None
        keep = (en >= lo) & (en < hi)
        return en[keep], None if vec is None else vec[:, keep]
    slices, todo = [], [(lo, hi)]
    while todo:
        a, b = todo.pop()
        count = counts[b] - counts[a]
        if count > n_slice and b - a > 1e3 * delta:
            mid = (a + b) / 2. + delta
            counts[mid] = _inertia(ham, mid, overlap)
            todo += [(mid, b), (a, mid)]
        elif count:
            slices.append((a, b, count))
    values, vectors = [], []
    for a, b, count in sorted(slices):
        en, vec = _slice_pairs(ham, a, b, count, (a + b) / 2. + delta, overlap)
        values.append(en)
        vectors.append(vec)
    en = np.concatenate(values) if values else np.zeros(0)
    ind = np.argsort(en, kind='stable')
    if not eigenvec:
        return en[ind], None
    return en[ind], np.concatenate(vectors, axis=1)[:, ind] if vectors else np.zeros((n, 0), 'c16')


def _log_det(mat: sparse.csc_matrix) -> complex:
    '''
    Private function. log det of a sparse matrix, from its SuperLU
    factorization (imaginary part modulo 2 pi).
    '''
    lu = SLA.splu(mat)
    n = mat.shape[0]
    odd = 0
    for perm in (lu.perm_r, lu.perm_c):  # parity: n minus the number of cycles
        graph = sparse.csr_matrix((np.ones(n), (np.arange(n), perm)), shape=(n, n))
        odd += n - connected_components(graph, directed=False)[0]
    return complex(np.sum(np.log(lu.U.diagonal().astype('c16')))) + 1j * PI * (odd % 2)


def _winding(ham: sparse.csc_matrix, metric: sparse.csc_matrix, box: tuple, delta: float) -> int | None:
    r'''
    Private function. The number of eigenvalues of H v = E S v (*metric* S) in
    the rectangle *box* (re_lo, re_hi, im_lo, im_hi) of the complex plane, by
    the argument principle: the winding of det(z S - H) along its edges. The
    phase of a determinant of N levels turns up to N times faster than that
    of a number, so its change over a step cannot be read modulo 2 pi alone:
    it is predicted by the trapezoid rule from the logarithmic derivatives
    at both ends (from a second factorization at *delta* from each), and the
    step is cut until the prediction agrees with the change, in phase
    (modulo 2 pi) and in modulus, and both derivatives agree. None if a step falls below 10 *delta*: an
    eigenvalue lies on the edge.
    '''
    def node(z):
        value = _log_det((z * metric - ham).tocsc())
        ratio = _log_det(((z + delta) * metric - ham).tocsc()) - value
        return z, value, complex(ratio.real, np.angle(np.exp(1j * ratio.imag))) / delta

    x0, x1, y0, y1 = box
    corners = [node(z) for z in (complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1))]
    todo = [(corners[i], corners[(i + 1) % 4], False) for i in range(4)]
    phase = 0.
    while todo:
        first, last, checked = todo.pop()
        step = last[0] - first[0]
        predicted = step * (first[2] + last[2]) / 2.
        change = last[1] - first[1]
        miss = complex(change.real - predicted.real, np.angle(np.exp(1j * (change.imag - predicted.imag))))
        # the derivatives at both ends differ by 4 / step or more for each level
        # next to the step, which a change of 2 pi (two levels) would hide
        good = abs(miss) < 0.5 and abs(step * (last[2] - first[2])) < 2.
        if good and checked:
            phase += predicted.imag + miss.imag
            continue
        if abs(step) < 10. * delta:
            return None
        # off the middle, where a symmetric spectrum may cancel both errors; a
        # step is accepted only as part of one that was cut
        mid = node(first[0] + 0.4371 * step)
        todo += [(first, mid, True), (mid, last, True)]
    return int(np.rint(phase / (2. * PI)))


class _RegionSlice:
    r'''
    Private class. The eigenvalues of H v = E S v near the centre of a
    rectangle, by shift-invert block Arnoldi. *basis* is an orthonormal basis
    of the invariant subspace found so far, Schur vectors rather than
    eigenvectors, so that a defective level is no special case. Another
    *search* projects it out, and finds further copies of degenerate levels.
    '''
    block = 4

    def __init__(self, ham, metric, box):
        self.box, self.n = box, ham.shape[0]
        self.sigma = complex(box[0] + box[1], box[2] + box[3]) / 2.
        self.radius = np.hypot(box[1] - box[0], box[3] - box[2]) / 2.
        scale = 1e-9 * (1. + abs(self.sigma) + abs(ham).max())  # see System.get_eig_sparse
        self.sigma += complex(scale, scale)
        self.radius += 2. * scale
        self.metric = metric
        self.lu = SLA.splu((ham - self.sigma * metric).tocsc())
        self.basis = np.zeros((self.n, 0), 'c16')
        self.rng = np.random.default_rng(0)

    def _inverse(self, x):
        return self.lu.solve(self.metric @ np.asarray(x, dtype='c16'))

    def search(self, k: int) -> bool:
        '''
        Add to the basis the eigenvalues within the radius of the rectangle,
        apart from missed copies; False (and nothing added) if they are more
        than *k* or did not converge.
        '''
        q, b = self.basis.shape[1], self.block
        top = min(3 * k + 60, self.n - q)  # the largest Krylov space
        # columns past the whole space stay zero
        vec = np.zeros((self.n, q + top + 2 * b), 'c16', order='F')
        vec[:, :q] = self.basis
        hess = np.zeros((top + 2 * b, top + b), 'c16')

        def append(w, m, column=None):
            # orthonormalize w against the first q + m vectors, twice; an
            # invariant subspace (nothing left of w) goes on with a random vector
            size, coef = LA.norm(w), np.zeros(q + m, 'c16')
            for _ in range(2):
                c = vec[:, :q + m].conj().T @ w
                w = w - vec[:, :q + m] @ c
                coef += c
            left = LA.norm(w)
            if column is not None:
                hess[:m, column] = coef[q:]
            if left > 1e-13 * size and q + m < self.n:
                vec[:, q + m] = w / left
                if column is not None:
                    hess[m, column] = left
            elif q + m < self.n:
                append(self.rng.standard_normal(self.n) + 0j, m)

        for m in range(b):
            append(self.rng.standard_normal(self.n) + 0j, m)
        m, check = 0, min(k + 20, top)
        while True:
            new = self._inverse(vec[:, q + m:q + m + b])
            for i in range(b):
                append(new[:, i], m + b + i, m + i)
            m += b
            if m < check:
                continue
            m = min(m, top)
            _, z, p = LA.schur(hess[:m, :m], output='complex', sort=lambda x: abs(x) * self.radius >= 1.)
            size = LA.norm(hess[:m, :m], 2)
            error = LA.norm(hess[m:m + b, :m] @ z[:, :p]) if m < top or top < self.n - q else 0.
            if error < max(1e-11 / self.radius, 1e-14 * size):
                if p <= k:
                    self.basis = np.concatenate([self.basis, vec[:, q:q + m] @ z[:, :p]], axis=1)
                return p <= k
            if m >= top:
                return False
            check = min(m + max(m // 3, b), top)

    def pairs(self) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        '''
        The eigenvalues of the subspace inside the rectangle, and their vectors.
        '''
        if not self.basis.shape[1]:  # SciPy < 1.14 refuses an empty matrix
            return np.zeros(0, 'c16'), self.basis
        theta, y = LA.eig(self.basis.conj().T @ self._inverse(self.basis))
        # the inverse is singular where S is, never on the subspace found
        en = self.sigma + 1. / theta
        x0, x1, y0, y1 = self.box
        keep = (en.real >= x0) & (en.real < x1) & (en.imag >= y0) & (en.imag < y1)
        return en[keep], self.basis @ y[:, keep]


class System():
    r'''
    Solve the Tight-Binding eigenvalue problem of a lattice defined
    by the class **Lattice**.

    Parameters
    ----------
    lat : **Lattice** instance
    periodic : Boolean, or tuple of booleans (one per primitive vector), default False
        Periodic boundary conditions along the
        primitive vectors :math:`\mathbf{a}_i`: the sample is then the
        :math:`n_1\mathbf{a}_1\times n_2\mathbf{a}_2\,(\times n_3\mathbf{a}_3)`
        box of *lat.get_lattice* wrapped into a torus (True), or a cylinder
        (e.g. ``(True, False)``, periodic along :math:`\mathbf{a}_1` only).
        *lat.get_lattice* must have been called; sites may be removed
        afterwards (vacancies), but not moved. Every distance and bond
        angle is then that of the shortest image, so the neighbour orders of
        *set_hopping* include the bonds that wrap around, with their short
        bond vector; a bond order reaching half-way around the torus is
        refused (it would be ambiguous). A uniform magnetic field
        (*set_magnetic_field*) and the local Chern marker need open
        boundaries; *get_bott_index* is the Chern number of a torus.

    Notes
    -----
    Up to *dense_max* sites (default 200), the distances between all pairs
    of sites are computed (and kept in *vec_hop*). Larger lattices only look
    for the neighbours they need, with a k-d tree, up to the largest
    neighbour order a call asks for: memory and time then grow linearly
    with the number of sites (*vec_hop* stays empty). Both give the same
    bonds; the k-d tree is already faster from a few hundred sites (20-90x
    at 1000-5000 sites). On a torus the k-d tree takes over from
    *dense_max_periodic* sites (default 64), where it is already faster.
    '''

    #: Largest lattice (number of sites) whose pairwise distances are all computed.
    dense_max = 200
    #: The same limit for a torus (*periodic*).
    dense_max_periodic = 64

    def __init__(self, lat: Lattice, periodic: bool | tuple[bool, ...] = False) -> None:
        error_handling.lat(lat)
        self.periodic = error_handling.periodic(periodic, len(lat.prim_vec))
        if periodic is True:
            error_handling.has_periods(lat.prim_vec)
        if any(self.periodic):
            error_handling.torus_lattice(lat.n1)
        self.lat = lat
        self.sites = self.lat.sites  # used to check if sites changes
        self.coor_hop = np.array([], dtype=COOR_DTYPE)
        self.vec_hop = np.array([], dtype=[('dis', 'f8'),  ('ang', 'f8')]) # Hopping distances and angles
        self.dist_uni = np.array([], 'f8')  # Different hopping distances
        #: Bonds found so far, a dictionary with the neighbour order as key. Used by
        #: *set_hopping*, to search each order only once.
        self.store_hop: dict = {}
        #: Hoppings, one row per bond (dtype *HOP_DTYPE*).
        self.hop = np.array([], dtype=HOP_DTYPE)
        #: Onsite energies, one per site.
        self.onsite = np.array([], 'c16')
        # Value functions (see tbkit.values): (directed bond keys, function)
        # of the hoppings whose row of `hop` holds a factor 't', and (site
        # indices, function) of the onsite terms added to `onsite`.
        self._hop_values: list = []
        self._onsite_values: list = []
        self._value_rows_cache: tuple | None = None  # see _value_rows
        #: Hamiltonian, a sparse matrix (see *get_ham*).
        self.ham = sparse.csr_matrix(([], ([], [])), shape=(self.lat.sites, self.lat.sites))
        #: Eigenenergies (see *get_eig*).
        self.en = np.array([], 'c16')
        #: Right eigenvectors, one per column, in the order of *en*.
        self.rn: NDArray[np.complex128] = np.array([], 'c16')
        #: Left eigenvectors, one per column. Empty unless they are requested
        #: (see *get_eig*).
        self.ln: NDArray[np.complex128] = np.array([], 'c16')
        #: Intensities :math:`|\psi|^2`, one row per site and one column per state.
        self.intensity: NDArray[np.float64] = np.array([], 'f8')
        #: Sublattice polarizations, the weight of each state (row) on each
        #: sublattice (column, in the order of *lat.tags*).
        self.pola: NDArray[np.float64] = np.array([], 'f8')
        #: Inverse participation ratio of each state (see *get_ipr*).
        self.ipr = np.array([], 'f8')
        #: Petermann factor of each state (see *get_petermann*).
        self.petermann = np.array([], 'f8')
        self.nmax = 0  # number of different hoppings

    def clear_hopping(self) -> None:
        '''
        Remove all the hoppings: empties the structured array *hop*.

        The onsite energies are kept.
        '''
        self.hop = np.array([], dtype=HOP_DTYPE)
        self._hop_values = []

    def get_distances(self, n_orders: int = 1) -> None:
        '''
        Private method.
        Get distances and angles of the edges. The angle is that of the
        bond's projection on the (x, y) plane; in 3D space, a vertical bond
        gets angle 0 pointing up (+z) and -180 pointing down.

        Parameters
        ----------
        n_orders : Positive integer, default 1
            Beyond *dense_max* (*dense_max_periodic* on a torus)
            sites, the number of neighbour orders (distinct distances) needed.
        '''
        error_handling.sites(self.lat.sites)
        if self.lat.sites > (min(self.dense_max, self.dense_max_periodic) if any(self.periodic)
                              else self.dense_max):
            self._sparse_distances(n_orders)
            return
        self._pairs: NDArray | None = None
        if any(self.periodic):
            # shortest images, a block of rows at a time to bound the memory
            coords = self._coords()
            n = len(coords)
            d = np.empty((n, n, coords.shape[1]))
            step = max(1, 1000000 // n)
            for r0 in range(0, n, step):
                d[r0:r0 + step] = self._min_image(coords[None, :, :] - coords[r0:r0 + step, None, :])
            dif = tuple(d[..., c] for c in range(d.shape[-1]))
        else:
            dif = self.lat.distances()
        dist = np.sqrt(sum(d ** 2 for d in dif))
        ang = (180 / PI * np.arctan2(dif[1], dif[0]))
        if len(dif) == 3:
            # 'ang' is the angle of the bond's projection on the (x, y) plane.
            # A vertical bond has no such angle: orient it by dz instead, so
            # that the sign of 'ang' still tells the two directions apart.
            vertical = np.hypot(dif[0], dif[1]) < 1e-6 * np.maximum(dist, 1.)
            ang[vertical & (dif[2] > 0)] = 0.
            ang[vertical & (dif[2] <= 0)] = -180.
        self.vec_hop = np.zeros(dist.shape, dtype=[('dis', 'f8'),  ('ang', 'f8')])
        self.vec_hop['dis'] = dist
        self.vec_hop['ang'] = ang
        self.dist_uni = np.unique(self.vec_hop['dis'].round(4))

    def _coords(self) -> NDArray[np.float64]:
        '''
        Private method. Site coordinates, shape (sites, space_dim).
        '''
        return np.stack([self.lat.coor[f] for f in ('x', 'y', 'z')[:self.lat.space_dim]], axis=1)

    def _box(self) -> NDArray[np.float64]:
        '''
        Private method. The vectors n_i a_i of the sample of *get_lattice*, shape (dim, space_dim).
        '''
        counts = np.array((self.lat.n1, self.lat.n2, self.lat.n3)[:len(self.lat.prim_vec)], dtype='f8')
        return counts[:, None] * np.array(self.lat.prim_vec, dtype='f8')

    def _torus(self) -> NDArray[np.float64]:
        '''
        Private method. The periodic vectors n_i a_i, shape (n_periodic, space_dim).
        '''
        return self._box()[list(self.periodic)]

    def _min_image(self, d: NDArray[np.float64]) -> NDArray[np.float64]:
        '''
        Private method. Shortest images of displacements *d* (shape (..., space_dim))
        under the periodic translations: the fractional coordinates along the
        periodic vectors are rounded, then the neighbouring images compared
        (rounding alone can miss the shortest one in a skewed cell). Only
        displacements longer than half the shortest period need that
        comparison: any other image of a shorter one is longer than it.
        '''
        if not any(self.periodic):
            return d
        torus, frac_of, shortest = self._periodic_geometry()
        shape = d.shape
        d = d.reshape(-1, shape[-1])  # 2D, for fast matrix products
        d = d - np.rint(d @ frac_of) @ torus
        sq = np.einsum('ij,ij->i', d, d)
        far = np.flatnonzero(sq > (shortest / 2) ** 2)
        start = d[far]
        best, best_sq = start.copy(), sq[far]
        for m in product((-1, 0, 1), repeat=len(torus)):
            if any(m):
                cand = start + np.array(m, dtype='f8') @ torus
                cand_sq = np.einsum('ij,ij->i', cand, cand)
                shorter = cand_sq < best_sq - 1e-12
                best[shorter], best_sq[shorter] = cand[shorter], cand_sq[shorter]
        d[far] = best
        return d.reshape(shape)

    def _bond_vectors(self, i: NDArray, j: NDArray) -> NDArray[np.float64]:
        '''
        Private method. Bond vectors from sites *i* to sites *j*, shape
        (len(i), space_dim): the shortest image on a torus.
        '''
        coords = self._coords()
        return self._min_image(coords[j] - coords[i])

    def _wrapped(self, i: NDArray, j: NDArray) -> NDArray:
        '''
        Private method. Mask of the bonds i -> j that wrap around the torus
        (their shortest image is not the straight segment between the sites).
        '''
        coords = self._coords()
        return np.linalg.norm(self._bond_vectors(i, j) - (coords[j] - coords[i]), axis=1) > ATOL

    def _shortest_period(self) -> float:
        '''
        Private method. Length of the shortest nonzero periodic translation
        (infinite with open boundaries).
        '''
        if not any(self.periodic):
            return np.inf
        return self._periodic_geometry()[2]

    def _periodic_geometry(self) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        '''
        Private method. The periodic vectors (*_torus*), the matrix giving the
        fractional coordinates along them (d @ matrix) and the length of the
        shortest nonzero periodic translation, kept while the sample's box
        and boundaries stay the same.
        '''
        box = self._box()
        key = (box.tobytes(), tuple(self.periodic))
        cache = getattr(self, '_geometry_cache', None)
        if cache is None or cache[0] != key:
            torus = self._torus()
            frac_of = np.linalg.pinv(box)[:, list(self.periodic)]
            m = np.array([m for m in product(range(-2, 3), repeat=len(torus)) if any(m)], dtype='f8')
            shortest = float(np.sqrt(np.min(np.einsum('ij,ij->i', m @ torus, m @ torus))))
            cache = self._geometry_cache = (key, (torus, frac_of, shortest))
        return cache[1]

    def _near_pairs(self, tree: cKDTree, coords: NDArray[np.float64], radius: float) -> NDArray:
        '''
        Private method. Pairs i < j of sites closer than *radius* (shortest
        image on a torus, from the images of the sites under the periodic
        translations of -1, 0, +1 periods), in no particular order.
        '''
        if not any(self.periodic):
            return tree.query_pairs(radius, output_type='ndarray')
        torus, frac_of, shortest = self._periodic_geometry()
        n = len(coords)
        # an image shifted by +1 (-1) period along a periodic vector lies
        # within *radius* of a site only if the original lies within
        # radius * |g| (g: that row of the reciprocal basis) of the far end
        # (the near end) of the sample: only those sites are imaged
        frac = coords @ frac_of
        reach = radius * np.linalg.norm(frac_of, axis=0)
        near_hi = frac <= frac.max(axis=0) - 1. + reach
        near_lo = frac >= frac.min(axis=0) + 1. - reach
        images, owner = [coords], [np.arange(n)]
        for m in product((-1, 0, 1), repeat=len(torus)):
            if any(m):
                keep = np.ones(n, bool)
                for k, mk in enumerate(m):
                    if mk:
                        keep &= near_hi[:, k] if mk > 0 else near_lo[:, k]
                idx = np.flatnonzero(keep)
                images.append(coords[idx] + np.array(m, dtype='f8') @ torus)
                owner.append(idx)
        found = cKDTree(np.concatenate(images)).query_pairs(radius, output_type='ndarray')
        # a < b: the sites come first, so a is a site, b a site or an image
        found = found[found[:, 0] < n]
        a, b = found[:, 0].astype('i8'), np.concatenate(owner)[found[:, 1]].astype('i8')
        if 2 * radius < shortest:
            # at most one image of a site within radius of another, and the
            # pair i < j found twice (j an image of a shift, i one of the
            # opposite shift): keep the first
            keep = a < b
            return np.column_stack([a[keep], b[keep]])
        i, j = np.minimum(a, b), np.maximum(a, b)
        keep = i < j
        # one integer key per pair, deduplicated by a sort: much faster than
        # np.unique on rows
        key = np.sort(i[keep] * n + j[keep])
        key = key[np.diff(key, prepend=-1) != 0]
        return np.column_stack([key // n, key % n])

    def _sparse_distances(self, n_orders: int) -> None:
        '''
        Private method. The pairs of sites up to the *n_orders*-th distinct
        distance (or all of them), from a k-d tree: the search radius grows
        until that many distinct distances are found, every pair within it
        being found.
        '''
        coords = self._coords()
        tree = cKDTree(coords)
        # a first radius from a sample of sites (any start radius gives the
        # same result: the search grows it until enough distances are found)
        near = tree.query(coords[::max(1, len(coords) // 64)], k=2)[0][:, 1]
        radius = max(np.min(near[near > 1e-9]) if np.any(near > 1e-9) else 1., 1e-6)
        span = np.max(np.ptp(coords, axis=0)) * np.sqrt(coords.shape[1]) + radius
        if any(self.periodic):
            # grow the radius on the open sample first (no images: much
            # cheaper), up to its (n_orders+1)-th distance, then search the
            # torus from there
            while radius <= span:
                found = tree.query_pairs(radius * (1. + 1e-6) + ATOL, output_type='ndarray')
                d = coords[found[:, 1]] - coords[found[:, 0]]
                uni = np.unique(np.sqrt(np.einsum('ij,ij->i', d, d)).round(4))
                if len(uni) >= n_orders + 1:
                    radius = uni[n_orders]
                    break
                radius *= 1.5
        while True:
            pairs = self._near_pairs(tree, coords, radius * (1. + 1e-6) + ATOL)
            vec = self._bond_vectors(pairs[:, 0], pairs[:, 1])
            dis = np.sqrt(np.einsum('ij,ij->i', vec, vec))
            uni = np.unique(dis.round(4))
            if len(uni) >= n_orders + 1 or radius > span:
                break
            radius *= 1.5
        self.vec_hop = np.array([], dtype=[('dis', 'f8'), ('ang', 'f8')])
        self._pairs, self._pair_dis, self._pair_vec = pairs, dis, vec
        # the (n+1)-th distance may be incomplete: keep the first n_orders
        self.dist_uni = np.concatenate([[0.], uni[:n_orders] if radius <= span else uni])

    def print_distances(self, n: int = 1) -> None:
        r'''
        Print distances and positive angles (in degrees) :math:`\phi_+\in[0, 180)`
        of the nth shortest edges. Negative angles are given by:
        :math:`\phi_-= \phi_+-180` and :math:`\phi_-\in[-180, 0)`.

        Parameters
        ----------
        n : Positive integer
            Number of shortest edges.
        '''
        error_handling.sites(self.lat.sites)
        error_handling.positive_int(n, 'n')
        self.get_distances(n)
        self.nmax = len(self.dist_uni) - 1
        error_handling.positive_int_lim(n, 'n', self.nmax)
        print('\n{} different distances between sites:'.format(self.nmax))
        print('\nDistances between sites:')
        for i, d in enumerate(self.dist_uni[1: n+1]):
            if i == 0:
                hop_name = 'st'
            elif i == 1:
                hop_name = 'nd'
            elif i == 2:
                hop_name = 'rd'
            else:
                hop_name = 'th'
            print('{}{} hopping, length: {:.3f}'.format(i+1, hop_name, d))
            print('\twith positive angles:')
            print('\t', np.unique(self.get_bonds(i + 1)[2].round(4)))

    def set_onsite(self, dict_onsite: dict[str, complex]) -> None:
        '''
        Set onsite energies.

        Parameters
        ----------
        dict_onsite : Dictionary
            key: sublattice tag, val: onsite
            energy, or a value function ``onsite(site, **params)``, evaluated
            by ``get_ham(**params)``. *site* is a structured array of the
            sites of that tag (fields 'x', 'y', ('z'), 'tag', 'index'); the
            function returns one energy, or one per site. *set_onsite_dis*
            adds to it.

        Examples
        --------
        Example usage::

            # Line-Centered Square lattice
            sys.set_onsite({'a': -1j, 'b': -2j})
            # a gate voltage V across the sample, set by get_ham(V=...)
            sys.set_onsite({'a': lambda site, V: V * site['x'] / 10, 'b': 0.})
            sys.get_ham(V=0.5)
        '''
        error_handling.sites(self.lat.sites)
        error_handling.set_onsite(dict_onsite, self.lat.tags)
        self.onsite = np.zeros(self.lat.sites, 'c16')
        self._onsite_values = []
        for tag, on in dict_onsite.items():
            if callable(on):
                self._onsite_values.append((np.flatnonzero(self.lat.coor['tag'] == tag), on))
            else:
                self.onsite[self.lat.coor['tag'] ==tag] = on

    def get_bonds(self, n: int) -> tuple[NDArray, NDArray, NDArray]:
        '''
        Private method.
        Get every bond of the nth shortest length once, oriented from *i* to *j*
        so that its angle lies in :math:`[0, 180)`.

        The sign of *hop['ang']* is what marks a hopping as belonging to the
        upper or the lower part of the Hamiltonian (see *get_ham*). Sites sorted
        by (y, x), as *get_lattice* leaves them, give that orientation for
        :math:`i < j`, but *rotation*, *clean_coor*, *+=*, ... reorder the
        sites, so the orientation is taken from the angle itself.

        Returns
        -------
        i, j : Integer ndarrays
            Bond end points.
        ang : Real ndarray
            Bond angles, in degrees, in :math:`[0, 180)`.
        '''
        error_handling.torus_size(self.dist_uni[n], self._shortest_period(), n)
        if self._pairs is not None:
            sel = np.isclose(self.dist_uni[n], self._pair_dis, atol=ATOL)
            i, j, d = self._pairs[sel, 0], self._pairs[sel, 1], self._pair_vec[sel]
            # a bond reaches less than half-way around the torus (checked
            # above): its reverse is the opposite vector
            up = _upper(_vector_angles(d))
            i, j, d = np.where(up, i, j), np.where(up, j, i), np.where(up[:, None], d, -d)
            order = np.lexsort((j, i))
            return i[order], j[order], np.maximum(_vector_angles(d[order]), 0.)
        ind = np.argwhere(np.isclose(self.dist_uni[n], self.vec_hop['dis'], atol=ATOL))
        ind = ind[_upper(self.vec_hop['ang'][ind[:, 0], ind[:, 1]])]
        ang = np.maximum(self.vec_hop['ang'][ind[:, 0], ind[:, 1]], 0.)
        return ind[:, 0], ind[:, 1], ang

    def fill_store_hop(self, n: int) -> None:
        '''
        Private method.

        Store in *store_hop* indices, positive angles, and tags
        of a given type of hopping (see *get_bonds*).
        '''
        i, j, ang = self.get_bonds(n)
        hop = np.zeros(len(i), dtype=HOP_DTYPE[:-1])
        hop['i'] = i
        hop['j'] = j
        hop['ang'] = ang
        hop['tag'] = npc.add(self.lat.coor['tag'][i], self.lat.coor['tag'][j])
        self.store_hop[n] = hop

    def set_hopping(self, list_hop: list[dict], upper_part: bool = True) -> None:
        r'''
        Set lattice hoppings.

        Parameters
        ----------
        list_hop : List of Dictionaries
            Dictionary with keys ('n', 'ang', 'tag', 't') where:

                * 'n' Positive integer, type of hoppings:

                    * 'n': 1 for nearest neighbours.
                    * 'n': 2 for next-nearest neighbours.  
                    * 'n': 3 for next-next-nearest neighbours.  
                    * etc...

                * 'ang' value, float, angle, in deg, of the hoppings. (optional).

                    Hopping angles are given by the method *print_distances*.

                        * If :math:`ang \in[0, 180)`, fill the Hamiltonian upper part.
                        * If :math:`ang \in[-180, 0)`, fill the Hamiltonian lower part.

                * 'tag' string of two one-character tags (``'ab'``), or a
                  pair of tags (``('Mo', 'S')``) (optional).

                    Hopping tags: bonds from a site of the first sublattice
                    to one of the second (stored as ``tag_i + tag_j``).

                * 't' Complex number, or value function.

                    Hopping value. A value function ``t(site_i, site_j, **params)``
                    is evaluated by ``get_ham(**params)``: *site_i* and *site_j*
                    are structured arrays of the bonds' end points (fields 'x',
                    'y', ('z'), 'tag', 'index'), and it returns one value, or
                    one per bond (see the example below). Modifiers applied
                    afterwards (*set_peierls_phase*, *set_hopping_dis*, ...)
                    multiply it.
        upper_part : Boolean, default True
            * True, get the hoppings with angles in :math:`[0, 180)`, *i.e.* fill
              the Hamiltonian upper part.
            * False, get the reversed hoppings, with angles in :math:`[-180, 0)`,
              *i.e.* fill the Hamiltonian lower part.

        Examples
        --------
        Example usage::

            # fill upper part:
            sys.set_hopping([{'n': 1, 't': 1.}])
            # fill lower part:
            sys.set_hopping([{'n': 1, 't': 1.}], upper_part=False)
            # fill upper part: specifying the angles:
            sys.set_hopping([{'n': 1, 'ang': 0., 't': 1.}, {'n': 1, 'ang': 90., 't': 2.}])
            # fill lower part:
            sys.set_hopping([{'n': 1, 'ang': -180., 't': 1.}, {'n': 1, 'ang': -90., 't': 2.}],
                                       upper_part=False)
            # fill upper part: specifying the tags:
            sys.set_hopping([{'n': 1, 'tag': 'ab', 't': 1.}, {'n': 1, 'tag': 'ba', 't': 2.}])
            # fill lower part:
            sys.set_hopping([{'n': 1, 'tag': 'ab', 't': 1.}, {'n': 1, 'tag': 'ba', 't': 2.}],
                                       upper_part=False)
            # fill upper part: specifying the angles and tags:
            sys.set_hopping([{'n': 1, 'ang': 0., 'tag': 'ab', 't': 1.},
                                        {'n': 1, 'ang': 0., 'tag': 'ba', 't': 2.},
                                        {'n': 1, 'ang': 90., 'tag': 'ab', 't': 3.},
                                        {'n': 1, 'ang': 90., 'tag': 'ba', 't': 4.}])
            # fill lower part:
            sys.set_hopping([{'n': 1, 'ang': -180., 'tag': 'ab', 't': 1.},
                                        {'n': 1, 'ang': -180., 'tag': 'ba', 't': 2.},
                                        {'n': 1, 'ang': -90., 'tag': 'ab', 't': 3.},
                                        {'n': 1, 'ang': -90., 'tag': 'ba', 't': 4.}],
                                       upper_part=False)
            # value function: a hopping that decays along x, swept without
            # rebuilding the model
            sys.set_hopping([{'n': 1, 't': lambda si, sj, t0, xi: t0 * np.exp(-si['x'] / xi)}])
            for xi in (5., 10., 20.):
                sys.get_ham(t0=1., xi=xi)

        .. note::

            A Hermitian hopping matrix can be built using only
            its upper part OR only its lower part. The full matrix is then
            built automatically by Hermitian conjugation.

            If both the upper AND the lower parts are used to build the hopping
            matrix, no Hermitian conjugation is performed, *i.e.* a non-Hermitian
            hopping matrix can be built.
        '''
        error_handling.sites(self.lat.sites)
        error_handling.boolean(upper_part, 'upper_part')
        self.get_distances(error_handling.max_order(list_hop))
        self.nmax = len(self.dist_uni) - 1
        error_handling.set_hopping(list_hop, self.nmax)
        list_n = np.unique([dic['n'] for dic in list_hop])
        # fill, if needed self.store_hop
        self.check_sites()
        for n in list_n:
            if n not in self.store_hop:
                self.fill_store_hop(n)
        # fill self.hop
        for dic in list_hop:
            if len(dic) == 2:
                size = len(self.store_hop[dic['n']])
                if upper_part:
                    mask = (self.hop['n'] == dic['n']) & (self.hop['ang'] >= 0)
                else:
                    mask = (self.hop['n'] == dic['n']) & (self.hop['ang'] < 0)
                if np.sum(mask):
                    self.hop = self.hop[np.logical_not(mask)]
                ind = np.ones(size, bool)
                hop = self.set_given_hopping(dic['n'], size, dic, ind, upper_part=upper_part)
            elif len(dic) == 3 and 'ang' in dic:
                error_handling.angle(dic['ang'], np.unique(self.store_hop[dic['n']]['ang']), upper_part)
                if dic['ang'] >= 0:
                    ang_store = dic['ang']
                else:
                    ang_store = dic['ang'] + 180.
                size = np.sum(np.isclose(ang_store, self.store_hop[dic['n']]['ang'], atol=ATOL))
                mask = (self.hop['n'] == dic['n']) & np.isclose(self.hop['ang'], dic['ang'], atol=ATOL)
                if np.sum(mask):
                    self.hop = self.hop[np.logical_not(mask)]
                ind = np.isclose(ang_store, self.store_hop[dic['n']]['ang'], atol=ATOL)
                error_handling.index(ind, dic)
                hop = self.set_given_hopping(dic['n'], size, dic, ind, upper_part=upper_part)
            elif len(dic) == 3 and 'tag' in dic:
                pair = _tag_pair(dic['tag'])
                if upper_part:
                    tag_store = pair
                else:
                    tag_store = pair[::-1]
                size = np.sum(self._tag_mask(self.store_hop[dic['n']], tag_store))
                mask = ((self.hop['n'] == dic['n']) & self._tag_mask(self.hop, pair))
                if upper_part:
                    mask &= self.hop['ang'] >= 0
                else:
                    mask &= self.hop['ang'] < 0
                if np.sum(mask):
                    self.hop = self.hop[np.logical_not(mask)]
                ind = self._tag_mask(self.store_hop[dic['n']], tag_store)
                error_handling.index(ind, dic)
                hop = self.set_given_hopping(dic['n'], size, dic, ind, upper_part=upper_part)
            else:
                error_handling.angle(dic['ang'], np.unique(self.store_hop[dic['n']]['ang']), upper_part=upper_part)
                pair = _tag_pair(dic['tag'])
                error_handling.tag(''.join(pair), np.unique(self.store_hop[dic['n']]['tag']))
                if dic['ang'] >= 0:
                    ang_store = dic['ang']
                else:
                    ang_store = dic['ang'] + 180.
                if upper_part:
                    tag_store = pair
                else:
                    tag_store = pair[::-1]
                size = np.sum(self._tag_mask(self.store_hop[dic['n']], tag_store) & 
                                       (np.isclose(ang_store, self.store_hop[dic['n']]['ang'], atol=ATOL)))
                bool1 = (self.hop['n'] == dic['n']) & self._tag_mask(self.hop, pair)
                bool2 = np.isclose(self.hop['ang'], dic['ang'], atol=ATOL)
                mask = bool1 & bool2
                if np.sum(mask):
                    self.hop = self.hop[np.logical_not(mask)]
                ind = (self._tag_mask(self.store_hop[dic['n']], tag_store) & 
                          (np.isclose(ang_store, self.store_hop[dic['n']]['ang'], atol=ATOL)))
                error_handling.index(ind, dic)
                hop = self.set_given_hopping(dic['n'], size, dic, ind, upper_part=upper_part)
            self.hop = np.concatenate([self.hop, hop])
            self._assign_hopping(np.arange(len(self.hop) - len(hop), len(self.hop)), dic['t'])

    def _tag_mask(self, hop: NDArray, pair: tuple[str, str]) -> NDArray:
        '''
        Private method. Mask of the bonds of *hop* from a site tagged
        *pair[0]* to a site tagged *pair[1]* (exact for tags of any length,
        unlike a match on the concatenated ``hop['tag']``).
        '''
        tags = self.lat.coor['tag']
        return (tags[hop['i']] == pair[0]) & (tags[hop['j']] == pair[1])

    def check_sites(self) -> None:
        '''
        Private method.
        Check if the number of sites was changed after calling the 
        method system.set_hopping().
        '''
        if self.sites != self.lat.sites:
             self.store_hop = {}
             self.sites = self.lat.sites

    def set_given_hopping(
        self, n: int, size: int, dic: dict, mask: NDArray, upper_part: bool,
    ) -> NDArray:
        '''
        Private method.
        Fill self.hop. 

        Parameters
        ----------
        n : Integer
            Hopping type.
        size : Integer
            Number of hoppings.
        dic : Dictionary
            Hopping dictionary.
        mask : np.ndarray
            Mask.
        upper_part : Boolean
            If True, keep the orientation of *store_hop*
            (angles in [0, 180)), else reverse it.
        '''
        hop = np.empty(size, dtype=HOP_DTYPE)
        hop['n'] = dic['n']
        hop['t'] = 1. if callable(dic['t']) else dic['t']
        if upper_part:
            hop['i'] = self.store_hop[n]['i'][mask]
            hop['j'] = self.store_hop[n]['j'][mask]
            hop['ang'] = self.store_hop[n]['ang'][mask]
            hop['tag'] = self.store_hop[n]['tag'][mask]
        else:
            hop['i'] = self.store_hop[n]['j'][mask]
            hop['j'] = self.store_hop[n]['i'][mask]
            hop['ang'] = self.store_hop[n]['ang'][mask] - 180
            hop['tag'] = npc.add(self.lat.coor['tag'][hop['i']], 
                                            self.lat.coor['tag'][hop['j']])
        return hop

    def set_hopping_manual(self, dict_hop: dict[tuple[int, int], complex], upper_part: bool = True) -> None:
        '''
        Set hoppings manually.

        Parameters
        ----------
        dict_hop : Dictionary of hoppings
            key: hopping indices, val: hopping values.
        upper_part : Boolean, default True
            * True, fill the Hamiltonian upper part.
            * False, fill the Hamiltonian lower part.

        Examples
        --------
        Example usage::

            sys.set_hopping_manual({(0, 1): 1., (1, 2): 2.})
        '''
        error_handling.sites(self.lat.sites)
        error_handling.set_hopping_def(None, dict_hop, self.lat.sites, 'dict_hop', same_site=True)
        hop = np.zeros(len(dict_hop), dtype=HOP_DTYPE)
        i = [h[0] for h in dict_hop.keys()]
        j = [h[1] for h in dict_hop.keys()]
        t = [val for val in dict_hop.values()]
        hop['i'],  hop['j']= i, j
        hop['t'] = t 
        hop['tag'] = npc.add(self.lat.coor['tag'][i], 
                                        self.lat.coor['tag'][j])
        d = self._bond_vectors(np.array(i, int), np.array(j, int))
        ang = 180 / PI * np.arctan2(d[:, 1], d[:, 0])
        if upper_part:
            ang[ang < 0] += 180
        else:
            ang[ang >= 0] -= 180
        hop['ang'] = ang
        self.hop = np.concatenate([self.hop, hop])
        self._assign_hopping(np.arange(len(self.hop) - len(hop), len(self.hop)), hop['t'])

    def get_bonds_within(self, cutoff: float, r_min: float = 0.) -> tuple[NDArray, NDArray, NDArray[np.float64]]:
        r'''
        The pairs of sites at a distance between *r_min* and *cutoff*, both
        included within the tolerance of 0.001 of the neighbour orders.

        Parameters
        ----------
        cutoff : Positive real number
            Longest distance; on a torus, less than half its shortest period.
        r_min : Real number, default 0
            Shortest distance.

        Returns
        -------
        i, j : Integer ndarrays, shape (bonds,)
            Sites, i < j.
        d : Real ndarray, shape (bonds, space_dim)
            Vectors from i to j (shortest image on a torus).
        '''
        error_handling.sites(self.lat.sites)
        error_handling.bond_range(r_min, cutoff, self._shortest_period())
        coords = self._coords()
        pairs = self._near_pairs(cKDTree(coords), coords, cutoff + ATOL).astype(int)
        i, j = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].T
        d = self._bond_vectors(i, j)
        keep = np.linalg.norm(d, axis=1) >= r_min - ATOL
        return i[keep], j[keep], d[keep]

    def set_hopping_distance(self, cutoff: float, t: complex | Callable, r_min: float = 0.) -> None:
        r'''
        Set every hopping of length between *r_min* and *cutoff* (see
        *get_bonds_within*), where neighbour orders mean nothing: quasicrystals,
        amorphous networks, strained or relaxed lattices. The other bonds are
        kept, those of these pairs of sites are replaced.

        Parameters
        ----------
        cutoff : Positive real number
            Longest bond.
        t : Number or function
            Hopping, or a function of the bond vectors
            :math:`\mathbf{d} = \mathbf{r}_j - \mathbf{r}_i` (array of shape
            (bonds, space_dim), across the boundary of a torus included)
            returning the matrix elements :math:`\langle i|H|j\rangle`, with
            :math:`t(-\mathbf{d}) = t(\mathbf{d})^*`.
        r_min : Real number, default 0
            Shortest bond.

        Examples
        --------
        Example usage::

            sys.set_hopping_distance(1., -1.)       # the tile edges of a tiling
            sys.set_hopping_distance(3., lambda d: -np.exp(1. - np.linalg.norm(d, axis=1)))
        '''
        if not callable(t):
            error_handling.number(t, 't')
        i, j, d = self.get_bonds_within(cutoff, r_min)
        error_handling.bonds_found(len(i))
        # get_ham reads one triangle: every bond points into the upper half-plane
        flip = ~_upper(_vector_angles(d))
        i, j, d = np.where(flip, j, i), np.where(flip, i, j), np.where(flip[:, None], -d, d)
        if callable(t):
            val = np.asarray(t(d), dtype='c16')
            error_handling.bond_function(val, np.asarray(t(-d), dtype='c16'), len(d))
        else:
            val = np.full(len(d), t, dtype='c16')
        hop = np.zeros(len(d), dtype=HOP_DTYPE)
        hop['i'], hop['j'] = i, j
        hop['tag'] = npc.add(self.lat.coor['tag'][i], self.lat.coor['tag'][j])
        hop['ang'] = np.maximum(_vector_angles(d), 0.)
        n = self.lat.sites
        old_i, old_j = self.hop['i'].astype('i8'), self.hop['j'].astype('i8')
        same = np.isin(np.minimum(old_i, old_j) * n + np.maximum(old_i, old_j),
                       np.minimum(i, j) * n + np.maximum(i, j))
        self.hop = np.concatenate([self.hop[~same], hop])
        self._assign_hopping(np.arange(len(self.hop) - len(hop), len(self.hop)), val)

    def _assign_hopping(self, rows: NDArray, t) -> None:
        '''
        Private method. Set the values of the rows *rows* (indices or mask)
        of *hop* to *t*: number(s), or a value function (the rows then hold
        the factor 1). It replaces any value function set on the same bonds.
        '''
        keys = self._bond_keys(rows)
        self._hop_values = [(k[~np.isin(k, keys)], f) for k, f in self._hop_values]
        self._hop_values = [(k, f) for k, f in self._hop_values if k.size]
        if callable(t):
            self.hop['t'][rows] = 1.
            self._hop_values.append((keys, t))
        else:
            self.hop['t'][rows] = t

    def _bond_keys(self, rows: NDArray | slice) -> NDArray[np.int64]:
        '''
        Private method. One integer per directed bond (i, j) of the rows *rows* of *hop*.
        '''
        keys = self.hop['i'][rows].astype('i8')
        keys <<= 32
        keys |= self.hop['j'][rows]
        return keys

    def _sites(self) -> NDArray:
        '''
        Private method. All the sites, as passed to value functions (see *tbkit.values.sites*).
        '''
        return values.sites(self._coords(), self.lat.coor['tag'], np.arange(self.lat.sites))

    def _value_rows(self) -> list:
        '''
        Private method. For each value function of *_hop_values*, the rows of
        *hop* holding its bonds (``np.isin(keys, k)``, as a slice when they
        are contiguous). Cached while the bond keys of *hop* and the key arrays
        of *_hop_values* stay the same, so that sweeps of *get_ham* skip the search.
        '''
        keys = self._bond_keys(slice(None))
        cache = getattr(self, '_value_rows_cache', None)
        if (cache is not None and len(cache[1]) == len(self._hop_values)
                and all(a is b for a, (b, _) in zip(cache[1], self._hop_values))
                and np.array_equal(cache[0], keys)):
            return cache[2]
        order: NDArray | None = None
        found: list = []
        for k, _ in self._hop_values:
            # As np.isin(keys, k) but much faster: a binary search of k in the
            # sorted keys of hop (a stable argsort, nearly linear on the sorted
            # runs that set_hopping concatenates) when these are unique.
            if np.array_equal(keys, k):
                found.append(slice(None))
                continue
            if order is None:
                order = np.argsort(keys, kind='stable')
                sorted_keys = keys[order]
                unique = bool(np.all(sorted_keys[1:] > sorted_keys[:-1]))
            if unique:
                pos = np.searchsorted(sorted_keys, k).clip(max=keys.size - 1)
                rows = np.sort(order[pos[sorted_keys[pos] == k]], kind='stable')
                rows = rows[np.r_[True, rows[1:] != rows[:-1]]]  # np.unique, faster
            else:
                rows = np.flatnonzero(np.isin(keys, k))
            contiguous = rows.size and rows[-1] - rows[0] + 1 == rows.size
            found.append(slice(int(rows[0]), int(rows[-1]) + 1) if contiguous else rows)
        self._value_rows_cache = (keys, [k for k, _ in self._hop_values], found)
        return found

    def _hop_t(self, params: dict) -> NDArray[np.complex128]:
        '''
        Private method. The hopping values of *hop*, value functions evaluated with *params*.
        '''
        t = self.hop['t'].copy()
        if not self._hop_values:
            return t
        i, j = self.hop['i'], self.hop['j']
        sites = self._sites()
        for rows, (_, func) in zip(self._value_rows(), self._hop_values):
            t[rows] *= values.evaluate(func, (sites[i[rows]], sites[j[rows]]), params, len(i[rows]))
        return t

    def _onsite_e(self, params: dict) -> NDArray[np.complex128]:
        '''
        Private method. The onsite energies, value functions evaluated with *params*.
        '''
        onsite = self.onsite.copy()
        if self._onsite_values:
            sites = self._sites()
            for idx, func in self._onsite_values:
                onsite[idx] += values.evaluate(func, (sites[idx],), params, len(idx))
        return onsite

    def set_hopping_dis(self, alpha: complex) -> None:
        '''
        Set uniform hopping disorder. 

        Parameters
        ----------
        alpha : Complex or Real number
            Disorder strength.

        Examples
        --------
        Example usage::

            sys.set_hopping_dis(alpha=0.1)
        '''
        error_handling.empty_hop(self.hop)
        error_handling.number(alpha, 'alpha')
        self.hop['t'] *= 1. + alpha * rand.uniform(-1., 1., len(self.hop))

    def set_peierls_phase(self, phase: Callable[..., NDArray]) -> None:
        r'''
        Apply the Peierls substitution to the existing hoppings, to
        capture the effect of an orbital magnetic field:

        .. math::

            t_{ij} \to t_{ij}\, e^{i\phi_{ij}}\, ,\quad
            \phi_{ij} = \frac{2\pi}{\Phi_0}\int_{\mathbf{r}_i}^{\mathbf{r}_j}
            \mathbf{A}\cdot d\mathbf{l}

        where :math:`\mathbf{A}` is the vector potential, integrated along
        the straight bond from site :math:`i` to site :math:`j`.

        Must be called after *set_hopping* / *set_hopping_manual* (it
        rescales the existing hoppings *in place*) and before *get_ham*.
        For a uniform perpendicular field, use the convenience method
        *set_magnetic_field* instead.

        Parameters
        ----------
        phase : Callable
            ``phase(xi, yi, xj, yj)`` returns
            :math:`\phi_{ij}`, the (real-valued) Peierls phase for the bond
            from :math:`(x_i, y_i)` to :math:`(x_j, y_j)`. Called with
            Numpy arrays (one value per hopping in *sys.hop*). With periodic
            boundaries, :math:`(x_j, y_j)` is the end of the short bond, i.e.
            the image of site :math:`j` next to site :math:`i`, which lies
            outside the sample for a bond that wraps around. The vector
            potential must then be consistent with the torus: periodic (a
            field of zero net flux), or uniform (a flux threading the holes
            of the torus, i.e. twisted boundary conditions).

        Notes
        -----
        .. note::

            *get_ham* automatically assigns the reversed bond its complex
            conjugate, so the Hamiltonian stays Hermitian as long as
            *phase* is antisymmetric under swapping :math:`i` and
            :math:`j` -- true for the line integral of any vector
            potential, since reversing the integration path negates it.

        Examples
        --------
        Example usage::

            # Peierls phase from a uniform field via the Landau gauge
            # A = (0, B x): the same field as set_magnetic_field(alpha),
            # just in a different (equally valid) gauge.
            alpha = 0.01
            sys.set_peierls_phase(lambda xi, yi, xj, yj:
                                              2 * np.pi * alpha * (yj - yi) * (xi + xj) / 2)
        '''
        error_handling.empty_hop(self.hop)
        error_handling.is_callable(phase, 'phase')
        self.hop['t'] *= self._peierls_factor(phase, self.hop['i'].astype(int), self.hop['j'].astype(int))

    def _peierls_factor(self, phase: Callable[..., NDArray], i: NDArray, j: NDArray) -> NDArray[np.complex128]:
        r'''
        Private method. :math:`e^{i\phi_{ij}}` of the bonds from sites *i* to
        sites *j* (the end of the short bond, outside the sample if it wraps around).
        '''
        xi, yi = self.lat.coor['x'][i], self.lat.coor['y'][i]
        d = self._bond_vectors(i, j)
        phi = np.asarray(phase(xi, yi, xi + d[:, 0], yi + d[:, 1]))
        if np.iscomplexobj(phi):
            return np.broadcast_to(np.exp(1j * phi), i.shape)
        factor = np.empty(i.shape, 'c16')  # faster than a complex exponential
        factor.real, factor.imag = np.cos(phi), np.sin(phi)
        return factor

    def set_magnetic_field(self, alpha: float) -> None:
        r'''
        Set a uniform perpendicular magnetic field via the Peierls
        substitution (see *set_peierls_phase*), using the symmetric gauge
        :math:`\mathbf{A} = \frac{B}{2}(-y, x)`:

        .. math::

            \phi_{ij} = \pi\alpha\,(x_iy_j - x_jy_i)

        Parameters
        ----------
        alpha : Real number
            Flux density :math:`B/\Phi_0`, in flux
            quanta per unit area (in the lattice's length units) -- *i.e.*
            the flux through a region of area :math:`S` is
            :math:`\alpha S` flux quanta.

        Examples
        --------
        Example usage::

            # one flux quantum per 100 unit cells of a lattice with
            # lattice constant 1:
            sys.set_magnetic_field(alpha=0.01)

        Open boundaries only: on a torus the symmetric gauge is not
        periodic, and a uniform field needs a quantized total flux and
        magnetic boundary conditions.
        '''
        error_handling.not_periodic(self.periodic, 'set_magnetic_field')
        error_handling.real_number(alpha, 'alpha')
        self.set_peierls_phase(lambda xi, yi, xj, yj: PI * alpha * (xi*yj - xj*yi))

    def set_onsite_dis(self, alpha: complex) -> None:
        '''
        Set uniform onsite disorder. 

        Parameters
        ----------
        alpha : Complex or Real number
            Disorder strength.

        Examples
        --------
        Example usage::

            sys.set_onsite_dis(alpha=0.1)
        '''
        error_handling.empty_onsite(self.onsite)
        error_handling.number(alpha, 'alpha')
        self.onsite += alpha * rand.uniform(-1., 1., self.lat.sites)

    def set_onsite_def(self, onsite_def: dict[int, complex]) -> None:
        '''
        Set specific onsite energies.

        Parameters
        ----------
        onsite_def : Dictionary
            key: site indices, val: onsite values.

        Examples
        --------
        Example usage::

            sys.set_onsite_def({0: 1., 1: -1j})
        '''
        error_handling.empty_onsite(self.onsite)
        error_handling.set_onsite_def(onsite_def, self.lat.sites)
        for i, o in onsite_def.items():
            self.onsite[i] = o
        self._onsite_values = [(idx[~np.isin(idx, list(onsite_def))], f) for idx, f in self._onsite_values]

    def set_hopping_def(self, hopping_def: dict[tuple[int, int], complex]) -> None:
        '''
        Set specific hoppings. 

        Parameters
        ----------
        hopping_def : Dictionary of hoppings
            key: hopping indices :math:`(i, j)`, val: hopping value :math:`t_{ij}`.
            If *sys.hop* stores the bond the other way round, as :math:`(j, i)`
            (only one direction is stored for a Hermitian Hamiltonian), that
            entry is set to :math:`t_{ij}^*`, so that :math:`H_{ij} = t_{ij}`.
            A pair that is not a hopping of *sys.hop* is ignored.

        Examples
        --------
        Example usage::

            sys.set_hopping_def({(0, 1): 1., (1, 2): -1j})
        '''
        error_handling.empty_hop(self.hop)
        error_handling.set_hopping_def(self.hop, hopping_def, self.lat.sites)
        for key, val in hopping_def.items():
            cond = (self.hop['i'] == key[0]) & (self.hop['j'] == key[1])
            if cond.any():
                self._assign_hopping(cond, val)
                continue
            cond = (self.hop['i'] == key[1]) & (self.hop['j'] == key[0])
            self._assign_hopping(cond, np.conj(val))

    def set_new_hopping(self, list_hop: list[dict], ind: NDArray) -> None:
        '''
        Private method.
        Set new hoppings.

        Parameters
        ----------
        list_hop : List of Dictionary (see set_hopping definition)
        ind : List
            List of indices.
        '''
        for dic in list_hop:
            if len(dic) == 2:
                self._assign_hopping(ind, dic['t'])
            elif len(dic) == 3 and 'ang' in dic:
                self._assign_hopping(ind & np.isclose(self.hop['ang'], dic['ang'], atol=ATOL), dic['t'])
            elif len(dic) == 3 and 'tag' in dic:
                self._assign_hopping(ind & self._tag_mask(self.hop, _tag_pair(dic['tag'])), dic['t'])
            else:
                self._assign_hopping(ind & self._tag_mask(self.hop, _tag_pair(dic['tag']))
                                                  & np.isclose(self.hop['ang'], dic['ang'], atol=ATOL), dic['t'])

    def find_square(self, xlims: tuple[float, float], ylims: tuple[float, float]) -> NDArray:
        '''
        Private method.
        Find hoppings within the square.

        Parameters
        ----------
        xlims : List or Tuple
            :math:`x` interval.
        ylims : List or Tuple
            :math:`y` interval.
        '''
        error_handling.lims(xlims)
        error_handling.lims(ylims)
        in1 = (self.lat.coor['x'][self.hop['i']] >= xlims[0]) & \
                 (self.lat.coor['y'][self.hop['i']] >= ylims[0]) & \
                 (self.lat.coor['x'][self.hop['j']] >= xlims[0]) & \
                 (self.lat.coor['y'][self.hop['j']] >= ylims[0])
        in2 = (self.lat.coor['x'][self.hop['i']] <= xlims[1]) & \
                 (self.lat.coor['y'][self.hop['i']] <= ylims[1]) & \
                 (self.lat.coor['x'][self.hop['j']] <= xlims[1]) & \
                 (self.lat.coor['y'][self.hop['j']] <= ylims[1])
        return in1 * in2

    def find_ellipse(self, rx: float, ry: float, x0: float, y0: float) -> NDArray:
        '''
        Private method.
        Find hoppings within the ellipse.

        Parameters
        ----------
        rx : Positive Float
            Radius along :math:`x`.
        ry : Positive Float
            Radius along :math:`y`.
        x0 : Float
            :math:`x` center.
        y0 : Float
            :math:`y` center.
        '''
        in1 = (self.lat.coor['x'][self.hop['i']] - x0) ** 2 / rx ** 2 + \
                 (self.lat.coor['y'][self.hop['i']] - y0) ** 2 / ry ** 2 <= 1.
        in2 = (self.lat.coor['x'][self.hop['j']] - x0) ** 2 / rx ** 2 + \
                 (self.lat.coor['y'][self.hop['j']] - y0) ** 2 / ry ** 2 <= 1.
        return in1 * in2

    def change_hopping_square(
        self, list_hop: list[dict], xlims: tuple[float, float], ylims: tuple[float, float] = (-1., 1.),
    ) -> None:
        '''
        Change the values of the hoppings whose two sites both lie in
        the rectangle *xlims* x *ylims*.

        Parameters
        ----------
        list_hop : List of Dictionary (see set_hopping definition)
        xlims : List or Tuple
            :math:`x` interval.
        ylims : List or Tuple, default [-1, 1]
            :math:`y` interval.
        '''
        error_handling.empty_hop(self.hop)
        error_handling.set_hopping(list_hop, self.nmax)
        ind = self.find_square(xlims, ylims)
        self.set_new_hopping(list_hop, ind)

    def change_hopping_ellipse(
        self, list_hop: list[dict], rx: float, ry: float, x0: float = 0., y0: float = 0.,
    ) -> None:
        '''
        Change the values of the hoppings whose two sites both lie in
        the ellipse of radii *rx*, *ry* centered at (*x0*, *y0*).

        Parameters
        ----------
        list_hop : List of Dictionary (see set_hopping definition)
        rx : Positive Float
            Radius along :math:`x`.
        ry : Positive Float
            Radius along :math:`y`.
        x0 : Float, default 0
            :math:`x` center.
        y0 : Float, default 0
            :math:`y` center.
        '''
        error_handling.empty_hop(self.hop)
        error_handling.set_hopping(list_hop, self.nmax)
        error_handling.positive_real(rx, 'rx')
        error_handling.positive_real(ry, 'ry')
        error_handling.real_number(x0, 'x0')
        error_handling.real_number(y0, 'y0')
        ind = self.find_ellipse(rx, ry, x0, y0)
        self.set_new_hopping(list_hop, ind)

    def get_coor_hop(self) -> None:
        '''
        Get the site coordinates in hopping space, stored in *coor_hop*.

        Only the nearest-neighbour hoppings count: each bond keeps its angle, and
        its length is the real part of the hopping. See *Plot.lattice_hop*.
        '''
        error_handling.empty_hop(self.hop)
        visited = np.zeros(self.lat.sites, 'u2')
        self.coor_hop = np.zeros(self.lat.sites, dtype=COOR_DTYPE)
        self.coor_hop['tag'] = self.lat.coor['tag']
        hop = self.hop[self.hop['n'] == 1]
        hop_down = np.copy(hop)
        hop_down['i'] = hop['j']
        hop_down['j'] = hop[ 'i']
        hop_down['ang'] = -180 + hop['ang']
        hop = np.concatenate([hop, hop_down])
        i_visit = np.min(hop['i'])
        while True:
            hs = hop[hop['i'] == i_visit]
            for h in hs:
                if visited[h['j']] == 2:
                    continue
                self.coor_hop['x'][h['j']] = self.coor_hop['x'][i_visit] + \
                    h['t'].real*cos(PI / 180 * h['ang'])
                self.coor_hop['y'][h['j']] = self.coor_hop['y'][i_visit] + \
                    h['t'].real*sin(PI / 180 * h['ang'])
                visited[h['j']] = 1
            visited[i_visit] = 2
            explored = np.argwhere(visited == 1)
            if not explored.any():
                break
            i_visit = explored[0, 0]

    def get_ham(self, **params) -> None:
        '''
        Get the Tight-Binding Hamiltonian using sys.hop.

        Parameters
        ----------
        params
            Values of the parameters of the value functions given
            to *set_hopping* / *set_onsite*: each function gets the ones its
            signature names (all of them with ``**kwargs``); the others are
            ignored. Only the values are recomputed: sweeping a parameter
            costs one call per point, not a new model.

        Examples
        --------
        Example usage::

            for B in np.linspace(0., 0.1, 50):
                sys.get_ham(B=B)
                sys.get_eig()
        '''
        error_handling.empty_hop(self.hop)
        error_handling.hop_sites(self.hop, self.lat.sites)
        t = self._hop_t(params)
        i, j = self.hop['i'], self.hop['j']
        # One COO -> CSR conversion (duplicates summed) for the triangle, its conjugate
        # transpose and the onsite energies. Summing them as CSR matrices dropped the
        # entries that cancel: keep doing so whenever two terms were added.
        pruned = bool(np.all(self.hop['ang'] >= 0) or np.all(self.hop['ang'] < 0))
        if pruned:
            i, j, t = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([t, t.conj()])
        if self.onsite.size == self.lat.sites:
            pruned = True
            onsite = np.asarray(self._onsite_e(params), dtype=t.dtype)
            if onsite.any():  # zero onsite energies would only be pruned again
                diag = np.arange(self.lat.sites)
                i, j, t = np.concatenate([i, diag]), np.concatenate([j, diag]), np.concatenate([t, onsite])
        self.ham = sparse.coo_matrix((t, (i, j)), shape=(self.lat.sites, self.lat.sites)).tocsr()
        if pruned:
            self.ham.eliminate_zeros()

    def get_eig(self, eigenvec: bool = False, left: bool = False) -> None:
        '''
        Get the eigenergies, eigenvectors and polarisation.

        The eigenenergies alone of a long and narrow Hermitian sample (its
        width below about 1/40 of its number of orbitals) come from a banded
        solver, several times faster than the dense one and without the dense
        matrix. *get_eig_window* gives the states of an energy window of
        larger samples.

        Parameters
        ----------
        eigenvec : Boolean, default False
            If True, get the eigenvectors.
        left : Boolean, default False
            If True, get the left eigenvectors too. 
            Relevant for non-Hermitian matrices.
        '''
        error_handling.empty_ham(self.ham)
        error_handling.boolean(eigenvec, 'eigenvec')
        error_handling.boolean(left, 'left')
        # Drop any left eigenvectors from a previous call: they belong to the
        # previous diagonalization and must not be re-sorted with this one's
        # ordering (get_petermann would then pair the wrong vectors).
        self.ln = np.array([], 'c16')
        if eigenvec:
            if (self.ham.conj().T != self.ham).nnz:
                if not left:
                    self.en, self.rn = LA.eig(self.ham.toarray())
                else:
                    # scipy.linalg.eig returns (w, vl, vr) -- the LEFT
                    # eigenvectors come back before the right ones.
                    self.en, self.ln, self.rn = LA.eig(self.ham.toarray(), left=left)
                ind = np.argsort(self.en.real)
                self.en = self.en[ind]
                self.rn = self.rn[:, ind]
                if self.ln.size:
                    self.ln = self.ln[:, ind]
            else:
                self.en, self.rn = LA.eigh(self.ham.toarray())
            self._set_states()
        else:
            if (self.ham.conj().T != self.ham).nnz:
                self.en = LA.eigvals(self.ham.toarray())
                ind = np.argsort(self.en.real)
                self.en = self.en[ind]
            else:
                bands = _banded_eigvals(sparse.csr_matrix(self.ham))
                if bands is not None:
                    self.en = bands
                    return
                ham = self.ham.toarray()
                # A real symmetric matrix (no fluxes, no spin-orbit) has the same
                # eigenvalues from the real solver, about twice as fast.
                if not ham.imag.any():
                    ham = ham.real
                self.en = LA.eigvalsh(ham)

    def _set_states(self) -> None:
        '''
        Private method. Intensities and sublattice polarizations of the
        eigenvectors *rn*.
        '''
        self.intensity = np.abs(self.rn) ** 2
        self.pola = np.zeros((self.rn.shape[1], len(self.lat.tags)))
        for i, tag in enumerate(self.lat.tags):
            self.pola[:, i] = np.sum(self.intensity[self.lat.coor['tag'] == tag, :], axis=0)

    def get_eig_sparse(self, n_eig: int = 10, sigma: complex = 0., eigenvec: bool = False) -> None:
        r'''
        Get the *n_eig* eigenenergies closest to *sigma*, and optionally
        their eigenvectors, with the sparse shift-invert Lanczos (Hermitian)
        or Arnoldi (non-Hermitian) solver of ARPACK. Unlike *get_eig*, it
        never builds the dense matrix, so it reaches lattices of
        :math:`10^5` sites and more -- e.g. the states near a band centre, or
        the zero modes of a large flake. The results replace *en* (sorted by
        real part) and, with *eigenvec*, *rn*, *intensity* and *pola*, as for
        *get_eig*.

        Parameters
        ----------
        n_eig : Positive integer, default 10
            Number of eigenpairs
            (at most sites - 2).
        sigma : Real or complex number, default 0
            Target energy.
            The factorization uses *sigma* shifted by about 1e-9 (relative to
            the largest matrix element), so that it may be exactly an
            eigenvalue, e.g. zero modes at the default *sigma* = 0; the
            eigenvalues themselves are not shifted.
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        '''
        error_handling.empty_ham(self.ham)
        error_handling.n_eig(n_eig, self.lat.sites)
        error_handling.number(sigma, 'sigma')
        error_handling.boolean(eigenvec, 'eigenvec')
        self.ln = np.array([], 'c16')
        ham = self.ham.tocsc()
        hermitian = not (self.ham.conj().T != self.ham).nnz
        # Never factorize H - sigma at sigma itself: when sigma is exactly an
        # eigenvalue, SuperLU usually raises, but with a two-fold one it
        # passes a negative size to BLAS, and Apple's Accelerate then aborts
        # the whole process (no exception to catch).
        target = sigma + 1e-9 * (1. + abs(sigma) + abs(ham).max())
        if hermitian:
            out = SLA.eigsh(ham, k=n_eig, sigma=float(np.real(target)), return_eigenvectors=eigenvec)
        else:
            out = SLA.eigs(ham, k=n_eig, sigma=target, return_eigenvectors=eigenvec)
        en, vec = out if eigenvec else (out, None)
        ind = np.argsort(en.real, kind='stable')
        self.en = en[ind]
        if vec is not None:
            self.rn = vec[:, ind]
            self._set_states()

    def get_eig_window(
        self, e_min: float, e_max: float, eigenvec: bool = False, n_slice: int = 50,
    ) -> None:
        r'''
        Get all the eigenenergies in the window :math:`[E_\mathrm{min},
        E_\mathrm{max}]` of a Hermitian Hamiltonian, and optionally their
        eigenvectors, by spectrum slicing: the window is cut into slices of
        at most *n_slice* eigenvalues, and each slice is solved by
        shift-invert Lanczos about its centre, as *get_eig_sparse* does.

        The number of eigenvalues below an energy :math:`\sigma` comes from
        Sylvester's law of inertia: the sparse factorization
        :math:`P(H - \sigma)P^T = LDL^\dagger` (SuperLU with a symmetric
        permutation and diagonal pivots) has as many negative pivots
        :math:`D_{ii}` as :math:`H` has eigenvalues below :math:`\sigma`.
        This count is exact, so it says how many eigenvalues each slice must
        give, and the slices are bisected until each holds at most
        *n_slice* of them. Nothing is dense: the cost is one factorization
        per count and per slice, so all the states of a band, or of an
        energy window around a gap, of a flake of :math:`10^5` sites are
        within reach. The results replace *en* (sorted) and, with
        *eigenvec*, *rn*, *intensity* and *pola*, as for *get_eig*.

        Parameters
        ----------
        e_min, e_max : Real numbers
            The window. Eigenvalues within about 1e-9 (relative to the
            largest matrix element) of its ends count as inside.
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        n_slice : Positive integer, default 50
            Largest number of eigenvalues solved together (a degenerate
            level that holds more is solved in one slice).
        '''
        error_handling.empty_ham(self.ham)
        error_handling.energy_window((e_min, e_max), '(e_min, e_max)')
        error_handling.boolean(eigenvec, 'eigenvec')
        error_handling.positive_int(n_slice, 'n_slice')
        error_handling.hermitian(self.ham)
        self._window(e_min, e_max, eigenvec, n_slice)

    def _window(
        self, e_min: float, e_max: float, eigenvec: bool, n_slice: int, overlap: sparse.csc_matrix | None = None,
    ) -> None:
        '''
        Private method. The spectrum slicing of *get_eig_window*, for
        H v = E S v with an *overlap* S.
        '''
        self.ln = np.array([], 'c16')
        self.en, vec = _window_pairs(self.ham, e_min, e_max, eigenvec, n_slice, overlap)
        if vec is not None:
            self.rn = vec
            self._set_states()

    def get_eig_region(
        self, re_window: tuple[float, float], im_window: tuple[float, float], eigenvec: bool = False,
        n_slice: int = 50,
    ) -> None:
        r'''
        Get all the eigenvalues in a rectangle of the complex plane, and
        optionally their right eigenvectors, without a dense matrix: the
        *get_eig_window* of non-Hermitian Hamiltonians.

        A non-Hermitian matrix has no inertia to count its eigenvalues with.
        Their number in the rectangle is the winding of the determinant
        along its edges (the argument principle),

        .. math::

            n = \frac{1}{2\pi i}\oint dz\,\frac{d}{dz}\ln\det(z - H)\, ,

        with the determinants from sparse factorizations. The rectangle is
        then cut until shift-invert Arnoldi about the centre of each piece
        finds *n_slice* eigenvalues or fewer in it, and the total is compared
        with *n*. Copies that Arnoldi missed (degenerate or defective levels)
        are searched for with the subspace already found projected out.

        The count takes the more factorizations the closer eigenvalues lie to
        the edges: put them in gaps where there are some, not along the real
        axis when the spectrum has real parts of it there.
        Eigenvalues of strongly non-normal matrices (the skin effect of
        long open chains) are sensitive to rounding, for this method as for
        *get_eig*.

        The results replace *en* (sorted by real part) and, with
        *eigenvec*, *rn*, *intensity* and *pola*, as for *get_eig*.

        Parameters
        ----------
        re_window, im_window : Tuples of two real numbers
            The rectangle, (min, max) of the real and imaginary parts.
            Eigenvalues within about 1e-6 (relative to the largest matrix
            element) of its edges count as inside.
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        n_slice : Positive integer, default 50
            Number of eigenvalues solved together.
        '''
        error_handling.empty_ham(self.ham)
        error_handling.energy_window(re_window, 're_window')
        error_handling.energy_window(im_window, 'im_window')
        error_handling.boolean(eigenvec, 'eigenvec')
        error_handling.positive_int(n_slice, 'n_slice')
        self._region(re_window, im_window, eigenvec, n_slice)

    def _region(self, re_window, im_window, eigenvec: bool, n_slice: int,
                overlap: sparse.csc_matrix | None = None) -> None:
        '''
        Private method. *get_eig_region*, for H v = E S v with an *overlap* S.
        '''
        self.ln = np.array([], 'c16')
        ham = sparse.csc_matrix(self.ham, dtype='c16')
        n = ham.shape[0]
        metric = sparse.identity(n, dtype='c16', format='csc') if overlap is None else overlap
        scale = 1. + abs(ham).max() + max(np.abs(re_window + im_window))
        for margin in (1e-6, 1.7e-6, 3.1e-6):  # an eigenvalue on an edge: move it out
            box = (re_window[0] - margin * scale, re_window[1] + margin * scale,
                   im_window[0] - margin * scale, im_window[1] + margin * scale)
            total = _winding(ham, metric, box, 1e-8 * scale)
            if total is not None:
                break
        total = error_handling.region_edges(total)
        if total + 5 > n:  # (almost) the whole spectrum
            en, vec = LA.eig(ham.toarray(), None if overlap is None else overlap.toarray())
            keep = (en.real >= box[0]) & (en.real < box[1]) & (en.imag >= box[2]) & (en.imag < box[3])
            en, vec = en[keep], vec[:, keep]
        else:
            slices, todo = [], [(box, n_slice)] if total else []
            while todo:
                (x0, x1, y0, y1), k = todo.pop()
                piece = _RegionSlice(ham, metric, (x0, x1, y0, y1))
                if piece.search(k):
                    slices.append(piece)
                elif max(x1 - x0, y1 - y0) < 1e-5 * scale:
                    todo.append(((x0, x1, y0, y1), 2 * k))  # one level with more copies than a slice holds
                elif x1 - x0 > y1 - y0:
                    mid = x0 + 0.4871 * (x1 - x0)
                    todo += [((x0, mid, y0, y1), k), ((mid, x1, y0, y1), k)]
                else:
                    mid = y0 + 0.4871 * (y1 - y0)
                    todo += [((x0, x1, y0, mid), k), ((x0, x1, mid, y1), k)]
            pairs = [piece.pairs() for piece in slices]
            for i, piece in enumerate(slices):
                while sum(len(p[0]) for p in pairs) < total and piece.basis.shape[1] < n:
                    before = piece.basis.shape[1]
                    if not piece.search(total) or piece.basis.shape[1] == before:
                        break
                    pairs[i] = piece.pairs()
            en = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros(0, 'c16')
            vec = np.concatenate([p[1] for p in pairs], axis=1) if pairs else np.zeros((n, 0), 'c16')
        error_handling.region_count(len(en), total)
        ind = np.argsort(en.real, kind='stable')
        self.en = en[ind]
        if eigenvec:
            self.rn = vec[:, ind]
            self._set_states()

    def get_green(self, energy: complex, eta: float = 1e-6) -> NDArray[np.complex128]:
        r'''
        Get the retarded Green's function (resolvent)

        .. math::

            G(E) = \left[(E + i\eta) - H\right]^{-1}\, .

        Parameters
        ----------
        energy : Real (or complex) number
            Energy :math:`E`.
        eta : Positive real or zero, default 1e-6
            Broadening :math:`\eta`.

        Returns
        -------
        G : Complex ndarray, shape (sites, sites)
        '''
        error_handling.empty_ham(self.ham)
        error_handling.number(energy, 'energy')
        error_handling.positive_real_zero(eta, 'eta')
        z = (energy + 1j * eta) * np.eye(self.ham.shape[0])
        return LA.inv(z - self.ham.toarray())

    def get_ldos(self, energies: ArrayLike, eta: float = 0.05) -> NDArray[np.float64]:
        r'''
        Get the local density of states

        .. math::

            \rho_i(E) = -\frac{1}{\pi}\,\mathrm{Im}\,G_{ii}(E)
                      = \sum_n |\psi_n(i)|^2\,\frac{\eta/\pi}{(E - E_n)^2 + \eta^2}

        (the second form, from the eigenvectors, for a Hermitian
        Hamiltonian). Summed over sites it is the Lorentzian-broadened
        density of states.

        Parameters
        ----------
        energies : Real array
            Energies.
        eta : Positive real, default 0.05
            Broadening.

        Returns
        -------
        ldos : Real ndarray, shape (len(energies), sites)
        '''
        error_handling.empty_ham(self.ham)
        error_handling.positive_real(eta, 'eta')
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        error_handling.ndarray_empty(energies, 'energies')
        ham = self.ham.toarray()
        if np.allclose(ham, ham.conj().T, atol=1e-14):
            en, vec = LA.eigh(ham)
            lor = (eta / PI) / ((energies[:, None] - en[None, :]) ** 2 + eta ** 2)
            return lor @ (np.abs(vec) ** 2).T
        eye = np.eye(len(ham))
        return np.array([-np.diag(LA.inv((e + 1j * eta) * eye - ham)).imag / PI
                                 for e in energies])

    def get_fermi_level(self, n_electrons: float, temperature: float = 0.) -> float:
        '''
        Get the Fermi level holding *n_electrons* electrons in the spectrum
        *en* (one electron per state; see *tbkit.occupation.fermi_level*).

        Parameters
        ----------
        n_electrons : Positive real or zero
            Number of electrons.
        temperature : Positive real or zero, default 0

        Returns
        -------
        e_fermi : Real number
        '''
        error_handling.empty_ndarray(self.en, 'sys.get_eig')
        return occupation.fermi_level(self.en, n_electrons, temperature)

    def get_occupations(self, e_fermi: float, temperature: float = 0.) -> NDArray[np.float64]:
        '''
        Get the Fermi-Dirac occupation of every eigenstate of *en*.

        Parameters
        ----------
        e_fermi : Real number
            Fermi level (see *get_fermi_level*).
        temperature : Positive real or zero, default 0

        Returns
        -------
        f : Real ndarray, same length as *en*
        '''
        error_handling.empty_ndarray(self.en, 'sys.get_eig')
        return occupation.fermi_dirac(self.en, e_fermi, temperature)

    def get_charge_density(self, e_fermi: float, temperature: float = 0.) -> NDArray[np.float64]:
        r'''
        Get the electron density on every site,
        :math:`n_i = \sum_n f(E_n)\,|\psi_n(i)|^2`.

        Parameters
        ----------
        e_fermi : Real number
            Fermi level.
        temperature : Positive real or zero, default 0

        Returns
        -------
        density : Real ndarray, shape (sites,)
        '''
        error_handling.empty_ndarray(self.rn, 'sys.get_eig(eigenvec=True)')
        return self.intensity @ self.get_occupations(e_fermi, temperature)

    def get_total_energy(self, e_fermi: float, temperature: float = 0.) -> float:
        r'''
        Get the band energy :math:`E = \sum_n f(E_n)\,E_n`.

        Parameters
        ----------
        e_fermi : Real number
            Fermi level.
        temperature : Positive real or zero, default 0

        Returns
        -------
        energy : Real number
        '''
        return float(np.sum(self.get_occupations(e_fermi, temperature) * self.en.real))

    def get_ipr(self) -> None:
        r'''
        Get the inverse participation ratio of every eigenstate, stored in *ipr*:

        .. math::

            IPR_n = \sum_i|\psi_i^{n}|^4\, .

        It is 1 for a state on a single site and :math:`1/N` for a state spread
        evenly over the :math:`N` sites. Call *get_eig* with ``eigenvec=True``
        first.
        '''
        error_handling.empty_ndarray(self.rn, 'sys.get_eig(eigenvec=True)')
        self.ipr = np.sum(self.intensity ** 2, axis=0)

    def get_petermann(self) -> None:
        r'''
        Get the Petermann factor: 
        
        .. math::

            K_n = \frac{\langle\psi_L^{n}|\psi_L^{n}\rangle\langle\psi_R^{n}|\psi_R^{n}\rangle}{|\langle\psi_L^{n}|\psi_R^{n}\rangle|^2}\, .

        .. note::

            LA.eig fixes the norm such that :math:`\langle\psi_L^{n}|\psi_L^{n}\rangle = 1` and :math:`\langle\psi_R^{n}|\psi_R^{n}\rangle = 1`.
        '''
        if not (self.ham.conj().T != self.ham).nnz:
            self.petermann = np.ones(self.lat.sites)
            return
        error_handling.empty_ndarray(self.ln, 'sys.get_eig(eigenvec=True, left=True)')
        # LA.eig fixes each eigenvector's norm but not the relative phase
        # between the left and right ones, so the overlap carries an
        # arbitrary phase: take its modulus, not its real part.
        left_right = np.abs(np.sum(self.ln * np.conjugate(self.rn), axis=0))
        self.petermann = 1. / left_right ** 2

    def get_intensity_pola_max(self, tag_pola: str) -> NDArray[np.float64]:
        '''
        Get the state with largest polarization on one sublattice.

        Parameters
        ----------
        tag_pola : String
            Sublattice tag.

        Returns
        -------
        intensity
            Intensity of max polarized state on *tag*.
        '''
        error_handling.empty_ndarray(self.rn, 'sys.get_eig(eigenvec=True)')
        error_handling.tag(tag_pola, self.lat.tags)
        i_tag = self.lat.tags == tag_pola
        ind = np.argmax(self.pola[:, i_tag])
        print('State with polarization: {:.5f}'.format(self.pola[ind, i_tag].item()))
        return self.intensity[:, ind]

    def get_intensity_pola_min(self, tag_pola: str) -> NDArray[np.float64]:
        '''
        Get the state with smallest polarization on one sublattice.

        Parameters
        ----------
        tag_pola : String
            Sublattice tag.

        Returns
        -------
        intensity
            Intensity of min polarized state on *tag*.
        '''
        error_handling.empty_ndarray(self.rn, 'sys.get_eig(eigenvec=True)')
        error_handling.tag(tag_pola, self.lat.tags)
        i_tag = self.lat.tags == tag_pola
        ind = np.argmin(self.pola[:, i_tag])
        print('State with polarization: {:.5f}'.format(self.pola[ind, i_tag].item()))
        return self.intensity[:, ind]

    def get_intensity_en(self, lims: tuple[float, float]) -> NDArray[np.float64]:
        '''
        Get, if any, the intensity of the sum of the states whose
        energies (real part) lie between *lims[0]* and *lims[1]*.

        Parameters
        ----------
        lims : List
            lims[0] energy min, lims[1] energy max.

        Returns
        -------
        intensity
            Sum of the intensities between (lims[0], lims[1]).
        '''
        error_handling.empty_ndarray(self.rn, 'sys.get_eig(eigenvec=True)')
        error_handling.lims(lims)
        ind = np.ravel(np.where((self.en.real > lims[0]) & (self.en.real < lims[1])))
        print('{} states between {} and {}'.format(len(ind), lims[0], lims[1]))
        return np.sum(self.intensity[:, ind], axis=1)


    def get_local_chern_marker(self, e_fermi: float = 0., area: float | None = None) -> NDArray[np.float64]:
        r'''
        Get the local Chern marker of the states below *e_fermi* (Bianco and
        Resta, Phys. Rev. B 84, 241106 (2011)),

        .. math::

            C(\mathbf{r}_i) = -\frac{4\pi}{a}\,\mathrm{Im}\,
            \langle i|\,P\,x\,Q\,y\,P\,|i\rangle\, ,

        with :math:`P` the projector on the occupied states, :math:`Q = 1-P`,
        and :math:`a` the area per site. Averaged over the bulk of a finite
        flake -- even a disordered or amorphous one, where no Brillouin zone
        exists -- it gives the Chern number, in the sign convention of
        *KSpace.chern_number*; it sums to zero over the whole flake, the
        edges carrying the opposite value.

        Parameters
        ----------
        e_fermi : Real number, default 0
            Fermi energy: the states
            with energies below it are occupied.
        area : Positive real number
            Default value None: the area of
            the unit cell of *lat* divided by its number of sites. Required
            for a flake of *Lattice.from_points*, which has no unit cell.

        Returns
        -------
        marker : Real ndarray, shape (sites,)
        '''
        error_handling.not_periodic(self.periodic, 'get_local_chern_marker')
        error_handling.empty_ham(self.ham)
        error_handling.real_number(e_fermi, 'e_fermi')
        error_handling.hermitian(self.ham)
        if area is None:
            error_handling.has_periods(self.lat.prim_vec)
            error_handling.planar_cell(self.lat.prim_vec)
            (a1x, a1y), (a2x, a2y) = self.lat.prim_vec
            area = abs(a1x * a2y - a1y * a2x) / len(self.lat.unit_cell)
        error_handling.positive_real(area, 'area')
        en, vec = LA.eigh(self.ham.toarray())
        occ = vec[:, en < e_fermi]
        proj = occ @ occ.conj().T
        rows = self._row_sites()
        x = self.lat.coor['x'][rows]
        y = self.lat.coor['y'][rows]
        # P x Q y P = P x y P - P x P y P, diagonal only
        pxq = proj * x[None, :] - (proj * x[None, :]) @ proj
        qyp = y[:, None] * proj - proj @ (y[:, None] * proj)
        per_row = -4 * PI / area * np.imag(np.sum(proj * (pxq @ qyp).T, axis=1))
        marker = np.zeros(self.lat.sites)
        np.add.at(marker, rows, per_row)
        return marker

    def get_bott_index(self, e_fermi: float = 0.) -> float:
        r'''
        Get the Bott index of the states below *e_fermi* of a 2D lattice
        with periodic boundaries along both primitive vectors (Loring and
        Hastings, EPL 92, 67004 (2010); see *tbkit.topology.bott_index*):
        the Chern number of a torus, in the sign convention of
        *KSpace.chern_number*, and an integer for any disordered sample
        whose occupied states are gapped or localized.

        Parameters
        ----------
        e_fermi : Real number, default 0
            Fermi energy.

        Returns
        -------
        bott : Real number, close to an integer

        Examples
        --------
        Example usage::

            lat = lattices.honeycomb()
            lat.get_lattice(12, 12)
            sys = System(lat, periodic=True)
            sys.set_hopping([{'n': 1, 't': 1.}])
            ...
            sys.get_ham()
            sys.get_bott_index()
        '''
        from tbkit.topology import bott_index
        error_handling.empty_ham(self.ham)
        error_handling.torus_2d(self.periodic)
        return bott_index(self.ham, self._coords()[self._row_sites()], self._box(), e_fermi)

    def _row_sites(self) -> NDArray:
        '''
        Private method. Site of every row of the Hamiltonian (one row per site here).
        '''
        return np.arange(self.lat.sites)


# Backward-compatible lowercase alias (pre-0.2 API).
system = System
