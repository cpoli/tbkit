r'''
Neighbour shells of a periodic lattice, and the neighbour-order hoppings of
*KSpace.set_hopping*.

*System.set_hopping* addresses the bonds of a finite lattice by neighbour
order ``'n'`` (1st, 2nd, ... shortest distance), optionally narrowed by
bond angle ``'ang'`` and sublattice-pair tag ``'tag'``. This module finds
the same bonds in a *periodic* lattice, from *unit_cell* and *prim_vec*
only: each bond is an intra-cell orbital pair :math:`(i, j)` plus a lattice
vector :math:`\mathbf{R} = n_1\mathbf{a}_1+\dots`, with bond vector
:math:`\mathbf{d} = \mathbf{R} + \boldsymbol\tau_j - \boldsymbol\tau_i`,
and turns a neighbour-order hopping list into the explicit
``{'i', 'j', 'R', 't'}`` list of *KSpace.set_hopping*.

The conventions are those of *System*: distances are grouped after rounding
to 4 decimals and matched within ``ATOL = 1e-3``; every bond is kept once,
oriented from *i* to *j* so that its angle (that of the projection of
:math:`\mathbf{d}` on the :math:`(x, y)` plane, in degrees; a vertical bond
has angle 0 pointing up, -180 pointing down) lies in :math:`[0, 180)`; its
tag is ``tag_i + tag_j``.
'''
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import tbkit.error_handling as error_handling
import tbkit.values as values
from tbkit.lattice import Lattice, TAG_LEN, _tag_pair
from tbkit.system import ATOL, _upper


PI = np.pi


def _geometry(lat: Lattice) -> tuple[NDArray, NDArray, NDArray]:
    '''
    Private function. Primitive vectors (dim, space_dim), orbital positions
    (n_sites, space_dim) and tags of *lat*.
    '''
    error_handling.has_periods(lat.prim_vec)
    a = np.array(lat.prim_vec, dtype='f8')
    tau = np.array([dic['r0'] for dic in lat.unit_cell], dtype='f8')
    tags = np.array([dic['tag'] for dic in lat.unit_cell])
    return a, tau, tags


def _bond_angles(d: NDArray[np.float64]) -> NDArray[np.float64]:
    '''
    Private function. Angles (degrees) of the bond vectors *d* (shape
    (nb, space_dim)), with the vertical-bond rule of *System.get_distances*.
    '''
    ang = 180. / PI * np.arctan2(d[:, 1], d[:, 0])
    if d.shape[1] == 3:
        vertical = np.hypot(d[:, 0], d[:, 1]) < 1e-6 * np.maximum(np.linalg.norm(d, axis=1), 1.)
        ang[vertical & (d[:, 2] > 0)] = 0.
        ang[vertical & (d[:, 2] <= 0)] = -180.
    return ang


def _candidates(a: NDArray, tau: NDArray, p: NDArray, r: float) -> tuple[NDArray, ...]:
    r'''
    Private function. Every bond (i, j, R) of length at most *r* of the
    lattice of primitive vectors *a* (pseudo-inverse *p*) and orbital
    positions *tau*: orbitals
    i, j (nb,), cells R (nb, dim), bonds d (nb, space_dim) and lengths (nb,),
    in no particular order.

    Each orbital pair gets its own box of cells: since
    :math:`n_k = (\mathbf{d} - \boldsymbol\tau_j + \boldsymbol\tau_i)\cdot\tilde{\mathbf{b}}_k`
    (:math:`\tilde{\mathbf{b}}_k = \mathbf{b}_k/2\pi`, the columns of the
    pseudo-inverse of *prim_vec*), a bond of length at most *r* has
    :math:`n_k` within :math:`r|\tilde{\mathbf{b}}_k|` of
    :math:`(\boldsymbol\tau_i - \boldsymbol\tau_j)\cdot\tilde{\mathbf{b}}_k`.
    '''
    dim, ns = len(a), len(tau)
    w = r * np.linalg.norm(p, axis=0) + 1e-6
    i, j = np.repeat(np.arange(ns), ns), np.tile(np.arange(ns), ns)
    lo = np.floor((tau[i] - tau[j]) @ p - w).astype(int)
    offsets = np.indices([int(np.floor(2 * wk)) + 2 for wk in w]).reshape(dim, -1).T
    # |d|^2 = |c|^2 + 2 c.o + |o|^2 for d = c + o (pair corner c, cell offset o): a
    # matrix product picks the candidates; their bonds are then computed exactly.
    corner = lo @ a + tau[j] - tau[i]
    off = offsets @ a
    d2 = (corner ** 2).sum(1)[:, None] + 2 * corner @ off.T + (off ** 2).sum(1)[None, :]
    pair, cell = np.nonzero(d2 <= r * r + 1e-6 * (1 + r * r))
    i, j, R = i[pair], j[pair], lo[pair] + offsets[cell]
    d = R @ a + tau[j] - tau[i]
    dist = np.linalg.norm(d, axis=1)
    keep = dist <= r
    return i[keep], j[keep], R[keep], d[keep], dist[keep]


def neighbour_shells(lat: Lattice, n_max: int) -> NDArray[np.float64]:
    r'''
    Get the distances of the first *n_max* neighbour shells of the infinite
    periodic lattice (the ``dist_uni[1:]`` of *System*, without its edges).

    Parameters
    ----------
    lat : **Lattice** instance
        Only *unit_cell* and *prim_vec* are used.
    n_max : Positive integer
        Number of shells.

    Returns
    -------
    shells : Real ndarray, shape (n_max,)
        Distances, ascending
        (rounded to 4 decimals, as in *System*).
    '''
    error_handling.lat(lat)
    error_handling.positive_int(n_max, 'n_max')
    return _shells(lat, n_max)[0]


def _shells(lat: Lattice, n_max: int, r_max: float | None = None) -> tuple[NDArray, tuple]:
    r'''
    Private function. The first *n_max* shell distances, and the candidate
    bonds (see *_candidates*) up to at least the last of them plus 2 ATOL.
    The candidates are searched up to a radius doubled until it holds
    *n_max* shells, starting from the radius that holds about
    :math:`(2, 8, 24)\,n_\mathrm{max}` bonds per orbital in 1D, 2D, 3D.

    With *r_max*, the shells that *shell_index* needs to place every length
    up to *r_max* instead: those up to the first shell beyond *r_max*, but
    not beyond the radius
    :math:`2\pi m/\max_k|\mathbf{b}_k| - \max|\boldsymbol\tau_j-\boldsymbol\tau_i| - 2\,\mathrm{ATOL}`
    of the smallest *m* for which it exceeds *r_max* (the shells that a box
    of cells :math:`|n_k|\le m` is complete for).
    '''
    a, tau, _ = _geometry(lat)
    p = np.linalg.pinv(a)
    b_norm = np.linalg.norm(p, axis=0).max()  # max |b_k| / 2 pi
    if r_max is None:
        dim = len(a)
        volume = np.sqrt(abs(np.linalg.det(a @ a.T)))  # of the unit cell
        ball = (2., PI, 4 * PI / 3)[dim - 1]  # volume of the unit ball
        r = (n_max * (2, 8, 24)[dim - 1] * volume / (len(tau) * ball)) ** (1 / dim)
        while True:
            cand = _candidates(a, tau, p, r + 2 * ATOL)
            uni = _rounded(cand[4], r)
            if len(uni) >= n_max:
                return uni[:n_max], cand
            r *= 2
    dtau = np.linalg.norm(tau[:, None, :] - tau[None, :, :], axis=2).max()
    m = 1
    while m / b_norm - dtau - 2 * ATOL <= r_max:
        m += 1
    r_box = m / b_norm - dtau - 2 * ATOL
    step = 0.5 / b_norm
    while True:
        r = min(r_max + step, r_box)
        cand = _candidates(a, tau, p, r + 2 * ATOL)
        uni = _rounded(cand[4], r)
        if r == r_box or np.any(uni > r_max):
            return uni, cand
        step *= 2


def _rounded(dist: NDArray[np.float64], r: float) -> NDArray[np.float64]:
    '''
    Private function. Distinct bond lengths of *dist* above ATOL, rounded to
    4 decimals, up to *r*.
    '''
    uni = np.unique(dist[dist > ATOL].round(4))
    return uni[uni <= r]


def shell_index(lat: Lattice, dist: NDArray[np.float64]) -> NDArray[np.int64]:
    '''
    Private function. Neighbour order of bond lengths *dist* (0 for a
    length below ATOL, as *System*'s ``dist_uni[0]``).
    '''
    dist = np.asarray(dist, dtype='f8')
    if not np.any(dist > ATOL):
        return np.zeros(len(dist), dtype=int)
    shells = _shells(lat, 0, r_max=float(dist.max()) + ATOL)[0]
    n = np.argmin(np.abs(dist[:, None] - shells[None, :]), axis=1) + 1
    return np.where(dist > ATOL, n, 0)


def neighbour_bonds(lat: Lattice, n_max: int) -> NDArray:
    r'''
    Get every bond of the first *n_max* neighbour shells of the infinite
    periodic lattice, once each, oriented so that its angle lies in
    :math:`[0, 180)` (see the module docstring).

    Parameters
    ----------
    lat : **Lattice** instance
        Only *unit_cell* and *prim_vec* are used.
    n_max : Positive integer
        Number of shells.

    Returns
    -------
    bonds
        Structured ndarray with fields 'n' (shell), 'i', 'j'
        (orbitals), 'R' (lattice vector, *dim* integers), 'ang' (degrees,
        in [0, 180)), 'tag' (``tag_i + tag_j``) and 'dis' (length),
        sorted by (n, i, j, R).

    Examples
    --------
    Example usage::

        bonds = neighbour_bonds(lattices.honeycomb(), 1)
        # three 'ab'/'ba' bonds of length 1, at angles 30, 90 and 150
    '''
    error_handling.lat(lat)
    error_handling.positive_int(n_max, 'n_max')
    return _bonds(lat, n_max)


def _bonds(lat: Lattice, n_max: int) -> NDArray:
    '''
    Private function. *neighbour_bonds* without the argument checks.
    '''
    shells, (i, j, R, d, dist) = _shells(lat, n_max)
    near = (dist > ATOL) & (dist <= shells[-1] + ATOL)
    i, j, R, d, dist = i[near], j[near], R[near], d[near], dist[near]
    n = np.searchsorted(shells, dist)
    n = np.where((n == len(shells)) | ((n > 0) & (dist - shells[n - 1] <= shells[np.minimum(n, len(shells) - 1)] - dist)),
                 n - 1, n)
    ang = _bond_angles(d)
    keep = (np.abs(dist - shells[n]) <= ATOL) & _upper(ang)
    _, _, tags = _geometry(lat)
    dim = len(lat.prim_vec)
    bonds = np.zeros(int(keep.sum()), dtype=[('n', 'u2'), ('i', 'u4'), ('j', 'u4'), ('R', 'i8', (dim,)),
                                                          ('ang', 'f8'), ('tag', 'U{}'.format(2 * TAG_LEN)), ('dis', 'f8')])
    bonds['n'] = n[keep] + 1
    bonds['i'], bonds['j'], bonds['R'] = i[keep], j[keep], R[keep]
    bonds['ang'] = np.maximum(ang[keep], 0.)
    bonds['tag'] = np.char.add(tags[i[keep]], tags[j[keep]])
    bonds['dis'] = dist[keep]
    order = np.lexsort(tuple(bonds['R'][:, k] for k in range(dim)[::-1]) + (bonds['j'], bonds['i'], bonds['n']))
    return bonds[order]


def neighbour_hoppings(
    lat: Lattice, list_hop: list[dict], spin: bool = False, hermitian: bool = True,
) -> list[dict]:
    r'''
    Turn hoppings given by neighbour order, as in *System.set_hopping*,
    into the explicit ``{'i', 'j', 'R', 't'}`` list of *KSpace.set_hopping*.

    Parameters
    ----------
    lat : **Lattice** instance
        Only *unit_cell* and *prim_vec* are used.
    list_hop : List of dictionaries
        Keys ('n', 't') and
        optionally 'ang' and/or 'tag' (see *System.set_hopping*):

        * 'n': Positive integer. Neighbour order (1 for nearest neighbours).
        * 'ang': Real number, in degrees. Only the bonds along this angle.
          An angle in :math:`[0, 180)` selects the bonds oriented as they
          are stored (see *neighbour_bonds*), an angle in :math:`[-180, 0)`
          the same bonds oriented the other way (from *j* to *i*).
        * 'tag': String of two one-character tags (``'ab'``), or a pair of
          tags (``('Mo', 'S')``). Only the bonds from a site of the first
          sublattice to one of the second, in the orientation above.
        * 't': Complex number (or, if *spin*, a 2x2 matrix): the matrix
          element :math:`\langle i|H|j\rangle` along the oriented bond. Or a
          value function (see *KSpace.set_hopping*), passed on as it is (as
          ``t(j, i)^\dagger`` for a reversed bond of a Hermitian model).

        When several dictionaries select the same bond, the last one wins,
        as in *System.set_hopping*.
    spin : Boolean, default False
        Two spin components per site: the hoppings may be 2x2 matrices. See
        *KSpace*.
    hermitian : Boolean, default True
        If True, each bond is
        returned once, in its stored orientation (a hopping given along a
        negative angle becomes its conjugate transpose); if False, the two
        orientations are independent hoppings (non-reciprocal models).

    Returns
    -------
    list_hop : List of dictionaries ('i', 'j', 'R', 't')

    Examples
    --------
    Example usage::

        # graphene: nearest (t) and next-nearest (t2) neighbours
        explicit = neighbour_hoppings(lattices.honeycomb(),
                                                [{'n': 1, 't': -1.}, {'n': 2, 't': 0.1}])
    '''
    error_handling.lat(lat)
    error_handling.set_hopping_neighbours(list_hop, spin)
    error_handling.boolean(spin, 'spin')
    error_handling.boolean(hermitian, 'hermitian')
    bonds = _bonds(lat, max(dic['n'] for dic in list_hop))
    _, _, tags = _geometry(lat)
    chosen = {}
    for dic in list_hop:
        shell = bonds[bonds['n'] == dic['n']]
        reverse = 'ang' in dic and dic['ang'] < 0
        ind = np.ones(len(shell), bool)
        if 'ang' in dic:
            error_handling.shell_angle(dic['ang'], shell['ang'])
            ind &= np.isclose(dic['ang'] + 180. * reverse, shell['ang'], atol=ATOL)
        if 'tag' in dic:
            a, b = _tag_pair(dic['tag'])[::-1] if reverse else _tag_pair(dic['tag'])
            ind &= (tags[shell['i']] == a) & (tags[shell['j']] == b)
        error_handling.index(ind, dic)
        t = dic['t']
        if reverse and hermitian:
            t_rev = values.reversed_conj(t) if callable(t) else                 np.conj(t) if np.ndim(t) == 0 else np.asarray(t).conj().T
        sel = shell[ind]
        for i, j, R in zip(sel['i'].tolist(), sel['j'].tolist(), map(tuple, sel['R'].tolist())):
            if not reverse:
                chosen[(i, j, R)] = t
            elif hermitian:
                chosen[(i, j, R)] = t_rev
            else:
                chosen[(j, i, tuple(-c for c in R))] = t
    return [{'i': i, 'j': j, 'R': R, 't': t} for (i, j, R), t in chosen.items()]
