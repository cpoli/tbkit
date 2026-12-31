"""
A small library of common 2D Bravais lattices, and of lattices without a
unit cell (Fibonacci chain, Penrose and Ammann-Beenker tilings and their
periodic approximants, Sierpinski fractals, random point sets), ready to feed
into
:class:`tbkit.lattice.Lattice`, :class:`tbkit.system.System`, or
:class:`tbkit.kspace.KSpace`.

Each function returns a fresh ``Lattice`` instance with *unit_cell* and
*prim_vec* already set (call ``get_lattice`` yourself to build a finite
flake, or hand it straight to ``KSpace`` for a periodic/band-structure
calculation). Nearest-neighbor sites are a distance *a* apart. The tilings
and the random point sets come from :meth:`tbkit.lattice.Lattice.from_points`,
with their sites already built.

Examples
--------
Example usage::

    import tbkit.lattices as lattices
    lat = lattices.kagome()
    lat.get_lattice(n1=6, n2=6)
"""
from __future__ import annotations

from itertools import combinations
from math import sqrt
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from tbkit.lattice import Lattice
import tbkit.error_handling as error_handling


def _lat(unit_cell: list[dict], prim_vec: Sequence[tuple[float, ...]]) -> Lattice:
    return Lattice(unit_cell=unit_cell, prim_vec=prim_vec)


def chain(a: float = 1.) -> Lattice:
    '''
    1D chain: one site per unit cell.

    Parameters
    ----------
    a : Positive real number, default 1
        Lattice constant.

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    return _lat([{'tag': 'a', 'r0': (0., 0.)}], [(a, 0.)])


def square(a: float = 1.) -> Lattice:
    '''
    Square lattice: one site per unit cell.

    Parameters
    ----------
    a : Positive real number, default 1
        Lattice constant.

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    return _lat([{'tag': 'a', 'r0': (0., 0.)}], [(a, 0.), (0., a)])


def triangular(a: float = 1.) -> Lattice:
    '''
    Triangular lattice: one site per unit cell.

    Parameters
    ----------
    a : Positive real number, default 1
        Lattice constant.

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    return _lat([{'tag': 'a', 'r0': (0., 0.)}],
                       [(a, 0.), (0.5*a, 0.5*sqrt(3)*a)])


def honeycomb(a: float = 1.) -> Lattice:
    '''
    Honeycomb lattice (e.g. graphene): two sites per unit cell, nearest
    neighbors a distance *a* apart. See also :class:`tbkit.graphene.GrapheneLattice`
    for ready-made finite flakes of various shapes.

    Parameters
    ----------
    a : Positive real number, default 1
        Nearest-neighbor distance.

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    dx, dy = 0.5*sqrt(3)*a, 0.5*a
    unit_cell = [{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (dx, dy)}]
    prim_vec = [(2*dx, 0.), (dx, 1.5*a)]
    return _lat(unit_cell, prim_vec)


def kagome(a: float = 1.) -> Lattice:
    '''
    Kagome lattice: three sites per unit cell (tags 'a', 'b', 'c'), arranged
    as corner-sharing triangles on a triangular Bravais lattice. With
    uniform nearest-neighbor hopping, this lattice famously has an exactly
    flat band (at E = -2t for hopping amplitude t).

    Parameters
    ----------
    a : Positive real number, default 1
        Nearest-neighbor distance.

    Examples
    --------
    Example usage (nearest-neighbor hopping, for :class:`tbkit.kspace.KSpace`)::

        lat = lattices.kagome()
        kag = KSpace(lat)
        kag.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': t},
                                {'i': 0, 'j': 1, 'R': (-1, 0), 't': t},
                                {'i': 0, 'j': 2, 'R': (0, 0), 't': t},
                                {'i': 0, 'j': 2, 'R': (0, -1), 't': t},
                                {'i': 1, 'j': 2, 'R': (0, 0), 't': t},
                                {'i': 1, 'j': 2, 'R': (1, -1), 't': t}])

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    a1 = (2*a, 0.)
    a2 = (a, sqrt(3)*a)
    unit_cell = [{'tag': 'a', 'r0': (0., 0.)},
                       {'tag': 'b', 'r0': (a, 0.)},
                       {'tag': 'c', 'r0': (0.5*a, 0.5*sqrt(3)*a)}]
    return _lat(unit_cell, [a1, a2])


def lieb(a: float = 1.) -> Lattice:
    '''
    Lieb lattice: three sites per unit cell (tag 'a': corner site; tags
    'b', 'c': edge-center sites) on a square Bravais lattice. With uniform
    nearest-neighbor hopping, this lattice famously has an exactly flat
    band (at E = 0), squeezed between two dispersive bands.

    Parameters
    ----------
    a : Positive real number, default 1
        Nearest-neighbor distance.

    Examples
    --------
    Example usage (nearest-neighbor hopping, for :class:`tbkit.kspace.KSpace`)::

        lat = lattices.lieb()
        lb = KSpace(lat)
        lb.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': t},
                               {'i': 0, 'j': 1, 'R': (-1, 0), 't': t},
                               {'i': 0, 'j': 2, 'R': (0, 0), 't': t},
                               {'i': 0, 'j': 2, 'R': (0, -1), 't': t}])

    Returns
    -------
    lat : **Lattice** instance
        The unit cell and primitive vectors: call *get_lattice* for a finite
        sample, or pass it to **KSpace**.
    '''
    error_handling.positive_real(a, 'a')
    unit_cell = [{'tag': 'a', 'r0': (0., 0.)},
                       {'tag': 'b', 'r0': (a, 0.)},
                       {'tag': 'c', 'r0': (0., a)}]
    return _lat(unit_cell, [(2*a, 0.), (0., 2*a)])


def fibonacci(generation: int, a: float = 1.) -> Lattice:
    r'''
    Periodic approximant of the Fibonacci chain: the word obtained from L by
    *generation* substitutions L -> LS, S -> L, one site at the start of each
    long (L) or short (S) interval, of lengths :math:`\tau a` and *a*, with
    :math:`\tau = (1+\sqrt 5)/2`. Its 2, 3, 5, 8, ... sites (generation
    1, 2, 3, 4, ...) are the unit cell of an ordinary 1D *Lattice*. In
    *System.set_hopping*, the short bonds are the neighbours ``'n': 1`` and
    the long ones ``'n': 2``.

    Parameters
    ----------
    generation : Positive integer
        Number of substitutions.
    a : Positive real number, default 1
        Length of the short interval.

    Returns
    -------
    lat : **Lattice**
        Tags: 'L' and 'S', the interval on the right of the site.
    '''
    error_handling.positive_int(generation, 'generation')
    error_handling.positive_real(a, 'a')
    word, last = 'LS', 'L'      # a generation is the previous one followed by the one before
    for _ in range(generation - 1):
        word, last = word + last, word
    tau = (1. + sqrt(5.)) / 2.
    x = np.concatenate([[0.], np.cumsum([tau * a if c == 'L' else a for c in word])]).tolist()
    return _lat([{'tag': c, 'r0': (x0, 0.)} for c, x0 in zip(word, x)], [(x[-1], 0.)])


def _multigrid(directions: np.ndarray, offset: float, radius: float, a: float) -> Lattice:
    '''
    Private function. Vertices, within *radius* of the origin, of the tiling
    dual to the grids of lines x.e_m + offset = integer (one grid per unit
    vector e_m; de Bruijn's method). Every crossing of two lines is a tile,
    whose four corners are integer combinations of the e_m.
    '''
    n = len(directions)
    # a crossing at x gives a tile within n of n x / 2: these cover the flake
    reach = 2. * (radius / a + n) / n + 1.
    lines = np.arange(-int(reach) - 2, int(reach) + 3)
    corners = []
    for r, s in combinations(range(n), 2):
        k = np.stack(np.meshgrid(lines, lines, indexing='ij'), axis=-1).reshape(-1, 2)
        x = np.linalg.solve(directions[[r, s]], (k - offset).T).T
        near = np.linalg.norm(x, axis=1) <= reach
        k, x = k[near], x[near]
        index = np.ceil(x @ directions.T + offset).astype(int)
        for shift in ((0, 0), (0, 1), (1, 0), (1, 1)):
            index[:, [r, s]] = k + shift
            corners.append(index.copy())
    # the vertex dual to the cell of the origin, of index (1, ..., 1), is the centre
    index = np.concatenate(corners) - 1
    # unique rows, in lexicographic order, from one integer per row
    low = index.min()
    base = int(index.max() - low + 1)
    _, first = np.unique((index - low) @ base ** np.arange(n)[::-1], return_index=True)
    index = index[first]
    points = a * index @ directions
    inside = np.linalg.norm(points, axis=1) <= radius
    tags = np.where(index[inside].sum(axis=1) % 2 == 0, 'a', 'b')
    return Lattice.from_points(points[inside], tags.tolist())


def penrose(radius: float, a: float = 1.) -> Lattice:
    r'''
    Vertices of the rhombic Penrose tiling within *radius* of its centre of
    five-fold symmetry, from N. G. de Bruijn's pentagrid. The edges of the
    tiles are the pairs of sites at the distance *a*
    (``sys.set_hopping_distance(a, t, r_min=a)``); the short diagonal
    :math:`a/\tau \approx 0.618a` of the thin rhombus is shorter.

    Parameters
    ----------
    radius : Positive real number
        Radius of the flake, about :math:`1.23\pi (radius/a)^2` sites.
    a : Positive real number, default 1
        Edge of the tiles.

    Returns
    -------
    lat : **Lattice**
        A flake (see *Lattice.from_points*). Tags: 'a' and 'b', the two
        sublattices of the edges, which only join sites of different tags.
    '''
    error_handling.positive_real(radius, 'radius')
    error_handling.positive_real(a, 'a')
    angle = 2. * np.pi * np.arange(5) / 5.
    return _multigrid(np.stack([np.cos(angle), np.sin(angle)], axis=1), 0.2, radius, a)


def ammann_beenker(radius: float, a: float = 1.) -> Lattice:
    r'''
    Vertices of the Ammann-Beenker tiling (squares and 45 degree rhombi)
    within *radius* of its centre of eight-fold symmetry. The edges of the
    tiles are the pairs of sites at the distance *a*
    (``sys.set_hopping_distance(a, t, r_min=a)``); the short diagonal of the
    rhombus, :math:`0.765a`, is shorter.

    Parameters
    ----------
    radius : Positive real number
        Radius of the flake, about :math:`1.21\pi (radius/a)^2` sites.
    a : Positive real number, default 1
        Edge of the tiles.

    Returns
    -------
    lat : **Lattice**
        A flake (see *Lattice.from_points*). Tags: 'a' and 'b', the two
        sublattices of the edges, which only join sites of different tags.
    '''
    error_handling.positive_real(radius, 'radius')
    error_handling.positive_real(a, 'a')
    angle = np.pi * np.arange(4) / 4.
    return _multigrid(np.stack([np.cos(angle), np.sin(angle)], axis=1), 0.5, radius, a)


def _approximant(directions: np.ndarray, shifts: np.ndarray, offsets: np.ndarray, a: float) -> tuple:
    '''
    Private function. One rectangular cell of the periodic tiling dual to the
    grids of lines G_m.u + offsets[m] = integer, where the integer rows G_m =
    shifts[:, m] make the grids periodic in both components of u. The tile
    edges keep their exact *directions*. Returns the points, their index sums
    and the two sides of the cell.
    '''
    n = len(directions)
    box = shifts @ directions
    grids = shifts.T.astype(float)
    corners = []
    for r, s in combinations(range(n), 2):
        det = grids[r, 0] * grids[s, 1] - grids[r, 1] * grids[s, 0]
        if det == 0.:
            continue
        # the lines that cross the cell 0 <= u < 1
        reach = np.abs(shifts[:, [r, s]]).sum(axis=0) + 1
        k = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing='ij'), axis=-1).reshape(-1, 2)
        u = np.linalg.solve(grids[[r, s]], (k - offsets[[r, s]]).T).T
        inside = np.all((u >= 0.) & (u < 1.), axis=1)
        k, u = k[inside], u[inside]
        index = np.ceil(u @ grids.T + offsets).astype(int)
        for shift in ((0, 0), (0, 1), (1, 0), (1, 1)):
            index[:, [r, s]] = k + shift
            corners.append(index.copy())
    index = np.concatenate(corners)
    index = index - np.floor(index @ directions / np.diag(box) + 1e-9).astype(int) @ shifts
    index = np.unique(index, axis=0)
    return a * index @ directions, index.sum(axis=1), a * np.diag(box)


def penrose_approximant(order: int, a: float = 1.) -> Lattice:
    r'''
    Periodic approximant of the rhombic Penrose tiling: the pentagrid with
    the golden ratio :math:`\tau` replaced by the ratio
    :math:`F_{n+1}/F_n` of Fibonacci numbers (1, 2, 3/2, 5/3, ... for *order*
    n = 1, 2, 3, 4, ...). The tiles are exact rhombi, and their arrangement
    departs from the Penrose tiling at a few places per cell. Its rectangular
    cell takes a periodic *System* and *KSpace*, without the edge states of a
    flake. The edges are the pairs of sites at the distance *a*
    (``sys.set_hopping_distance(a, t, r_min=a)``).

    Parameters
    ----------
    order : Positive integer
        Order n of the approximant. The cell grows by :math:`\tau^2` at each order.
    a : Positive real number, default 1
        Edge of the tiles.

    Returns
    -------
    lat : **Lattice**
        One cell (see *Lattice.from_points*). Tags: 'a' and 'b', the two
        sublattices of the edges.
    '''
    error_handling.positive_int(order, 'order')
    error_handling.positive_real(a, 'a')
    before, now = 0, 1              # F_{n-1}, F_n
    for _ in range(order - 1):
        before, now = now, before + now
    after = before + now
    angle = 2. * np.pi * np.arange(5) / 5.
    # generic offsets (no three lines cross), of integer sum as in the Penrose tiling
    offsets = np.array([0.1234, 0.3719, -0.2871, 0.4567, 0.3351])
    points, parity, sides = _approximant(
        np.stack([np.cos(angle), np.sin(angle)], axis=1),
        np.array([[2 * now, before, -after, -after, before], [0, after, now, -now, -after]]), offsets, a)
    return Lattice.from_points(points, np.where(parity % 2 == 0, 'a', 'b').tolist(),
                               box=[(float(sides[0]), 0.), (0., float(sides[1]))])


def ammann_beenker_approximant(order: int, a: float = 1.) -> Lattice:
    r'''
    Periodic approximant of the Ammann-Beenker tiling, with
    :math:`1/\sqrt 2` replaced by the ratios 1, 2/3, 5/7, 12/17, ... in the
    grids: square cells of 7, 41, 239, 1393, ... sites for *order* 1, 2, 3,
    4, ... The tiles are exact squares and rhombi. The edges are the pairs of
    sites at the distance *a* (``sys.set_hopping_distance(a, t, r_min=a)``).

    Parameters
    ----------
    order : Positive integer
        Order of the approximant.
    a : Positive real number, default 1
        Edge of the tiles.

    Returns
    -------
    lat : **Lattice**
        One cell (see *Lattice.from_points*). Tag: 'a' for every site, because
        a translation by one cell exchanges the two sublattices of the edges.
    '''
    error_handling.positive_int(order, 'order')
    error_handling.positive_real(a, 'a')
    p, q = 1, 1
    for _ in range(order - 1):
        p, q = p + q, 2 * p + q
    angle = np.pi * np.arange(4) / 4.
    points, _, sides = _approximant(
        np.stack([np.cos(angle), np.sin(angle)], axis=1),
        np.array([[q, p, 0, -p], [0, p, q, p]]), np.array([0.1234, 0.3719, -0.2871, 0.4567]), a)
    return Lattice.from_points(points, 'a', box=[(float(sides[0]), 0.), (0., float(sides[1]))])


def sierpinski_gasket(generation: int, a: float = 1.) -> Lattice:
    r'''
    Sierpinski gasket: the centres of the :math:`3^g` smallest triangles left
    after *generation* g removals of the middle triangle, a flake of Hausdorff
    dimension :math:`\ln 3/\ln 2`. Triangles that share a corner are the
    pairs of sites at the distance *a*
    (``sys.set_hopping_distance(a, t, r_min=a)``), three per site except at
    the three ends. Under those bonds the corners themselves, as sites, would
    also join across the holes.

    Parameters
    ----------
    generation : Positive integer
        Number of generations g. The sides span :math:`(2^g - 1)a`.
    a : Positive real number, default 1
        Nearest-neighbour distance.

    Returns
    -------
    lat : **Lattice**
        A flake (see *Lattice.from_points*). Tag: 'a'.
    '''
    error_handling.positive_int(generation, 'generation')
    error_handling.positive_real(a, 'a')
    # Pascal's triangle modulo 2, on the triangular lattice
    i, j = np.indices((2 ** generation, 2 ** generation))
    index = np.argwhere(i & j == 0)
    return Lattice.from_points(a * index @ np.array([[1., 0.], [0.5, sqrt(3.) / 2.]]), 'a')


def sierpinski_carpet(generation: int, a: float = 1.) -> Lattice:
    r'''
    Sierpinski carpet: the :math:`8^g` sites of a square lattice left after
    *generation* g removals of the middle ninth of every square, a flake of
    Hausdorff dimension :math:`\ln 8/\ln 3`. The nearest neighbours are the
    pairs of sites at the distance *a*
    (``sys.set_hopping_distance(a, t, r_min=a)``).

    Parameters
    ----------
    generation : Positive integer
        Number of generations g. The sites span :math:`(3^g - 1)a`.
    a : Positive real number, default 1
        Nearest-neighbour distance.

    Returns
    -------
    lat : **Lattice**
        A flake (see *Lattice.from_points*). Tag: 'a'.
    '''
    error_handling.positive_int(generation, 'generation')
    error_handling.positive_real(a, 'a')
    kept = np.ones((1, 1), dtype=bool)
    cell = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)
    for _ in range(generation):
        kept = np.kron(cell, kept)
    return Lattice.from_points(a * np.argwhere(kept), 'a')


def _box_tree(points: np.ndarray, box: np.ndarray) -> cKDTree:
    '''
    Private function. k-d tree of points in a periodic box.
    '''
    return cKDTree(points % box, boxsize=box)


def _too_close(d: np.ndarray, box: np.ndarray, d_min: float) -> np.ndarray:
    '''
    Private function. Which vectors *d* are shorter than *d_min* in a periodic box.
    '''
    d = d - box * np.rint(d / box)
    return np.einsum('ij,ij->i', d, d) < d_min ** 2


def random_points(size: tuple[float, ...], n: int, d_min: float = 0., seed: int | None = None) -> Lattice:
    '''
    Random point set of an amorphous solid: *n* sites uniform in a periodic
    box, none closer to another (images included) than *d_min*.

    Parameters
    ----------
    size : Tuple of 2 or 3 positive real numbers
        Sides of the box.
    n : Positive integer
        Number of sites.
    d_min : Real number, default 0
        Minimum distance. Points are drawn one after the other and dropped
        when too close, which fails near a covered fraction
        n pi (d_min/2)^2 / area of 0.5 in 2D.
    seed : Integer or None, default None
        Seed of the random numbers.

    Returns
    -------
    lat : **Lattice**
        The box as a unit cell (see *Lattice.from_points*), so that
        *System* takes ``periodic=True`` or open boundaries.
    '''
    error_handling.random_points(size, n, d_min)
    rng = np.random.default_rng(seed)
    box = np.array(size, dtype='f8')
    points = np.empty((0, len(box)))
    left = 1000 * n
    # points examined together: at most about 2^22 close pairs
    block = min(4 * n, int(sqrt(2 ** 23 / min(1., np.prod(2 * d_min / box) + 1e-12))))
    while len(points) < n and left:
        # the next points of the sequence: those too close to a placed one go,
        # then those too close to an earlier one that stays
        new = box * rng.random((min(left, block), len(box)))
        left -= len(new)
        if d_min > 0:
            if len(points):
                near = _box_tree(points, box).query(new % box, distance_upper_bound=d_min * (1 + 1e-9))[1]
                hit = np.flatnonzero(near < len(points))
                new = np.delete(new, hit[_too_close(points[near[hit]] - new[hit], box, d_min)], axis=0)
            i, j = _box_tree(new, box).query_pairs(d_min * (1 + 1e-9), output_type='ndarray').T
            close = _too_close(new[i] - new[j], box, d_min)
            i, j = i[close], j[close]
            keep = np.ones(len(new), dtype=bool)
            while len(i):
                first = np.ones(len(new), dtype=bool)
                first[j] = False
                keep[j[first[i]]] = False
                undecided = keep[i] & keep[j]
                i, j = i[undecided], j[undecided]
            new = new[keep]
        points = np.concatenate([points, new])[:n]
    placed = len(points)
    error_handling.points_placed(placed, n)
    return Lattice.from_points(points, box=[tuple(v) for v in np.diag(box).tolist()])
