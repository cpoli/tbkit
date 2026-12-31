r"""
Lattices: the sites of a finite sample and its geometry.

A :class:`Lattice` is a unit cell (tagged sites) and its primitive vectors. The
sites are stored in *Lattice.coor*, a structured array with the
coordinates and the sublattice tag of each site. *get_lattice* fills it, and
the other methods (cuts, shifts, rotations, removal of sites) modify it in
place.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.spatial import cKDTree
import tbkit.error_handling as error_handling


PI = np.pi
#: Longest sublattice tag, in characters.
TAG_LEN = error_handling.TAG_LEN
#: Site dtype of a lattice in the plane (coordinates and sublattice tag).
COOR_DTYPE = [('x', 'f8'), ('y', 'f8'), ('tag', 'U{}'.format(TAG_LEN))]
#: Site dtype of a lattice in 3D space (*unit_cell* and *prim_vec* given as 3-tuples).
COOR_DTYPE_3D = [('x', 'f8'), ('y', 'f8'), ('z', 'f8'), ('tag', 'U{}'.format(TAG_LEN))]


def _tag_pair(tag: str | Sequence[str]) -> tuple[str, str]:
    '''
    Private function. The sublattice tags (tag_i, tag_j) of a bond selector
    'tag': a string of two one-character tags (``'ab'``) or a pair of tags
    (``('Mo', 'S')``).
    '''
    return str(tag[0]), str(tag[1])


def _sort_index(keys: Sequence[NDArray], tag_codes: Callable[[], NDArray]) -> NDArray:
    '''
    Private function. Indices sorting the sites by *keys* (primary first:
    (y, x), or (z, y, x) in 3D space), sites at the same position by tag
    (*tag_codes* returns the rank of each site's tag), as
    ``np.sort(coor, order=sort_order())`` does.

    One stable sort on the first two keys (as a complex number, compared
    lexicographically), fast on input made of sorted runs. Only when sites
    tie on these keys (two sites at the same position, or, in 3D space,
    sites on one line along x not already in order) does it fall back to a
    full lexicographic sort including the tags.
    '''
    lead = np.empty(len(keys[0]), complex)
    lead.real, lead.imag = keys[0], keys[1]
    order = np.argsort(lead, kind='stable')
    lead = lead[order]
    tied = np.flatnonzero(lead[:-1] == lead[1:])
    if len(keys) == 3 and len(tied):
        last = keys[2][order]
        if np.all(last[tied] < last[tied + 1]):
            return order
    elif not len(tied):
        return order
    return np.lexsort((tag_codes(), *keys[::-1]))


def _radix_argsort(key: NDArray[np.int64]) -> NDArray[np.intp]:
    '''
    Private function. Stable argsort of the non-negative integers *key*,
    16 bits at a time from the lowest (NumPy's stable sort of 16-bit
    integers is a radix sort, several times faster than a comparison sort).
    '''
    order = np.argsort(key.astype(np.uint16), kind='stable')
    shift, top = 16, int(key.max())
    while top >> shift:
        order = order[np.argsort((key[order] >> shift).astype(np.uint16), kind='stable')]
        shift += 16
    return order


class _Cells:
    '''
    Private class. The sites sorted by cubic cells of side *h*, row by row
    along x, so that the sites of three cells adjacent along x are contiguous.
    *order* is None when the cells would outnumber the sites by far.
    '''

    def __init__(self, cols: list[NDArray], h: float) -> None:
        sites = cols[0].size
        shape = [int(np.ptp(c) / h) + 3 for c in cols]
        self.order: NDArray[np.intp] | None = None
        if np.prod(shape, dtype=float) > 8 * sites + 1024:
            return
        strides = np.cumprod([1] + shape[:-1])
        cell = np.zeros(sites, np.int64)
        for c, stride in zip(cols, strides):
            cell += (((c - c.min()) / h).astype(np.int64) + 1) * stride
        self.order = _radix_argsort(cell)
        self.cell = cell[self.order]
        # end[c]: one past the last sorted position of cell c
        self.end = np.cumsum(np.bincount(cell, minlength=int(np.prod(shape))))
        self.cols = [c[self.order] for c in cols]
        # the rows of cells along x after this one (one step along y, z),
        # half of the neighbours: each pair once
        steps = [int(np.dot(np.array(off) - 1, strides[1:])) for off in np.ndindex(*(3,) * (len(cols) - 1))]
        self.rows = [s for s in steps if s > 0]

    def pairs(self, p: NDArray[np.intp], radius: float, chunk: int = 4096
              ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray]:
        '''
        The pairs of sorted positions (i in *p*, j > i) at most *radius*
        (no more than the side of the cells) apart, and their squared
        distances. In chunks of *p*, which keeps the arrays in cache.
        '''
        found: list[tuple[NDArray, NDArray, NDArray]] = []
        for start in range(0, p.size, chunk):
            i0 = p[start:start + chunk]
            cell = self.cell[i0]
            # the same row: the rest of the cell and the next one; the rows
            # after: the three cells along x
            lo = np.concatenate([i0 + 1] + [self.end[cell + (r - 2)] for r in self.rows])
            hi = np.concatenate([self.end[cell + (r + 1)] for r in [0] + self.rows])
            m = np.maximum(hi - lo, 0)
            start_j = np.cumsum(m)
            total = int(start_j[-1])
            if not total:
                continue
            start_j -= m + lo
            j = np.arange(total) - np.repeat(start_j, m)
            i = np.repeat(np.tile(i0, len(self.rows) + 1), m)
            d2 = np.zeros(j.size)
            for c in self.cols:
                d = c[j] - c[i]
                d2 += d * d
            near = np.flatnonzero(d2 <= radius * radius)
            found.append((i[near], j[near], d2[near]))
        if not found:
            return np.zeros(0, np.intp), np.zeros(0, np.intp), np.zeros(0)
        i, j, d2 = (np.concatenate(a) for a in zip(*found))
        return i, j, d2


def _shortest_bonds(cols: list[NDArray]) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]] | None:
    '''
    Private function. The pairs of sites (i, j) at the shortest nonzero
    distance (within the tolerance of ``np.isclose``), as positions in the
    returned order of the sites, sorted by cells about that distance. None
    when the cells do not fit (all sites at one point, or a very uneven
    density): use a k-d tree then.
    '''
    sites = cols[0].size
    ext = np.array([np.ptp(c) for c in cols])
    ext = ext[ext > 0]
    if not ext.size:
        return None
    h = float((np.prod(ext) / sites) ** (1 / ext.size))  # the mean spacing
    probe = np.unique(np.linspace(0, sites - 1, 64).astype(np.intp))
    while True:
        cells = _Cells(cols, h)
        if cells.order is None:
            return None
        d2 = cells.pairs(probe, h)[2]
        if np.any(d2 > 0):
            break
        h *= 1.5
    # a few sites bound the shortest distance from above, the pairs within
    # that bound give it exactly
    bound = np.sqrt(np.min(d2[d2 > 0])) * (1. + 1e-5) + 1e-8
    if bound < 0.8 * h:
        cells = _Cells(cols, bound)
        if cells.order is None:
            return None
    i, j, d2 = cells.pairs(np.arange(sites), bound)
    dis = np.sqrt(d2)
    bond = np.isclose(dis, np.min(dis[dis > 0]))
    assert cells.order is not None
    return i[bond], j[bond], cells.order


def _peel(i: NDArray[np.intp], j: NDArray[np.intp], sites: int) -> tuple[NDArray[np.bool_], bool]:
    '''
    Private function. Remove the sites of degree 1 from the graph of bonds
    (i, j), all of them at once, round after round until none is left
    (removing sites leaves the distances between the others unchanged).
    Returns the mask of the sites kept and whether any bond is left between
    them.
    '''
    keep = np.ones(sites, bool)
    while True:
        dang = np.bincount(i, minlength=sites) + np.bincount(j, minlength=sites) == 1
        if not dang.any():
            return keep, i.size > 0
        keep &= ~dang
        live = ~(dang[i] | dang[j])
        i, j = i[live], j[live]


#################################
# CLASS LATTICE
#################################


class Lattice():
    r'''
    Build up 1D, 2D or 3D lattice.
    Lattice is defined by the discrete operation:

    .. math::

        \mathbf{R} = n_1\mathbf{a}_1 + n_2\mathbf{a}_2 + n_3\mathbf{a}_3

    where :math:`\mathbf{a}_1`, :math:`\mathbf{a}_2`, :math:`\mathbf{a}_3` are the
    primitive vectors and :math:`n_1`, :math:`n_2`, :math:`n_3` are the number of
    unit cells along them.

    Parameters
    ----------
    unit_cell : List of dictionaries
        One dictionary per site within the unit cell. Each dictionary has two keys:

           * 'tag', string of 1 to 8 characters (``'a'``, ``'Mo'``,
             ``'Se1'``). Label of the associated sublattice.
           * 'r0', Tuple. Position: :math:`(x, y)`, or :math:`(x, y, z)` for a
             lattice in 3D space.
    prim_vec : List of tuples
        Define the primitive vectors. List of one/two/three tuples for 1D/2D/3D
        lattices, each the cartesian coordinates of a primitive vector: 2-tuples
        in the plane, or 3-tuples in 3D space (then *r0* must be 3-tuples too,
        and *coor* gains a 'z' field, see :data:`COOR_DTYPE_3D`).

    Notes
    -----
    In 3D space, the geometry methods acting in the plane (*rotation*,
    *ellipse_in*, *boundary_line*, ...) act on :math:`(x, y)` only (rotation
    about the z axis, cylinders, vertical planes), and *plot* draws the
    projection on the :math:`(x, y)` plane.

    Examples
    --------
    Example usage::

        # Line-Centered Square lattice
        unit_cell = [{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'a', 'r0': (0., 1.)}]
        prim_vec = [(0, 2), (2, 0)]
        lat = Lattice(unit_cell=unit_cell, prim_vec=prim_vec)
    '''

    def __init__(self, unit_cell: list[dict], prim_vec: Sequence[tuple[float, ...]]) -> None:
        error_handling.unit_cell(unit_cell)
        error_handling.prim_vec(prim_vec)
        error_handling.space_dim(unit_cell, prim_vec)
        self._setup(unit_cell, prim_vec, len(prim_vec[0]))

    def _setup(self, unit_cell: list[dict], prim_vec: Sequence[tuple[float, ...]], space_dim: int) -> None:
        '''
        Private method. The attributes of a lattice without sites.
        '''
        self.unit_cell = unit_cell
        self.prim_vec = prim_vec
        self.tags = np.unique(np.array([dic['tag'] for dic in self.unit_cell]))
        self.space_dim = space_dim  # 2, or 3 for a lattice in 3D space
        self.dtype = COOR_DTYPE if self.space_dim == 2 else COOR_DTYPE_3D
        self.n1, self.n2, self.n3 = 0, 0, 0
        self.coor = np.array([], dtype=self.dtype)
        self.sites = 0

    @classmethod
    def from_points(
        cls, points: ArrayLike, tags: str | Sequence[str] = 'a', box: Sequence[tuple[float, ...]] | None = None,
    ) -> 'Lattice':
        r'''
        Lattice whose sites are the given *points*, for what no unit cell
        generates: quasicrystals, amorphous networks, relaxed structures.
        Its sites are ready (no *get_lattice*), sorted by (y, x) as usual, so
        their indices are not those of *points*. When every distance is
        different, set the hoppings with *System.set_hopping_distance*.

        Parameters
        ----------
        points : Real array, shape (sites, 2) or (sites, 3)
            Positions.
        tags : String or list of strings, default 'a'
            Tag of every site, or one tag per site.
        box : List of tuples, or None, default None
            * None: a flake. It has no primitive vectors, so it takes neither
              *get_lattice*, nor a periodic *System*, nor a *KSpace*.
            * One to three vectors: the points are the unit cell of a crystal
              with these primitive vectors, and one cell of it is built. A
              *System* on it can be periodic (*get_bott_index*), and *KSpace*
              gives the bands of the repeated cell.

        Returns
        -------
        lat : **Lattice**

        Examples
        --------
        Example usage::

            rng = np.random.default_rng(0)
            lat = Lattice.from_points(10 * rng.random((100, 2)), box=[(10., 0.), (0., 10.)])
            sys = System(lat, periodic=True)
            sys.set_hopping_distance(3., lambda d: np.exp(-np.linalg.norm(d, axis=1)))
        '''
        pos = error_handling.points(points)
        labels = [tags] * len(pos) if isinstance(tags, str) else list(tags)
        error_handling.point_tags(labels, len(pos))
        unit_cell = [{'tag': str(tag), 'r0': tuple(r)} for tag, r in zip(labels, pos.tolist())]
        if box is not None:
            lat = cls(unit_cell=unit_cell, prim_vec=box)
            lat.get_lattice(*(1,) * len(box))
            return lat
        error_handling.unit_cell(unit_cell)
        lat = cls.__new__(cls)
        lat._setup(unit_cell, [], pos.shape[1])
        coor = np.zeros(len(pos), dtype=lat.dtype)
        for c, f in enumerate(('x', 'y', 'z')[:lat.space_dim]):
            coor[f] = pos[:, c]
        coor['tag'] = labels
        lat.coor = np.sort(coor, order=lat.sort_order())
        lat.sites = len(pos)
        return lat

    def _empty(self) -> 'Lattice':
        '''
        Private method. A lattice of the same geometry, without sites.
        '''
        lat = lattice.__new__(lattice)
        lat._setup(self.unit_cell, self.prim_vec, self.space_dim)
        return lat

    def get_lattice(self, n1: int, n2: int = 1, n3: int = 1) -> None:
        r'''
        Get the lattice positions, sorted by (y, x) -- by (z, y, x) in 3D space.

        Parameters
        ----------
        n1 : Positive Integer
            Number of unit cells along :math:`\mathbf{a}_1`.
        n2 : Positive Integer, default 1
            Number of unit cells along :math:`\mathbf{a}_2`.
        n3 : Positive Integer, default 1
            Number of unit cells along :math:`\mathbf{a}_3` (3D lattices only).

        Examples
        --------
        Example usage::

            # Line-Centered Square lattice
            unit_cell = [{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'a', 'r0': (0., 1.)}]
            prim_vec = [(0, 2), (2, 0)]
            lat = Lattice(unit_cell=unit_cell, prim_vec=prim_vec)
            lat.get_lattice(n1=4, n2=5)
        '''
        error_handling.get_lattice(self.prim_vec, n1, n2, n3)
        sites_uc = len(self.unit_cell)
        sites_tag = n1*n2*n3
        self.sites = sites_uc * sites_tag
        self.n1, self.n2, self.n3 = n1, n2, n3
        # sites r0 + i1 a1 + i2 a2 (+ i3 a3), enumerated so that they come out
        # in short runs already sorted by sort_order(): every primitive vector
        # runs in its increasing direction, the one with the largest leading
        # component outermost, and the sublattice index after the vectors that
        # change the leading coordinate (rows of constant y, or planes of
        # constant z). Sorting then only merges these runs (see _sort_index).
        counts = (n1, n2, n3)[:len(self.prim_vec)]
        vecs = [np.array(a, dtype='f8') for a in self.prim_vec]
        lead = [tuple(v[::-1]) for v in vecs]  # components in sort order
        sign = [1 if next(c for c in key if c != 0) > 0 else -1 for key in lead]
        outer_first = sorted(range(len(vecs)), reverse=True,
                             key=lambda k: tuple(sign[k]*c for c in lead[k]))
        nest: list[int | None] = list(outer_first)  # grid axes; None: sublattice
        nest.insert(sum(key[0] != 0 for key in lead), None)
        shape = [sites_uc if k is None else counts[k] for k in nest]

        def along(k: int | None, values: NDArray) -> NDArray:
            return values.reshape([-1 if p == k else 1 for p in nest])

        steps = [along(k, np.arange(counts[k]) if sign[k] > 0 else
                       np.arange(counts[k] - 1, -1, -1)) for k in range(len(vecs))]
        r0 = np.array([dic['r0'] for dic in self.unit_cell], dtype='f8')
        keys = []
        for c in range(self.space_dim):
            trans = np.zeros([1 if k is None else n for k, n in zip(nest, shape)])
            for i, v in zip(steps, vecs):  # same sum, in the same order, as i1 a1 + i2 a2 + ...
                trans += i * v[c]
            keys.append((trans + along(None, r0[:, c])).ravel())
        sub = np.broadcast_to(along(None, np.arange(sites_uc)), shape).ravel()
        uc_tags = np.array([dic['tag'] for dic in self.unit_cell], dtype=f'U{TAG_LEN}')
        order = _sort_index(keys[::-1],
                            lambda: np.unique(uc_tags, return_inverse=True)[1][sub])
        self.coor = np.zeros(self.sites, dtype=self.dtype)
        for c, f in enumerate(('x', 'y', 'z')[:self.space_dim]):
            self.coor[f] = keys[c][order]
        # tags written as their UCS-4 code points, the rest of the field staying 0
        chars = uc_tags.view(np.uint32).reshape(sites_uc, TAG_LEN)
        words = self.coor.view(np.uint32).reshape(self.sites, -1)
        start = 2*self.space_dim  # 'tag' follows the float64 coordinates
        sub = sub[order]
        for j in range(max(len(t) for t in uc_tags)):
            words[:, start + j] = chars[sub, j]

    def sort_order(self) -> tuple[str, ...]:
        '''
        Private method. Fields the sites are sorted by: ('y', 'x'), or
        ('z', 'y', 'x') in 3D space.
        '''
        return ('y', 'x') if self.space_dim == 2 else ('z', 'y', 'x')

    def distances(self) -> tuple[NDArray, ...]:
        '''
        Private method. Pairwise coordinate differences, *d[i, j]* from site
        *i* to site *j*: (dx, dy), or (dx, dy, dz) in 3D space.
        '''
        return tuple(self.coor[f] - self.coor[f].reshape(self.sites, 1)
                          for f in ('x', 'y', 'z')[:self.space_dim])

    def add_sites(self, coor: NDArray) -> None:
        '''
        Add sites.

        Parameters
        ----------
        coor : Structured array
            Fields 'x', 'y', 'tag' (and 'z' for a lattice in 3D space), with a tag
            field from 'U1' to 'U8'.

        Examples
        --------
        Example usage::

            # Square lattice
            unit_cell = [{'tag': 'a', 'r0': (0., 0.)}]
            prim_vec = [(0, 1), (1, 0)]
            lat = Lattice(unit_cell=unit_cell, prim_vec=prim_vec)
            lat.get_lattice(n1=2, n2=2)
            coor = np.array([(-1., -1, 'b'), (-2., -2, 'c')],
                                      dtype=[('x', 'f8'), ('y', 'f8'), ('tag', 'U1')])
            lat.add_sites(coor)
        '''
        error_handling.coor(coor, self.dtype)
        self.coor = np.concatenate([self.coor, coor.astype(self.dtype)])
        self.sites += len(coor)
        self.tags = np.unique(np.concatenate([self.tags, coor['tag']]))
        self.coor = self.coor[_sort_index(
            [self.coor[f] for f in self.sort_order()],
            lambda: np.unique(self.coor['tag'], return_inverse=True)[1])]

    def remove_sites(self, index: list[int]) -> None:
        '''
        Remove sites defined by their indices
        (use method lattice.plot(plt_index=True)
        to get access to the site indices).

        Parameters
        ----------
        index : List
            Site indices to be removed.

        Examples
        --------
        Example usage::

            # Square lattice
            unit_cell = [{'tag': 'a', 'r0': (0., 0.)}]
            prim_vec = [(0, 1), (1, 0)]
            lat = Lattice(unit_cell=unit_cell, prim_vec=prim_vec)
            lat.get_lattice(n1=2, n2=2)
            lat.remove_sites([0, 2])
        '''
        error_handling.empty_coor(self.coor)
        error_handling.remove_sites(index, self.sites)
        mask = np.ones(self.sites, bool)
        mask[index] = False
        self.coor = self.coor[mask]
        self.sites = self.coor.size

    def remove_dangling(self) -> None:
        '''
        Remove dangling sites
        (sites connected with just another site).
        '''
        error_handling.empty_coor(self.coor)
        while True:
            cols = [np.ascontiguousarray(self.coor[f]) for f in ('x', 'y', 'z')[:self.space_dim]]
            found = _shortest_bonds(cols)
            if found is None:
                keep, bonded = _peel(*self._shortest_bonds_tree(np.stack(cols, axis=1)), self.sites)
            else:
                # the bonds join positions in the order of the cells
                kept, bonded = _peel(found[0], found[1], self.sites)
                keep = np.empty(self.sites, bool)
                keep[found[2]] = kept
            removed = not keep.all()
            self.coor = self.coor[keep]
            self.sites = len(self.coor)
            # with no bond left the shortest distance changes: start again
            if not removed or bonded:
                break

    @staticmethod
    def _shortest_bonds_tree(coords: NDArray) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        '''
        Private function. The pairs of sites (i, j) at the shortest nonzero
        distance, from a k-d tree: for sites too unevenly spread for
        ``_shortest_bonds``.
        '''
        tree = cKDTree(coords, balanced_tree=False)
        # a few sites bound the shortest distance from above, the pairs within
        # that bound give it exactly
        probe = coords[np.unique(np.linspace(0, len(coords) - 1, 64).astype(int))]
        near = tree.query(probe, k=min(len(coords), 8))[0]
        if not np.any(near > 0):
            near = tree.query(coords, k=min(len(coords), 8))[0]
        bound = np.min(near[near > 0])
        pairs = tree.query_pairs(bound * (1. + 1e-5) + 1e-8, output_type='ndarray')
        dis = np.linalg.norm(coords[pairs[:, 1]] - coords[pairs[:, 0]], axis=1)
        bond = np.isclose(dis, np.min(dis[dis > 0]))
        return pairs[bond, 0], pairs[bond, 1]

    def shift_x(self, shift: float) -> None:
        '''
        Shift the x coordinates.

        Parameters
        ----------
        shift : Real number
            Shift value.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.real_number(shift, 'shift')
        self.coor['x'] += shift

    def shift_y(self, shift: float) -> None:
        '''
        Shift the y coordinates.

        Parameters
        ----------
        shift : Real number
            Shift value.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.real_number(shift, 'shift')
        self.coor['y'] += shift

    def change_sign_x(self) -> None:
        r'''
        Mirror the lattice: :math:`x \to -x` for every site.
        '''
        error_handling.empty_coor(self.coor)
        self.coor['x'] *= -1

    def change_sign_y(self) -> None:
        r'''
        Mirror the lattice: :math:`y \to -y` for every site.
        '''
        error_handling.empty_coor(self.coor)
        self.coor['y'] *= -1

    def shift_z(self, shift: float) -> None:
        '''
        Shift the z coordinates (3D lattices only).

        Parameters
        ----------
        shift : Real number
            Shift value.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.space_3d(self.space_dim)
        error_handling.real_number(shift, 'shift')
        self.coor['z'] += shift

    def change_sign_z(self) -> None:
        r'''
        Mirror the lattice: :math:`z \to -z` for every site (lattices in 3D space only).
        '''
        error_handling.empty_coor(self.coor)
        error_handling.space_3d(self.space_dim)
        self.coor['z'] *= -1

    def slab(self, z_min: float, z_max: float) -> None:
        r'''
        Keep only the sites with :math:`z_{min} < z < z_{max}` (3D lattices only).

        Parameters
        ----------
        z_min : Real number
        z_max : Real number, larger than *z_min*
        '''
        error_handling.empty_coor(self.coor)
        error_handling.space_3d(self.space_dim)
        error_handling.real_number(z_min, 'z_min')
        error_handling.real_number(z_max, 'z_max')
        error_handling.smaller(z_min, 'z_min', z_max, 'z_max')
        self.coor = self.coor[(self.coor['z'] > z_min) & (self.coor['z'] < z_max)]
        self.sites = len(self.coor)

    def boundary_line(self, cx: float, cy: float, co: float) -> None:
        r'''
        Keep only the sites with :math:`c_yy+c_xx > c_0`.

        Parameters
        ----------
        cx : Real number
            :math:`c_x` value.
        cy : Real number
            :math:`c_y` value.
        co : Real number
            :math:`c_0` value.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.real_number(cx, 'cx')
        error_handling.real_number(cy, 'cy')
        error_handling.real_number(co, 'co')
        self.coor = self.coor[cy * self.coor['y'] + cx * self.coor['x'] > co]
        self.sites = len(self.coor)

    def ellipse_in(self, rx: float, ry: float, x0: float, y0: float) -> None:
        r'''
        Select sites according to

        .. math::

            (x-x_0)^2/r_x^2+(y-y_0)^2/r_y^2 < 1\,  .

        Parameters
        ----------
        rx : Positive Real number
            Radius along :math:`x`.
        ry : Positive Real number
            Radius along :math:`y`.
        x0 : Real number
            :math:`x` center.
        y0 : Real number
            :math:`y` center.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.positive_real(rx, 'rx')
        error_handling.positive_real(ry, 'ry')
        error_handling.real_number(x0, 'x0')
        error_handling.real_number(y0, 'y0')
        self.coor = self.coor[(self.coor['x'] -x0) ** 2 / rx ** 2 +  \
                                        (self.coor['y'] -y0) ** 2 / ry ** 2 < 1.]
        self.sites = len(self.coor)

    def ellipse_out(self, rx: float, ry: float, x0: float, y0: float) -> None:
        r'''
        Select sites according to

        .. math::

            (x-x_0)^2/r_x^2+(y-y_0)^2/r_y^2 > 1\,  .

        Parameters
        ----------
        rx : Positive Real number
            Radius along :math:`x`.
        ry : Positive Real number
            Radius along :math:`y`.
        x0 : Real number
            :math:`x` center.
        y0 : Real number
            :math:`y` center.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.positive_real(rx, 'rx')
        error_handling.positive_real(ry, 'ry')
        error_handling.real_number(x0, 'x0')
        error_handling.real_number(y0, 'y0')
        self.coor = self.coor[(self.coor['x'] -x0) ** 2 / rx ** 2 +  \
                                        (self.coor['y'] -y0) ** 2 / ry ** 2 > 1.]
        self.sites = len(self.coor)

    def center(self) -> None:
        '''
        Fix the center of mass of the lattice at (0, 0) -- (0, 0, 0) in 3D space.
        '''
        error_handling.empty_coor(self.coor)
        for f in ('x', 'y', 'z')[:self.space_dim]:
            self.coor[f] -= np.mean(self.coor[f])

    def rotation(self, theta: float) -> None:
        r'''
        Rotate the lattice structure about the origin (about the z axis, in
        3D space) by the angle :math:`\theta`.

        Parameters
        ----------
        theta : Real number
            Rotation angle in degrees, counterclockwise.
        '''
        error_handling.empty_coor(self.coor)
        error_handling.real_number(theta, 'theta')
        theta *= PI / 180
        x = self.coor['x'].copy()
        y = self.coor['y'].copy()
        self.coor['x'] = x * np.cos(theta) - y * np.sin(theta)
        self.coor['y'] = y * np.cos(theta) + x * np.sin(theta)

    def clean_coor(self) -> None:
        '''
        Remove duplicate sites.

        Sites whose coordinates agree to 4 decimals are the same site, whatever
        their tags: only one of them is kept. Use it after joining lattices or
        adding sites that may overlap.
        '''
        error_handling.empty_coor(self.coor)
        fields = ('x', 'y', 'z')[:self.space_dim]
        # round(4) is rint(1e4 x) / 1e4: as integers (exact floats below
        # 2**52), the same order and equalities
        ints = []
        for f in fields:
            k = self.coor[f] * 1e4
            ints.append(np.rint(k, out=k))
        low = [float(k.min()) for k in ints]
        high = [float(k.max()) for k in ints]
        cells = np.prod([b - a + 1. for a, b in zip(low, high)])  # NaN, inf if not finite
        if cells < 2. ** 53 and max(np.abs(low + high)) < 2. ** 52:
            spans = [int(b - a) for a, b in zip(low, high)]
            for k, a in zip(ints, low):
                k -= a
            key = ints[0]
            for k, span in zip(ints[1:], spans[1:]):
                key = key * (span + 1) + k  # one exact key, ordered by x, then y (then z)
            # stable radix sorts on the top 16 bits of each axis, minor axis
            # first, skipping a leading axis already in order (y after
            # get_lattice): the full order unless two values share these bits
            order = None
            for k, span in zip(ints[::-1], spans[::-1]):
                scale = 2. ** -max(span.bit_length() - 16, 0)
                if order is None:
                    if np.all(k[1:] >= k[:-1]):
                        continue
                    order = np.argsort((k * scale).astype(np.uint16), kind='stable')
                else:
                    order = order[np.argsort((k[order] * scale).astype(np.uint16), kind='stable')]
            if order is None:
                order = np.arange(key.size)
            sorted_key = key[order]
            if np.any(sorted_key[1:] < sorted_key[:-1]):
                order = _radix_argsort(key.astype(np.int64))
                sorted_key = key[order]
            new = np.ones(order.size, bool)
            np.not_equal(sorted_key[1:], sorted_key[:-1], out=new[1:])
        else:
            keys = [self.coor[f].round(4) for f in fields]
            order = np.lexsort(keys[::-1])  # stable: the first occurrence leads its group
            new = np.ones(order.size, bool)
            if order.size > 1:
                new[1:] = np.any([k[order][1:] != k[order][:-1] for k in keys], axis=0)
        self.coor = self.coor[order[new]]
        self.sites = len(self.coor)

    def __add__(self, other: 'Lattice') -> 'Lattice':
        '''
        Overloading operator +.
        '''
        error_handling.lat(other)
        error_handling.empty_coor(self.coor)
        error_handling.empty_coor(other.coor)
        coor = np.concatenate([self.coor, other.coor])
        tags = np.concatenate([self.tags, other.tags])
        lat = self._empty()
        lat.add_sites(coor)
        lat.sites = self.sites + other.sites
        lat.tags = np.unique(tags)
        return lat

    def __iadd__(self, other: 'Lattice') -> 'Lattice':
        '''
        Overloading operator +=.
        '''
        error_handling.lat(other)
        error_handling.empty_coor(self.coor)
        error_handling.empty_coor(other.coor)
        self.coor = np.concatenate([self.coor, other.coor])
        self.sites += other.sites
        self.tags = np.unique(np.concatenate([self.tags, other.tags]))
        return self

    def __sub__(self, other: 'Lattice') -> 'Lattice':
        '''
        Overloading operator -.

        .. note::

            The tags are not considered in the lattice subtraction.
        '''
        error_handling.lat(other)
        error_handling.empty_coor(self.coor)
        error_handling.empty_coor(other.coor)
        boo = self.overlaps(other)
        coor = self.coor[np.logical_not(boo)]
        lat = self._empty()
        lat.add_sites(coor)
        lat.sites = len(lat.coor)
        lat.tags = self.tags
        return lat

    def __isub__(self, other: 'Lattice') -> 'Lattice':
        '''
        Overloading operator -=.

        .. note::

            The tags are not considered in the lattice subtraction.
        '''
        error_handling.lat(other)
        error_handling.empty_coor(self.coor)
        error_handling.empty_coor(other.coor)
        boo = self.overlaps(other)
        self.coor = self.coor[np.logical_not(boo)]
        self.sites = int(np.sum(np.logical_not(boo)))
        return self

    def overlaps(self, other: 'Lattice') -> NDArray[np.bool_]:
        '''
        Private method. Mask of the sites of *self* that coincide with a site
        of *other*.
        '''
        names = self.coor.dtype.names or ()
        other_names = other.coor.dtype.names or ()
        fields = [f for f in ('x', 'y', 'z') if f in names]
        boo = np.zeros(self.sites, bool)
        if self.sites == 0 or other.coor.size == 0:
            return boo
        mine = np.stack([self.coor[f] for f in fields], axis=1)
        theirs = np.stack([other.coor[f] if f in other_names else np.zeros(other.coor.size)
                           for f in fields], axis=1)
        # np.isclose(c, a) holds when |c - a| <= 1e-8 + 1e-5 |a|: every such
        # pair lies within this Chebyshev radius, then gets the exact test
        reach = 1e-8 + 1e-5 * np.max(np.abs(mine))
        reach = reach * (1. + 1e-12) + 1e-300
        pairs = cKDTree(mine).sparse_distance_matrix(
            cKDTree(theirs), reach, p=np.inf, output_type='ndarray')
        i, j = pairs['i'], pairs['j']
        match = np.all(np.isclose(theirs[j], mine[i]), axis=1)
        boo[i[match]] = True
        return boo

    def plot(
        self,
        ms: float = 20,
        fs: float = 20,
        plt_index: bool = False,
        axis: bool = False,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        '''
        Plot the lattice in real space (its projection on the (x, y) plane,
        in 3D space).

        Parameters
        ----------
        ms : Positive number, default 20
            Markersize.
        fs : Positive number, default 20
            Fontsize.
        plt_index : Boolean, default False
            Plot site labels.
        axis : Boolean, default False
            Plot axis.
        figsize : Tuple, default None
            Figsize.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_coor(self.coor)
        error_handling.positive_real(ms, 'ms')
        error_handling.positive_real(fs, 'fs')
        error_handling.boolean(plt_index, 'plt_index')
        error_handling.boolean(axis, 'axis')
        if figsize is None:
            figsize = (5, 5)
        error_handling.list_tuple_2elem(figsize, 'figsize')
        error_handling.positive_real(figsize[0], 'figsize[0]')
        error_handling.positive_real(figsize[1], 'figsize[1]')
        fig, ax = plt.subplots(figsize=figsize)
        # plot sites
        colors = ['b', 'r', 'g', 'y', 'm', 'k']
        for color, tag in zip(colors, self.tags):
            plt.plot(self.coor['x'][self.coor['tag'] == tag],
                        self.coor['y'][self.coor['tag'] == tag],
                       'o', color=color, ms=ms, markeredgecolor='none')
        ax.set_aspect('equal')
        ax.set_xlim(np.min(self.coor['x'])-1., np.max(self.coor['x'])+1.)
        ax.set_ylim(np.min(self.coor['y'])-1., np.max(self.coor['y'])+1.)
        if not axis:
            ax.axis('off')
        # plot indices
        if plt_index:
            indices = ['{}'.format(i) for i in range(self.sites)]
            for l, x, y in zip(indices, self.coor['x'], self.coor['y']):
                plt.annotate(l, xy=(x, y), xytext=(0, 0),
                                    textcoords='offset points',
                                    ha='right', va='bottom', size=fs)
        plt.draw()
        return fig

    def show(self) -> None:
        '''
        Display the open figures.

        Calls ``plt.show()``: in a script, the program waits until the windows are
        closed.
        '''
        plt.show()


# Backward-compatible lowercase alias (pre-0.2 API).
lattice = Lattice
