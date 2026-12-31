r"""
Real-space Tight-Binding models with several orbitals per site and an
optional spin: :class:`OrbitalSystem` extends :class:`tbkit.system.System`
with Slater-Koster hoppings between s, p and d orbitals (see
:mod:`tbkit.slater_koster`), non-orthogonal bases (an overlap matrix),
and spin-dependent terms -- Kane-Mele intrinsic spin-orbit coupling,
Rashba coupling, Zeeman fields and atomic :math:`\lambda\mathbf{L}\cdot\mathbf{S}`.

Rows of the Hamiltonian are ordered site by site, then orbital by orbital
(in the order given for the site's tag), then spin (up, down): the row of
orbital *o* with spin *s* on site *i* is *sys.row(i, o, s)*.
"""
from __future__ import annotations

from collections.abc import MutableMapping, MutableSequence
from functools import partial
from typing import Callable, Iterator

import numpy as np
from numpy.typing import NDArray
import scipy.linalg as LA
import scipy.sparse as sparse

import tbkit.error_handling as error_handling
from tbkit.lattice import Lattice
from tbkit.slater_koster import _sk_blocks, orbital_angular_momentum
from tbkit.system import System

SIGMA = [np.array([[0., 1.], [1., 0.]], dtype='c16'),
              np.array([[0., -1j], [1j, 0.]], dtype='c16'),
              np.array([[1., 0.], [0., -1.]], dtype='c16')]


def _by_shape(blocks: list) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
    '''
    Private function. Blocks (i, j, matrix) as arrays (positions in the
    list, i, j, stacked matrices), one group per matrix shape.
    '''
    groups: dict = {}
    for k, blk in enumerate(blocks):
        groups.setdefault(np.shape(blk[2]), []).append((k, *blk))
    out = []
    for group in groups.values():
        pos, i, j, mats = zip(*group)
        out.append((np.array(pos, int), np.array(i, int), np.array(j, int), np.array(mats, 'c16')))
    return out


class _BondBlocks(MutableSequence):
    '''
    Private class. A list of bond blocks (i, j, matrix), stored as stacked
    arrays (the groups of *_by_shape*). Its items are made when they are
    asked for, their matrices being views of the stacks; a change of the
    list itself drops the arrays.
    '''

    def __init__(self, groups: list) -> None:
        self._groups: list | None = groups
        self._list: list | None = None

    def groups(self) -> list:
        return _by_shape(self._items()) if self._groups is None else self._groups

    def _items(self) -> list:
        if self._list is None:
            items: list = [None] * len(self)
            for pos, i, j, mats in self.groups():
                for k, *blk in zip(pos.tolist(), i.tolist(), j.tolist(), mats):
                    items[k] = tuple(blk)
            self._list = items
        return self._list

    def _edit(self) -> list:
        items, self._groups = self._items(), None
        return items

    def __len__(self) -> int:
        return len(self._items()) if self._groups is None else sum(len(g[0]) for g in self._groups)

    def __getitem__(self, k):
        return self._items()[k]

    def __setitem__(self, k, blk) -> None:
        self._edit()[k] = blk

    def __delitem__(self, k) -> None:
        del self._edit()[k]

    def insert(self, index: int, value: tuple) -> None:
        self._edit().insert(index, value)

    def __repr__(self) -> str:
        return repr(self._items())


class _SiteBlocks(MutableMapping):
    '''
    Private class. A dictionary {site: matrix} of onsite blocks, stored as
    the bond blocks (site, site, matrix) of *_BondBlocks*.
    '''

    def __init__(self, groups: list) -> None:
        self._blocks = _BondBlocks(groups)
        self._dict: dict | None = None

    def groups(self) -> list:
        if self._dict is None:
            return self._blocks.groups()
        return _by_shape([(i, i, mat) for i, mat in self._dict.items()])

    def _items(self) -> dict:
        if self._dict is None:
            self._dict = {i: mat for i, _, mat in self._blocks}
        return self._dict

    def __len__(self) -> int:
        return len(self._blocks) if self._dict is None else len(self._dict)

    def __iter__(self) -> Iterator[int]:
        return iter(self._items())

    def __getitem__(self, site):
        return self._items()[site]

    def __setitem__(self, site, mat) -> None:
        self._items()[site] = mat

    def __delitem__(self, site) -> None:
        del self._items()[site]

    def __repr__(self) -> str:
        return repr(self._items())


def _groups(blocks) -> list:
    '''
    Private function. The groups of *_by_shape* of bond blocks or onsite
    blocks, also of a plain list or dictionary.
    '''
    if isinstance(blocks, (_BondBlocks, _SiteBlocks)):
        return blocks.groups()
    if isinstance(blocks, dict):
        blocks = [(i, i, mat) for i, mat in blocks.items()]
    return _by_shape(blocks)


class OrbitalSystem(System):
    r'''
    Solve a real-space Tight-Binding model with several orbitals per site
    and, optionally, spin.

    Parameters
    ----------
    lat : **Lattice** class instance
    orbitals : Dictionary
        Default value None (one 's' orbital per
        site). key: sublattice tag, val: list of orbital names (see
        :data:`tbkit.slater_koster.ORBITALS`), e.g. ``{'a': ['s', 'px', 'py', 'pz']}``.
    spin : Boolean, default False
        Give every orbital a
        spin-1/2 degree of freedom.
    periodic : Boolean, or tuple of booleans, default False
        Periodic boundaries (see *System*); the bond vectors of the
        Slater-Koster, spin-orbit and Rashba blocks are then those of the
        shortest image.

    Notes
    -----
    Everything of **System** still applies: *set_hopping* (and the disorder,
    defect and Peierls methods) sets hoppings :math:`t` that connect equal
    orbitals and equal spins of the two sites (:math:`t\,\mathbb{1}`), and
    *set_onsite* with plain numbers shifts every orbital of a site. Onsite
    energies can also be given orbital by orbital, and full hopping blocks
    come from *set_slater_koster*, *set_spin_orbit*, *set_rashba* or
    *set_hopping_block*. Call *set_peierls_phase* / *set_magnetic_field*
    last: they multiply every hopping (and block) set so far.

    Examples
    --------
    Example usage::

        # graphene's sp3 bands: four orbitals per carbon
        sys = OrbitalSystem(lat, orbitals={'a': ['s', 'px', 'py', 'pz'],
                                                        'b': ['s', 'px', 'py', 'pz']})
        sys.set_onsite({'a': {'s': -8.87}, 'b': {'s': -8.87}})
        sys.set_slater_koster(1, {'ss_sigma': -6.77, 'sp_sigma': 5.58,
                                             'pp_sigma': 5.04, 'pp_pi': -3.03})
        sys.get_ham()
    '''

    #: Above this many sites, *_bonds* finds bonds with a k-d tree
    #: (*System._sparse_distances*) instead of all pair distances.
    bond_tree_min = 200

    def __init__(self, lat: Lattice, orbitals: dict[str, list[str]] | None = None,
                 spin: bool = False, periodic: bool | tuple[bool, ...] = False) -> None:
        System.__init__(self, lat, periodic)
        error_handling.boolean(spin, 'spin')
        if orbitals is None:
            orbitals = {tag: ['s'] for tag in lat.tags}
        error_handling.orbital_dict(orbitals, lat.tags)
        self.orbitals = {tag: list(orbs) for tag, orbs in orbitals.items()}
        self.spin = spin
        self.ns = 2 if spin else 1
        self.onsite_orb: dict = {}  # tag -> {orbital: energy}
        self.blocks: dict = {}  # name -> list of (i, j, matrix): bond blocks, upper part
        self.directed_blocks: dict = {}  # name -> list of (i, j, matrix): i, j elements only, no conjugate
        self.overlap_blocks: dict = {}  # name -> list of (i, j, matrix)
        self.onsite_blocks: dict = {}  # name -> {site: matrix}
        self.overlap = None
        self._index()

    # ------------------------------------------------------------------
    # indexing
    # ------------------------------------------------------------------

    _patterns: list = []  # the last two (Hamiltonian and overlap), see *_block_pattern*

    def _index(self) -> None:
        '''
        Private method. Rows of every site, orbital and spin.
        '''
        tags = self.lat.coor['tag']
        self.norb_site = np.zeros(len(tags), dtype=int)
        self._code = np.full(len(tags), -1)  # position of each site's tag in *orbitals*
        for k, (tag, orbs) in enumerate(self.orbitals.items()):
            sel = tags == tag
            self.norb_site[sel] = len(orbs) * self.ns
            self._code[sel] = k
        error_handling.site_orbitals(tags[self._code < 0])
        self.offset = np.concatenate([[0], np.cumsum(self.norb_site)[:-1]]).astype(int)
        self.n_rows = int(self.norb_site.sum())
        self.orb_site = np.repeat(np.arange(self.lat.sites), self.norb_site)

    def row(self, site: int, orbital: str, spin: int = 0) -> int:
        '''
        Get the row of an orbital.

        Parameters
        ----------
        site : Integer
            Site index.
        orbital : String
            Orbital name (one of the site's).
        spin : 0 (up) or 1 (down), default 0

        Returns
        -------
        row : Integer
        '''
        self._index()
        error_handling.site_index(site, self.lat.sites)
        orbs = self.orbitals[self.lat.coor['tag'][site]]
        error_handling.orbital_of_site(orbital, orbs)
        error_handling.spin_index(spin, self.ns)
        return int(self.offset[site] + orbs.index(orbital) * self.ns + spin)

    def _kron_spin(self, mats: NDArray) -> NDArray:
        '''
        Private method. Orbital matrices (shape (m, p, q)) times the spin identity.
        '''
        if not self.spin:
            return np.asarray(mats, dtype='c16')
        m, p, q = mats.shape
        return np.einsum('mpq,st->mpsqt', mats, np.eye(2)).reshape(m, 2 * p, 2 * q)

    def _same_orbitals(self, tag_i: str, tag_j: str) -> NDArray:
        '''
        Private method. Matrix connecting equal orbitals of sites tagged tag_i and tag_j.
        '''
        oi, oj = self.orbitals[tag_i], self.orbitals[tag_j]
        return np.array([[1. if a == b else 0. for b in oj] for a in oi])

    def _pair_blocks(self, i: NDArray, j: NDArray,
                          make: Callable[[str, str, NDArray], NDArray]) -> _BondBlocks:
        '''
        Private method. Bond blocks (i, j, matrix) in the order of the
        bonds, *make(tag_i, tag_j, idx)* giving the stacked matrices of the
        bonds *idx* between sites of those tags.
        '''
        self._index()
        tags = list(self.orbitals)
        key = self._code[i] * len(tags) + self._code[j]
        groups = []
        for k in np.flatnonzero(np.bincount(key)).tolist():
            idx = np.flatnonzero(key == k)
            groups.append((idx, i[idx], j[idx], make(tags[k // len(tags)], tags[k % len(tags)], idx)))
        return _BondBlocks(groups)

    def _site_blocks(self, make: Callable[[str], NDArray], tags: list[str] | None = None) -> _SiteBlocks:
        '''
        Private method. Onsite blocks {site: matrix} of the sites of *tags*
        (default every tag), one matrix *make(tag)* per tag.
        '''
        self._index()
        groups, n = [], 0
        for k, tag in enumerate(self.orbitals):
            if tags is None or tag in tags:
                sites = np.flatnonzero(self._code == k)
                groups.append((np.arange(n, n + len(sites)), sites, sites,
                                     np.repeat(np.asarray(make(tag), 'c16')[None], len(sites), axis=0)))
                n += len(sites)
        return _SiteBlocks(groups)

    # ------------------------------------------------------------------
    # onsite terms
    # ------------------------------------------------------------------

    def set_onsite(self, dict_onsite: dict) -> None:
        '''
        Set onsite energies.

        Parameters
        ----------
        dict_onsite : Dictionary
            key: sublattice tag, val: onsite
            energy (a number, applied to every orbital of the sites), or a
            dictionary {orbital: energy} (orbitals not given get 0).

        Examples
        --------
        Example usage::

            sys.set_onsite({'a': 0.5, 'b': {'s': -8.87, 'pz': 0.}})
        '''
        error_handling.sites(self.lat.sites)
        error_handling.set_onsite_orb(dict_onsite, self.lat.tags, self.orbitals)
        numbers = {tag: val for tag, val in dict_onsite.items() if not isinstance(val, dict)}
        System.set_onsite(self, numbers)
        self.onsite_orb = {tag: dict(val) for tag, val in dict_onsite.items() if isinstance(val, dict)}

    def set_zeeman(self, b: tuple[float, float, float]) -> None:
        r'''
        Set a Zeeman field :math:`\mathbf{b}\cdot\boldsymbol\sigma` on every
        orbital (``spin=True`` only).

        Parameters
        ----------
        b : Tuple of three real numbers :math:`(b_x, b_y, b_z)`
        '''
        error_handling.spinful(self.spin)
        error_handling.vector3(b, 'b')
        field = sum(c * s for c, s in zip(b, SIGMA))
        self.onsite_blocks['zeeman'] = self._site_blocks(
            lambda tag: np.kron(np.eye(len(self.orbitals[tag])), field))

    def set_atomic_soc(self, lam: float, tags: list[str] | None = None) -> None:
        r'''
        Set the atomic spin-orbit coupling
        :math:`\lambda\,\mathbf{L}\cdot\mathbf{S} = \frac{\lambda}{2}\sum_k L_k\sigma_k`
        on the p orbitals (``spin=True`` only; the sites must carry all three
        of px, py, pz). It splits them into :math:`j = 3/2` (at
        :math:`+\lambda/2`) and :math:`j = 1/2` (at :math:`-\lambda`) levels.

        Parameters
        ----------
        lam : Real number
            :math:`\lambda`.
        tags : List of tags
            Default value None (every tag with p orbitals).
        '''
        error_handling.spinful(self.spin)
        error_handling.real_number(lam, 'lam')
        if tags is None:
            tags = [t for t, orbs in self.orbitals.items() if 'px' in orbs]
        error_handling.p_shell(tags, self.orbitals)
        L = orbital_angular_momentum()

        def soc(tag: str) -> NDArray:
            orbs = self.orbitals[tag]
            mat = np.zeros((2 * len(orbs), 2 * len(orbs)), 'c16')
            idx = [orbs.index(o) for o in ('px', 'py', 'pz')]
            for k in range(3):
                emb = np.zeros((len(orbs), len(orbs)), 'c16')
                emb[np.ix_(idx, idx)] = L[k]
                mat += 0.5 * lam * np.kron(emb, SIGMA[k])
            return mat

        self.onsite_blocks['atomic_soc'] = self._site_blocks(soc, tags)

    # ------------------------------------------------------------------
    # bond blocks
    # ------------------------------------------------------------------

    def _bonds(self, n: int) -> tuple[NDArray, NDArray, NDArray]:
        '''
        Private method. Bonds of order n (oriented, see *get_bonds*) and their vectors.
        '''
        if self.lat.sites > self.bond_tree_min:
            self._sparse_distances(n)
        else:
            self.get_distances(n)
        self.nmax = len(self.dist_uni) - 1
        error_handling.positive_int_lim(n, 'n', self.nmax)
        i, j, _ = self.get_bonds(n)
        return i, j, self._bond_vectors(i, j)

    def set_slater_koster(self, n: int, params: dict, overlap: dict | None = None) -> None:
        r'''
        Set the hoppings between the orbitals of every pair of *n*-th
        neighbours from Slater-Koster bond integrals (see
        :func:`tbkit.slater_koster.sk_block`), replacing those set before for
        the same *n*. The blocks are spin independent.

        Parameters
        ----------
        n : Positive integer
            Neighbour order (1 for nearest neighbours).
        params : Dictionary
            Bond integrals (e.g. ``{'pp_sigma': 5.04, 'pp_pi': -3.03}``), or {tag
            pair: bond integrals} (e.g. ``{'ab': {...}, 'ba': {...}}``, for bonds
            from an 'a' to a 'b' site; with longer tags, pairs as keys: ``{('Mo',
            'S'): {...}, ...}``).
        overlap : Dictionary, default None
            Bond integrals of the
            overlap matrix :math:`S_{ij} = \langle i|j\rangle`, in the same
            format: the basis is then non-orthogonal, and *get_eig* solves
            :math:`H\psi = ES\psi`.
        '''
        error_handling.positive_int(n, 'n')
        i, j, d = self._bonds(n)
        tags = self.lat.coor['tag']
        for store, par in ((self.blocks, params), (self.overlap_blocks, overlap)):
            if par is None:
                store.pop(('sk', n), None)
                continue
            by_pair = error_handling.sk_pair_params(par, tags[i], tags[j])
            store[('sk', n)] = self._pair_blocks(i, j, partial(self._sk_pair, d=d, par=par, by_pair=by_pair))

    def _sk_pair(self, tag_i: str, tag_j: str, idx: NDArray, d: NDArray, par: dict, by_pair: bool) -> NDArray:
        '''
        Private method. Slater-Koster blocks (with spin) of the bonds
        *d[idx]* from a *tag_i* to a *tag_j* site.
        '''
        pair = (tag_i, tag_j)
        p = par[pair if pair in par else tag_i + tag_j] if by_pair else par
        error_handling.sk_params(p)
        return self._kron_spin(_sk_blocks(self.orbitals[tag_i], self.orbitals[tag_j], d[idx], p))

    def set_spin_orbit(self, lam: float, n: int = 2) -> None:
        r'''
        Set the Kane-Mele intrinsic spin-orbit coupling on the *n*-th
        neighbours (``spin=True`` only),

        .. math::

            H_{SO} = i\lambda\sum_{\langle\langle ij\rangle\rangle}\nu_{ij}\,
                     c_i^\dagger\sigma_z c_j\, ,\qquad
            \nu_{ij} = \sum_k \mathrm{sign}\left[(\mathbf{d}_{ik}\times\mathbf{d}_{kj})_z\right]\, ,

        the sum running over the nearest neighbours :math:`k` shared by
        :math:`i` and :math:`j` (one on the honeycomb lattice, where
        :math:`\nu_{ij} = \pm1` says whether the path turns left or right).
        It connects equal orbitals of the two sites.

        Parameters
        ----------
        lam : Real number
            :math:`\lambda`.
        n : Positive integer, default 2
            Neighbour order.
        '''
        error_handling.spinful(self.spin)
        error_handling.real_number(lam, 'lam')
        error_handling.positive_int(n, 'n')
        ni, nj, _ = self._bonds(1)
        i, j, _ = self._bonds(n)
        # every path a -> k -> b along two nearest-neighbour bonds
        u, v = np.concatenate([ni, nj]), np.concatenate([nj, ni])
        order = np.argsort(u, kind='stable')
        u, v = u[order], v[order]
        deg = np.bincount(u, minlength=self.lat.sites)
        start = np.concatenate([[0], np.cumsum(deg)[:-1]])
        first = np.repeat(np.arange(len(u)), deg[v])
        second = start[v[first]] + np.arange(len(first)) - np.repeat(np.cumsum(deg[v]) - deg[v], deg[v])
        pa, pk, pb = u[first], v[first], v[second]
        # the paths joining the two ends of a bond i -> j, through a shared neighbour k
        n_sites = self.lat.sites
        bond_key, path_key = i * n_sites + j, pa * n_sites + pb
        sort = np.argsort(bond_key)
        pos = np.minimum(np.searchsorted(bond_key[sort], path_key), len(sort) - 1)
        hit = bond_key[sort][pos] == path_key if len(sort) else np.zeros(len(path_key), bool)
        d1, d2 = self._bond_vectors(pa[hit], pk[hit]), self._bond_vectors(pk[hit], pb[hit])
        nu = np.zeros(len(i))
        np.add.at(nu, sort[pos[hit]], np.sign(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]))
        keep = nu != 0
        i, j, nu = i[keep], j[keep], nu[keep]
        self.blocks[('soc', n)] = self._pair_blocks(
            i, j, lambda ta, tb, idx: (1j * lam * nu[idx])[:, None, None]
            * np.kron(self._same_orbitals(ta, tb), SIGMA[2])[None])

    def set_rashba(self, lam: float, n: int = 1) -> None:
        r'''
        Set a Rashba spin-orbit coupling on the *n*-th neighbours
        (``spin=True`` only),
        :math:`H_R = i\lambda\sum_{\langle ij\rangle} c_i^\dagger
        (\boldsymbol\sigma\times\hat{\mathbf{d}}_{ij})_z\, c_j`,
        :math:`\hat{\mathbf{d}}_{ij}` the bond direction. It connects equal
        orbitals of the two sites.

        Parameters
        ----------
        lam : Real number
            :math:`\lambda`.
        n : Positive integer, default 1
        '''
        error_handling.spinful(self.spin)
        error_handling.real_number(lam, 'lam')
        error_handling.positive_int(n, 'n')
        i, j, d = self._bonds(n)
        u = d / np.linalg.norm(d, axis=1)[:, None]
        spin = 1j * lam * (SIGMA[0][None] * u[:, 1, None, None] - SIGMA[1][None] * u[:, 0, None, None])

        def rashba(tag_i: str, tag_j: str, idx: NDArray) -> NDArray:
            same = self._same_orbitals(tag_i, tag_j)
            p, q = same.shape
            return np.einsum('pq,mst->mpsqt', same, spin[idx]).reshape(len(idx), 2 * p, 2 * q)

        self.blocks[('rashba', n)] = self._pair_blocks(i, j, rashba)

    def set_hopping_block(self, dict_block: dict[tuple[int, int], NDArray], hermitian: bool = True) -> None:
        r'''
        Set hopping blocks by hand, added to the others: key: site pair
        :math:`(i, j)`, val: matrix of shape (rows of i, rows of j) --
        orbitals, then spin, as *row* orders them.

        Parameters
        ----------
        dict_block : Dictionary
        hermitian : Boolean, default True
            Add the Hermitian conjugate of every block. If False, a block
            only fills the matrix elements :math:`H_{ij}` (non-reciprocal
            hoppings): give the pair :math:`(j, i)` its own block.

        Examples
        --------
        Example usage::

            # a spin-dependent Hatano-Nelson bond
            sys.set_hopping_block({(0, 1): np.diag([1.2, 0.8]),
                                              (1, 0): np.diag([0.8, 1.2])}, hermitian=False)
        '''
        error_handling.boolean(hermitian, 'hermitian')
        error_handling.set_hopping_def(None, {k: 0. for k in dict_block}, self.lat.sites, 'dict_block')
        self._index()
        blocks = (self.blocks if hermitian else self.directed_blocks).setdefault(('manual', 0), [])
        for (a, b), mat in dict_block.items():
            mat = np.asarray(mat, dtype='c16')
            error_handling.block_shape(mat, (self.norb_site[a], self.norb_site[b]))
            blocks.append((a, b, mat))

    def clear_hopping(self) -> None:
        '''
        Clear the hoppings: *hop*, and every hopping block.
        '''
        System.clear_hopping(self)
        self.blocks = {}
        self.directed_blocks = {}
        self.overlap_blocks = {}

    def set_peierls_phase(self, phase: Callable[..., NDArray]) -> None:
        r'''
        Apply the Peierls substitution (see *System.set_peierls_phase*) to
        the hoppings *hop* and to every hopping block set so far.

        Parameters
        ----------
        phase : Callable ``phase(xi, yi, xj, yj)``
        '''
        error_handling.is_callable(phase, 'phase')
        known: list = []  # (i, j, factor): bonds often carry both a hopping and blocks

        def factor(i: NDArray, j: NDArray) -> NDArray:
            for a, b, f in known:
                if np.array_equal(a[:len(i)], i) and np.array_equal(b[:len(j)], j):
                    return f[:len(i)]
            known.append((i, j, self._peierls_factor(phase, i, j)))
            return known[-1][2]

        if self.hop.size:
            self.hop['t'] *= factor(self.hop['i'].astype(int), self.hop['j'].astype(int))
        for store in (self.blocks, self.directed_blocks):
            for key in store:
                store[key] = _BondBlocks([(pos, i, j, mats * factor(i, j)[:, None, None])
                                                       for pos, i, j, mats in _groups(store[key])])

    # ------------------------------------------------------------------
    # Hamiltonian and eigenstates
    # ------------------------------------------------------------------

    def _padded(self, blocks) -> list[tuple[NDArray, NDArray, NDArray]]:
        '''
        Private method. (i, j, stacked matrices) of bond or onsite blocks,
        one item per block shape, the matrices filled up with zeros to the
        size of the largest site.
        '''
        m = self.norb_site.max()
        out = []
        for _, i, j, mats in _groups(blocks):
            if mats.shape[1:] != (m, m):
                small, mats = mats, np.zeros((len(i), m, m), 'c16')
                mats[:, :small.shape[1], :small.shape[2]] = small
            out.append((i, j, mats))
        return out

    def _scalar_blocks(self, i: NDArray, j: NDArray, t: NDArray) -> NDArray:
        '''
        Private method. Hoppings *t* between equal orbitals and spins as
        stacked matrices (see *_padded*).
        '''
        m = self.norb_site.max()
        tags = list(self.orbitals)
        same = np.zeros((len(tags), len(tags), m, m))
        for a, tag_a in enumerate(tags):
            for b, tag_b in enumerate(tags):
                mat = np.kron(self._same_orbitals(tag_a, tag_b), np.eye(self.ns))
                same[a, b, :mat.shape[0], :mat.shape[1]] = mat
        mats = np.zeros((len(i), m, m), 'c16')
        for p, q in np.argwhere(same.any((0, 1))):
            part = same[:, :, p, q]
            mats[:, p, q] = t if part.all() else t * part[self._code[i], self._code[j]]
        return mats

    @staticmethod
    def _merge(parts: list) -> list:
        '''
        Private method. Bond blocks (i, j, matrices), those on the same bonds
        as the first item (or on the first ones of them) added to it.
        '''
        if len(parts) < 2:
            return parts
        i0, j0, total = parts[0]
        total, rest = total.copy(), []
        for i, j, mats in parts[1:]:
            if np.array_equal(i0[:len(i)], i) and np.array_equal(j0[:len(j)], j):
                total[:len(i)] += mats
            else:
                rest.append((i, j, mats))
        return [(i0, j0, total)] + rest

    def _block_pattern(self, upper: list, full: list) -> tuple[list, bool, NDArray, NDArray]:
        '''
        Private method. Where *_assemble* puts the blocks on the pairs of
        sites (i, j) of *upper* and *full*. The last two answers are kept,
        for the next call on the same bonds.

        Returns
        -------
        slots : List
            One (slots of the pairs, slots of the reversed pairs, is no slot
            met twice, reversed pairs) per item of *upper*, *full*, and the sites.
        single : Boolean
            True if every slot gets one block only.
        indices, indptr : Integer ndarrays
            CSR pattern of the blocks.
        '''
        sites = self.lat.sites
        for old_sites, old_upper, old_full, pattern in self._patterns:
            if old_sites == sites and [len(old_upper), len(old_full)] == [len(upper), len(full)] and all(
                    np.array_equal(a, b) for old, new in zip(old_upper + old_full, upper + full) for a, b in zip(old, new)):
                return pattern
        site = np.arange(sites)

        def layout(pairs: list) -> tuple[NDArray, NDArray, sparse.csr_matrix]:
            row, col = (np.concatenate(x) for x in zip(*pairs))
            return row, col, sparse.csr_matrix((np.arange(len(row)), (row, col)), shape=(sites, sites))

        pairs = [x for i, j in upper for x in ((i, j), (j, i))] + full + [(site, site)]
        row, col, order = layout(pairs)
        single = order.nnz == len(row)
        once = [True] * (len(upper) + len(full))
        flips: list = [None] * len(upper)
        if single:
            place = np.empty(len(row), int)
            place[order.data] = np.arange(len(row))
        else:
            for k, (i, j) in enumerate(upper):  # those of one item on one pair of sites: in one orientation
                low, high = np.minimum(i, j), np.maximum(i, j)
                once[k] = layout([(low, high)])[2].nnz == len(i)
                if not once[k]:
                    flips[k] = i > j
                    pairs[2 * k:2 * k + 2] = [(low, high), (high, low)]
            once[len(upper):] = [layout([p])[2].nnz == len(p[0]) for p in full]
            row, col, order = layout(pairs)
            order.data = np.arange(order.nnz)
            place = np.asarray(order[row, col]).ravel()
        parts = iter(np.split(place, np.cumsum([len(i) for i, _ in pairs])[:-1]))
        slots: list[tuple] = [(next(parts), next(parts), o, flip) for o, flip in zip(once, flips)]
        slots += [(next(parts), None, o, None) for o in once[len(upper):]] + [(next(parts), None, True, None)]
        pattern = slots, single, order.indices, order.indptr
        self._patterns = [(sites, upper, full, pattern)] + self._patterns[:1]
        return pattern

    def _assemble(self, upper: list, full: list, onsite: NDArray) -> sparse.csr_matrix:
        '''
        Private method. Sparse matrix of bond blocks (i, j, matrices): those
        of *upper* with their conjugate transpose, those of *full* as they
        are, and the matrix *onsite* of every site.

        The sites are sorted, not the elements: the matrix is block-sparse,
        with blocks of the size of the largest site, whose rows and columns
        beyond the orbitals of a smaller one are dropped at the end.
        '''
        sites, m = self.lat.sites, onsite.shape[1]
        upper, full = self._merge(upper), self._merge(full)
        slots, single, indices, indptr = self._block_pattern([(i, j) for i, j, _ in upper], [(i, j) for i, j, _ in full])
        data = np.zeros((len(indices), m, m), 'c16')

        def add(slot: NDArray, mats: NDArray, once: bool) -> None:
            if single:
                data[slot] = mats
            elif once:
                data[slot] += mats
            else:
                np.add.at(data, slot, mats)

        # a block and its conjugate transpose in turn, for an exactly Hermitian sum
        for (slot, slot_t, once, flip), (_, _, mats) in zip(slots, upper):
            mats_t = mats.conj().transpose(0, 2, 1)
            if not once:
                mats, mats_t = (np.where(flip[:, None, None], x, y) for x, y in ((mats_t, mats), (mats, mats_t)))
            add(slot, mats, once)
            add(slot_t, mats_t, once)
        for (slot, _, once, _), (_, _, mats) in zip(slots[len(upper):], full):
            add(slot, mats, once)
        add(slots[-1][0], onsite, True)
        ham = sparse.bsr_matrix((data, indices.copy(), indptr.copy()), shape=(sites * m, sites * m)).tocsr()
        ham.eliminate_zeros()
        if self.n_rows == sites * m:
            return ham
        keep = (np.arange(m) < self.norb_site[:, None]).ravel()
        column = np.cumsum(keep) - 1
        return sparse.csr_matrix((ham.data, column[ham.indices], np.r_[0, ham.indptr[1:][keep]]),
                                             shape=(self.n_rows, self.n_rows))

    def get_ham(self, **params) -> None:
        '''
        Get the Hamiltonian (and, for a non-orthogonal basis, the overlap
        matrix *overlap*).

        Parameters
        ----------
        params
            Values of the parameters of the value functions of
            *hop* (see *System.get_ham*).
        '''
        error_handling.orbital_terms(self.hop, {**self.blocks, 'directed': any(self.directed_blocks.values())})
        self._index()
        # one triangle (scalar hoppings and bond blocks) plus its conjugate
        # transpose: exactly Hermitian
        upper = [part for blocks in self.blocks.values() for part in self._padded(blocks)]
        full = [part for blocks in self.directed_blocks.values() for part in self._padded(blocks)]
        if self.hop.size:
            error_handling.hop_sites(self.hop, self.lat.sites)
            i, j = self.hop['i'].astype(int), self.hop['j'].astype(int)
            scalar = [(i, j, self._scalar_blocks(i, j, self._hop_t(params)))]
            if np.all(self.hop['ang'] >= 0) or np.all(self.hop['ang'] < 0):
                upper = scalar + upper
            else:
                full = scalar + full
        m = self.norb_site.max()
        used = np.arange(m) < self.norb_site[:, None]
        onsite = np.zeros((self.lat.sites, m, m), 'c16')
        diag = np.einsum('ikk->ik', onsite)  # a view
        if self.onsite.size == self.lat.sites:
            diag += self.onsite[:, None] * used
        for tag, energies in self.onsite_orb.items():
            sel = self.lat.coor['tag'] == tag
            for o, e in energies.items():
                k = self.orbitals[tag].index(o) * self.ns
                diag[sel, k:k + self.ns] += e
        for blocks in self.onsite_blocks.values():
            for i, _, mats in self._padded(blocks):
                onsite[i] += mats
        self.ham = self._assemble(upper, full, onsite)
        self.overlap = None
        overlap = [part for blocks in self.overlap_blocks.values() for part in self._padded(blocks)]
        if overlap:
            self.overlap = self._assemble(overlap, [], np.eye(m) * used[:, None, :].astype('c16'))

    def _set_states(self) -> None:
        '''
        Private method. Intensities summed over each site's orbitals and spin
        (Mulliken populations for a non-orthogonal basis), and sublattice
        polarizations.
        '''
        if self.overlap is None:
            weight = np.abs(self.rn) ** 2
        else:
            weight = np.real(self.rn.conj() * (self.overlap @ self.rn))
        self.intensity = np.zeros((self.lat.sites, self.rn.shape[1]))
        np.add.at(self.intensity, self.orb_site, weight)
        self.pola = np.zeros((self.rn.shape[1], len(self.lat.tags)))
        for i, tag in enumerate(self.lat.tags):
            self.pola[:, i] = np.sum(self.intensity[self.lat.coor['tag'] == tag, :], axis=0)

    def get_eig(self, eigenvec: bool = False, left: bool = False) -> None:
        r'''
        Get the eigenenergies (and eigenvectors), as *System.get_eig*. With a
        non-orthogonal basis (see *set_slater_koster*), solve the generalized
        problem :math:`H\psi = ES\psi` (eigenvectors normalized as
        :math:`\psi^\dagger S\psi = 1` for a Hermitian :math:`H`).

        Parameters
        ----------
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        left : Boolean
            Default value False (orthogonal basis only).
        '''
        if self.overlap is None:
            return System.get_eig(self, eigenvec, left)
        error_handling.empty_ham(self.ham)
        error_handling.boolean(eigenvec, 'eigenvec')
        error_handling.no_left(left)
        self.ln = np.array([], 'c16')
        ham, s = self.ham.toarray(), self.overlap.toarray()
        if (self.ham.conj().T != self.ham).nnz:
            en, vec = LA.eig(ham, s)
            ind = np.argsort(en.real, kind='stable')
            self.en, self.rn = en[ind], vec[:, ind]
        else:
            self.en, self.rn = LA.eigh(ham, s)
        if eigenvec:
            self._set_states()

    def _row_sites(self) -> NDArray:
        '''
        Private method. Site of every row of the Hamiltonian.
        '''
        self._index()
        return self.orb_site

    def get_eig_sparse(self, n_eig: int = 10, sigma: complex = 0., eigenvec: bool = False) -> None:
        '''
        Get the eigenpairs closest to *sigma* (see *System.get_eig_sparse*;
        orthogonal basis only).

        Parameters
        ----------
        n_eig : Positive integer, default 10
            Number of eigenpairs.
        sigma : Number, default 0
            Energy around which they are searched.
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        '''
        error_handling.orthogonal(self.overlap)
        System.get_eig_sparse(self, n_eig, sigma, eigenvec)

    def get_eig_window(
        self, e_min: float, e_max: float, eigenvec: bool = False, n_slice: int = 50,
    ) -> None:
        r'''
        Get all the eigenpairs in the window [e_min, e_max] (see
        *System.get_eig_window*). With a non-orthogonal basis, the slices are
        those of the generalized problem :math:`H\psi = ES\psi`: the inertia
        of :math:`H - \sigma S` counts its eigenvalues below :math:`\sigma`,
        and the eigenvectors are normalized as :math:`\psi^\dagger S\psi = 1`.

        Parameters
        ----------
        e_min, e_max : Real numbers
            The energy window.
        eigenvec : Boolean, default False
            Compute the eigenvectors too.
        n_slice : Positive integer, default 50
            Largest number of eigenvalues solved together.
        '''
        if self.overlap is None:
            return System.get_eig_window(self, e_min, e_max, eigenvec, n_slice)
        error_handling.empty_ham(self.ham)
        error_handling.energy_window((e_min, e_max), '(e_min, e_max)')
        error_handling.boolean(eigenvec, 'eigenvec')
        error_handling.positive_int(n_slice, 'n_slice')
        error_handling.hermitian(self.ham)
        self._window(e_min, e_max, eigenvec, n_slice, sparse.csc_matrix(self.overlap, dtype='c16'))

    def _region(self, re_window, im_window, eigenvec: bool, n_slice: int,
                overlap: sparse.csc_matrix | None = None) -> None:
        '''
        Private method. *System.get_eig_region* with the overlap of the basis.
        '''
        if self.overlap is not None:
            overlap = sparse.csc_matrix(self.overlap, dtype='c16')
        System._region(self, re_window, im_window, eigenvec, n_slice, overlap)

    def get_local_chern_marker(self, e_fermi: float = 0., area: float | None = None) -> NDArray[np.float64]:
        '''
        Get the local Chern marker (see *System.get_local_chern_marker*),
        summed over the orbitals and spin of each site (orthogonal basis only).

        Parameters
        ----------
        e_fermi : Real number, default 0
        area : Positive real number, default None

        Returns
        -------
        marker : Real ndarray, shape (sites,)
        '''
        error_handling.orthogonal(self.overlap)
        return System.get_local_chern_marker(self, e_fermi, area)

    def get_bott_index(self, e_fermi: float = 0.) -> float:
        '''
        Get the Bott index of a torus (see *System.get_bott_index*), the
        orbitals and spin of a site sharing its position (orthogonal basis only).

        Parameters
        ----------
        e_fermi : Real number, default 0

        Returns
        -------
        bott : Real number, close to an integer
        '''
        error_handling.orthogonal(self.overlap)
        return System.get_bott_index(self, e_fermi)
