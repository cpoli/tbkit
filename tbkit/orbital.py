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

from functools import partial
from typing import Callable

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
        self.overlap_blocks: dict = {}  # name -> list of (i, j, matrix)
        self.onsite_blocks: dict = {}  # name -> {site: matrix}
        self.overlap = None
        self._index()

    # ------------------------------------------------------------------
    # indexing
    # ------------------------------------------------------------------

    def _index(self) -> None:
        '''
        Private method. Rows of every site, orbital and spin.
        '''
        tags = self.lat.coor['tag']
        self.norb_site = np.array([len(self.orbitals[t]) * self.ns for t in tags], dtype=int)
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
                          make: Callable[[str, str, NDArray], NDArray]) -> list:
        '''
        Private method. Bond blocks [(i, j, matrix), ...] in the order of the
        bonds, *make(tag_i, tag_j, idx)* giving the stacked matrices of the
        bonds *idx* between sites of those tags.
        '''
        tags = self.lat.coor['tag']
        uni, code = np.unique(tags, return_inverse=True)
        key = code[i] * len(uni) + code[j]
        mats: list = [None] * len(i)
        for k in np.unique(key).tolist():
            idx = np.flatnonzero(key == k)
            for b, mat in zip(idx.tolist(), make(uni[k // len(uni)], uni[k % len(uni)], idx)):
                mats[b] = mat
        return list(zip(i.tolist(), j.tolist(), mats))

    def _site_blocks(self, make: Callable[[str], NDArray], tags: list[str] | None = None) -> dict:
        '''
        Private method. Onsite blocks {site: matrix} of the sites of *tags*
        (default every tag), one matrix *make(tag)* per tag.
        '''
        site_tags = self.lat.coor['tag'].tolist()
        per_tag = {t: make(t) for t in self.orbitals if tags is None or t in tags}
        return {i: per_tag[t] for i, t in enumerate(site_tags) if t in per_tag}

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
        params
            Dictionary of bond integrals (e.g. ``{'pp_sigma': 5.04,
            'pp_pi': -3.03}``), or dictionary {tag pair: bond integrals} (e.g.
            ``{'ab': {...}, 'ba': {...}}``, for bonds from an 'a' to a 'b' site;
            with longer tags, pairs as keys: ``{('Mo', 'S'): {...}, ...}``).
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

    def set_hopping_block(self, dict_block: dict[tuple[int, int], NDArray]) -> None:
        r'''
        Set hopping blocks by hand, added to the others: key: site pair
        :math:`(i, j)`, val: matrix of shape (rows of i, rows of j) --
        orbitals, then spin, as *row* orders them. Their Hermitian conjugates
        are added.

        Parameters
        ----------
        dict_block : Dictionary
        '''
        error_handling.set_hopping_def(None, {k: 0. for k in dict_block}, self.lat.sites, 'dict_block')
        self._index()
        blocks = self.blocks.setdefault(('manual', 0), [])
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
        if self.hop.size:
            System.set_peierls_phase(self, phase)
        x, y = self.lat.coor['x'], self.lat.coor['y']
        for key, blocks in self.blocks.items():
            if not blocks:
                continue
            a = np.array([blk[0] for blk in blocks], int)
            b = np.array([blk[1] for blk in blocks], int)
            # the end of the short bond (outside the sample if it wraps around)
            d = self._bond_vectors(a, b)
            factor = np.exp(1j * np.asarray(phase(x[a], y[a], x[a] + d[:, 0], y[a] + d[:, 1])))
            self.blocks[key] = [(p, q, mat * f) for (p, q, mat), f in zip(blocks, factor.tolist())]

    # ------------------------------------------------------------------
    # Hamiltonian and eigenstates
    # ------------------------------------------------------------------

    def _triplets(self, blocks: list) -> list[tuple[NDArray, NDArray, NDArray]]:
        '''
        Private method. (rows, columns, values) of bond blocks, one triplet
        per block shape.
        '''
        by_shape: dict = {}
        for blk in blocks:
            by_shape.setdefault(blk[2].shape, []).append(blk)
        out = []
        for (p, q), group in by_shape.items():
            m = len(group)
            a = np.fromiter((g[0] for g in group), int, m)
            b = np.fromiter((g[1] for g in group), int, m)
            rr = self.offset[a][:, None, None] + np.arange(p)[None, :, None]
            cc = self.offset[b][:, None, None] + np.arange(q)[None, None, :]
            out.append((np.broadcast_to(rr, (m, p, q)).ravel(), np.broadcast_to(cc, (m, p, q)).ravel(),
                            np.array([g[2] for g in group], dtype='c16').ravel()))
        return out

    @staticmethod
    def _csr(triplets: list, n: int) -> sparse.csr_matrix:
        '''
        Private method. Sparse matrix of (rows, columns, values) triplets,
        duplicates summed in their order.
        '''
        if not triplets:
            return sparse.csr_matrix((n, n), dtype='c16')
        rows, cols, vals = (np.concatenate(x) for x in zip(*triplets))
        return sparse.csr_matrix((vals.astype('c16'), (rows, cols)), shape=(n, n))

    def _assemble(self, blocks: list, n: int) -> sparse.csr_matrix:
        '''
        Private method. Sparse matrix of bond blocks, upper part only.
        '''
        return self._csr(self._triplets(blocks), n)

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
        error_handling.orbital_terms(self.hop, self.blocks)
        self._index()
        n = self.n_rows
        # one triangle (scalar hoppings and bond blocks) plus its conjugate
        # transpose: exactly Hermitian
        upper = self._triplets([blk for blocks in self.blocks.values() for blk in blocks])
        full = []
        if self.hop.size:
            error_handling.hop_sites(self.hop, self.lat.sites)
            names = sorted({o for orbs in self.orbitals.values() for o in orbs})
            index = {o: np.full(self.lat.sites, -1) for o in names}
            for tag, orbs in self.orbitals.items():
                sel = self.lat.coor['tag'] == tag
                for k, o in enumerate(orbs):
                    index[o][sel] = self.offset[sel] + k * self.ns
            hi, hj = self.hop['i'].astype(int), self.hop['j'].astype(int)
            t = self._hop_t(params)
            scalar = []
            for o in names:
                keep = (index[o][hi] >= 0) & (index[o][hj] >= 0)
                for s in range(self.ns):
                    scalar.append((index[o][hi[keep]] + s, index[o][hj[keep]] + s, t[keep]))
            if np.all(self.hop['ang'] >= 0) or np.all(self.hop['ang'] < 0):
                upper = scalar + upper
            else:
                full = scalar
        tri = self._csr(upper, n)
        ham = tri + tri.conj().T
        if full:
            ham = ham + self._csr(full, n)
        diag = np.zeros(n, 'c16')
        if self.onsite.size == self.lat.sites:
            diag += self.onsite[self.orb_site]
        for tag, energies in self.onsite_orb.items():
            first = self.offset[self.lat.coor['tag'] == tag]
            for o, e in energies.items():
                k = self.orbitals[tag].index(o)
                for s in range(self.ns):
                    diag[first + k * self.ns + s] += e
        onsite = [(np.arange(n), np.arange(n), diag)]
        for blocks in self.onsite_blocks.values():
            onsite += self._triplets([(i, i, mat) for i, mat in blocks.items()])
        self.ham = sparse.csr_matrix(ham + self._csr(onsite, n))
        self.overlap = None
        overlap = [blk for blocks in self.overlap_blocks.values() for blk in blocks]
        if overlap:
            o = self._assemble(overlap, n)
            self.overlap = sparse.csr_matrix(sparse.identity(n, dtype='c16') + o + o.conj().T)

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
        '''
        error_handling.orthogonal(self.overlap)
        System.get_eig_sparse(self, n_eig, sigma, eigenvec)

    def get_eig_window(
        self, e_min: float, e_max: float, eigenvec: bool = False, n_slice: int = 50,
    ) -> None:
        '''
        Get all the eigenpairs in the window [e_min, e_max] (see
        *System.get_eig_window*; orthogonal basis only).
        '''
        error_handling.orthogonal(self.overlap)
        System.get_eig_window(self, e_min, e_max, eigenvec, n_slice)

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
