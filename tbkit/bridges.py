r'''
Bridges between the two pipelines of tbkit: the real-space *System* (a
finite lattice, its sparse Hamiltonian) and the reciprocal-space *KSpace*
(the Bloch Hamiltonian :math:`H(\mathbf{k})` of the infinite lattice).

* *kspace_from_system* reads the Bloch model off a translation-invariant
  *System* built the real-space way (*get_lattice*, *set_hopping* by
  neighbour order, *set_onsite*, ...).
* *finite_model* and *finite_system* cut a finite sample (open boundaries,
  or a torus) out of a *KSpace* model: its sparse Hamiltonian with the site
  positions, or a ready-to-use *System* (*OrbitalSystem* with spin).

Both use the convention of *KSpace.finite_ham*: the hopping
:math:`t_{ij}(\mathbf{R}) = \langle i,\mathbf{0}|H|j,\mathbf{R}\rangle`
joins orbital *i* of every cell to orbital *j* of the cell :math:`\mathbf{R}`
further. So, for the same model, the spectrum of a System on an
:math:`N_1\times N_2` torus is the set of KSpace bands on the
:math:`N_1\times N_2` Brillouin-zone mesh.
'''
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp

import tbkit.error_handling as error_handling
import tbkit.neighbours as neighbours
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice
from tbkit.orbital import OrbitalSystem, _BondBlocks, _SiteBlocks
from tbkit.system import System, HOP_DTYPE, ATOL, _upper


def _coords(lat: Lattice) -> NDArray[np.float64]:
    '''
    Private function. Site coordinates of a finite lattice, shape (sites, space_dim).
    '''
    return np.stack([lat.coor[f] for f in ('x', 'y', 'z')[:lat.space_dim]], axis=1)


def cell_orbitals(lat: Lattice) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r'''
    Get, for every site of a finite lattice (*lat.coor*), the unit-cell
    orbital it is a copy of and its cell: site *s* sits at
    :math:`\boldsymbol\tau_{o_s} + \sum_k n_{s,k}\mathbf{a}_k`, with the tag
    of orbital :math:`o_s` (within ``ATOL``).

    Parameters
    ----------
    lat : **Lattice** instance
        The lattice, after *get_lattice* (sites may have been removed, but not
        moved).

    Returns
    -------
    cells : Integer ndarray, shape (sites, dim)
        :math:`n_{s,k}`.
    orbitals : Integer ndarray, shape (sites,)
        :math:`o_s`.
    '''
    error_handling.lat(lat)
    error_handling.has_periods(lat.prim_vec)
    error_handling.empty_coor(lat.coor)
    a, tau, tags = neighbours._geometry(lat)
    pos = _coords(lat)
    pinv = np.linalg.pinv(a)
    frac = pos @ pinv
    site_tags = lat.coor['tag']
    count = np.zeros(lat.sites, int)
    orb = np.zeros(lat.sites, int)
    for o in range(len(tau)):
        err = np.rint(frac - tau[o] @ pinv) @ a
        err -= pos
        err += tau[o]
        match = (np.einsum('ij,ij->i', err, err) < ATOL ** 2) & (site_tags == tags[o])
        orb[match & (count == 0)] = o  # the first matching orbital
        count += match
    error_handling.lattice_sites(count)
    cells = np.rint(frac - (tau @ pinv)[orb]).astype(int)
    return cells, orb


def _bond_codes(
    oi: NDArray[np.integer], oj: NDArray[np.integer], R: NDArray[np.integer], norb: int, reach: NDArray[np.integer],
) -> NDArray[np.integer]:
    '''
    Private function. One integer per bond (*oi*, *oj*, *R*), ordered lexicographically
    like the keys: mixed radix *norb*, *norb*, then 2 *reach* + 1 per lattice vector.
    In int32 when every code fits (faster), else int64.
    '''
    radix = [2 * int(r) + 1 for r in reach]
    dtype = np.int32 if norb * norb * int(np.prod(radix, dtype=object)) < 2 ** 31 else np.int64
    code = np.multiply(oi, norb, dtype=dtype)  # a new array, then updated in place
    code += oj
    for k in range(R.shape[1]):
        code *= dtype(radix[k])
        code += R[:, k]
        code += dtype(reach[k])
    return code


def kspace_from_system(sys: System, periodic: bool | None = None, tol: float = 1e-9) -> KSpace:
    r'''
    Get the Bloch Hamiltonian of a periodic model defined the real-space
    way: every matrix element :math:`H_{ab}` of the finite *System* (built
    by *get_ham*) joins orbital :math:`o_a` of cell :math:`\mathbf{n}_a` to
    orbital :math:`o_b` of cell :math:`\mathbf{n}_b` (see *cell_orbitals*),
    i.e. is the hopping :math:`t_{o_ao_b}(\mathbf{n}_b-\mathbf{n}_a)` of the
    infinite lattice. Each such hopping must take the same value in every
    cell where it appears (bonds cut by the boundary are simply missing).
    The lattice must be large enough to hold every bond of the model.

    A System on a torus (*periodic*, e.g. from *finite_system*) has bonds
    that wrap around: their lattice vectors are then taken modulo the
    :math:`N_1\times N_2\times\dots` cells of *get_lattice*, as the shortest
    image (so the model's range must stay below half the torus).

    A Hermitian hopping matrix gives a Hermitian model (one representative
    per bond, *set_hopping* adding the conjugate); otherwise every matrix
    element is kept, with ``hermitian=False``. Onsite energies are taken
    orbital by orbital.

    Parameters
    ----------
    sys : **System** instance with its hoppings set (one orbital per site)
    periodic : Boolean
        Default value None: True if *sys* has
        periodic boundaries along some primitive vector (``System(lat,
        periodic=...)``, or *finite_system* with ``periodic=True``). The
        System is a torus of the *lat.n1* x *lat.n2* (x *lat.n3*) cells of
        *get_lattice*.
    tol : Positive real number, default 1e-9
        Largest allowed
        difference between equivalent matrix elements.

    Returns
    -------
    ks
        **KSpace** instance (spinless), on a new **Lattice**
        with the *unit_cell* and *prim_vec* of *sys.lat*.

    Examples
    --------
    Example usage::

        lat = lattices.honeycomb()
        lat.get_lattice(6, 6)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': -1.}, {'n': 2, 't': 0.1}])
        gra = kspace_from_system(sys)   # the Bloch model of the same graphene
    '''
    error_handling.sys(sys)
    error_handling.not_orbital_system(sys, OrbitalSystem)
    if periodic is None:
        periodic = any(sys.periodic)
    error_handling.boolean(periodic, 'periodic')
    error_handling.positive_real(tol, 'tol')
    sys.get_ham()
    cells, orb = cell_orbitals(sys.lat)
    cells, orb = cells.astype(np.int32), orb.astype(np.int32)
    # sys.ham is canonical CSR: its row indices come by repeating, not gathering, per-site data.
    counts = np.diff(sys.ham.indptr)
    cols, vals = sys.ham.indices, sys.ham.data.astype('c16', copy=False)
    R = np.empty((len(cols), cells.shape[1]), np.int32, order='F')  # column-major
    for k, c in enumerate(cells.T):
        np.subtract(c[cols], np.repeat(c, counts), out=R[:, k])
    if periodic:
        sizes = np.array((sys.lat.n1, sys.lat.n2, sys.lat.n3)[:R.shape[1]], dtype=np.int32)
        # Shortest image, in [-N/2, N/2): cell differences lie in (-N, N), so at most one
        # wrap, found by comparison (faster than a modulo).
        half = sizes // 2
        R = R - sizes * (R >= sizes - half) + sizes * (R < -half)
        error_handling.torus_range(R.min(axis=0, initial=0, keepdims=True), sizes)  # -N/2 is the least
    norb = int(orb.max(initial=0)) + 1
    reach = np.maximum(R.max(axis=0, initial=0), -R.min(axis=0, initial=0))
    code = _bond_codes(np.repeat(orb, counts), orb[cols], R, norb, reach)
    # Group the equal keys with one stable sort; on the small range of the codes it is a
    # radix sort, far faster than np.unique(keys, axis=0), with the same first occurrences.
    order = np.argsort(code.astype(np.min_scalar_type(int(code.max(initial=0)))), kind='stable')
    code_sorted = code[order]
    starts = np.flatnonzero(np.concatenate([[True], code_sorted[1:] != code_sorted[:-1]]))
    first, ucodes = order[starts], code_sorted[starts]
    rows = np.searchsorted(sys.ham.indptr, first, side='right') - 1
    uniq = np.column_stack([orb[rows], orb[cols[first]], R[first]]).astype(int)
    values = vals[first]
    diff = vals[order] - np.repeat(values, np.diff(np.append(starts, len(code))))
    error_handling.translation_invariant(float(np.sqrt((diff.real ** 2 + diff.imag ** 2).max())), tol)
    # Hermitian: every off-diagonal hopping t_ij(R) is the conjugate of t_ji(-R) (absent: 0).
    rev = _bond_codes(uniq[:, 1], uniq[:, 0], -uniq[:, 2:], norb, reach)
    pos = np.minimum(np.searchsorted(ucodes, rev), len(ucodes) - 1)
    t_rev = np.where(ucodes[pos] == rev, values[pos], 0.)
    onsite = (uniq[:, 0] == uniq[:, 1]) & ~uniq[:, 2:].any(axis=1)
    hermitian = bool(np.abs(values - t_rev.conj())[~onsite].max(initial=0.) <= tol)
    lat = Lattice(unit_cell=list(sys.lat.unit_cell), prim_vec=list(sys.lat.prim_vec))
    ks = KSpace(lat)
    list_hop = []
    for key, t in zip(uniq, values):
        i, j, cell = int(key[0]), int(key[1]), tuple(int(n) for n in key[2:])
        if i == j and not any(cell):
            ks.onsite[i] = t
            continue
        nonzero = [n for n in cell if n != 0]
        if hermitian and not ((nonzero and nonzero[0] > 0) or (not nonzero and i < j)):
            continue  # the conjugate of a kept representative
        list_hop.append({'i': i, 'j': j, 'R': cell, 't': complex(t)})
    ks.set_hopping(list_hop, hermitian=hermitian)
    return ks


def _finite_sites(ks: KSpace, n_cells: tuple[int, ...]) -> tuple[NDArray[np.float64], NDArray]:
    '''
    Private function. Positions and tags of the rows of *ks.finite_ham(n_cells)*.
    '''
    n_tot = int(np.prod(n_cells))
    cells = np.array(np.unravel_index(np.arange(n_tot), n_cells, order='F')).T
    a = np.array(ks.lat.prim_vec, dtype='f8')
    pos = (cells @ a)[:, None, :] + ks.orbital_positions()[None, :, :]
    tags = np.repeat(ks.tags, 2) if ks.spin else ks.tags
    return pos.reshape(n_tot * ks.norb, ks.space_dim), np.tile(tags, n_tot)


def finite_model(
    ks: KSpace, n_cells: int | tuple[int, ...], periodic: bool = False,
) -> tuple[sp.csr_matrix, NDArray[np.float64], NDArray]:
    r'''
    Get a finite sample of a *KSpace* model: its sparse Hamiltonian (that of
    *KSpace.finite_ham*, open or periodic boundaries), with the position
    and tag of every row. Spinful models are supported (the two spin
    components of a site share its position).

    Parameters
    ----------
    ks : **KSpace** instance
    n_cells : Positive integer, or tuple of *dim* positive integers
        Number of unit cells along each primitive vector.
    periodic : Boolean, default False
        Periodic boundaries (a torus).

    Returns
    -------
    ham : Complex CSR matrix, shape (N*norb, N*norb)
    positions : Real ndarray, shape (N*norb, space_dim)
        Row
        :math:`c\,\mathrm{norb}+o` sits at :math:`\boldsymbol\tau_o + \sum_k n_k\mathbf{a}_k`
        (cell *c* has :math:`c = n_1 + N_1 n_2 + N_1N_2 n_3`).
    tags : String ndarray, shape (N*norb,)
        Sublattice tags.
    '''
    error_handling.kspace(ks, KSpace)
    error_handling.nk(n_cells, ks.dim)
    error_handling.boolean(periodic, 'periodic')
    n_cells = (n_cells,) * ks.dim if isinstance(n_cells, int) else n_cells
    pos, tags = _finite_sites(ks, n_cells)
    return ks.finite_ham(n_cells, periodic=periodic, sparse=True), pos, tags


def _site_entries(ks: KSpace, entries: list) -> tuple[list, list]:
    r'''
    Private function. The entries of *KSpace._finite_entries* of a spinful
    model with one entry per pair of sites and lattice vector, the
    spin-independent part :math:`t_0` of its 2x2 matrix as amplitude, and the
    list of the remainders :math:`t - t_0 \sigma_0`.
    '''
    merged: dict = {}
    for r, c, i, j, R, R_cart, t in entries:
        key = (i // 2, j // 2, tuple(R))
        if key not in merged:
            merged[key] = (r // 2, c // 2, i // 2, j // 2, R, R_cart, np.zeros((2, 2), 'c16'))
        merged[key][6][i % 2, j % 2] += t
    sites, rest = [], []
    for *entry, mat in merged.values():
        t0 = np.trace(mat) / 2
        sites.append((*entry, t0))
        rest.append(mat - t0 * np.eye(2))
    return sites, rest


def _onsite_blocks(ks: KSpace, onsite: NDArray, n_tot: int, wrapped: NDArray) -> _SiteBlocks | None:
    '''
    Private function. The spin-dependent onsite terms of a spinful model on
    *n_tot* cells: the rest of the onsite matrices beyond *onsite*, plus the
    hoppings *wrapped* onto their own site (one 2x2 matrix per site of the cell).
    '''
    n = len(onsite)
    s = np.arange(n)
    mats = (np.diag(ks.onsite) + ks._onsite_offdiag).reshape(n, 2, n, 2)[s, :, s, :]
    mats = mats - onsite[:, None, None] * np.eye(2) + wrapped
    s = np.flatnonzero(mats.any((1, 2)))
    if not len(s):
        return None
    sites = (np.arange(n_tot)[:, None] * n + s).ravel()
    return _SiteBlocks([(np.arange(len(sites)), sites, sites, np.tile(mats[s], (n_tot, 1, 1)))])


def finite_system(ks: KSpace, n_cells: int | tuple[int, ...], periodic: bool = False) -> System:
    r'''
    Build a finite *System* out of a *KSpace* model: *lat.coor*
    holds the sites of :math:`N_1\times N_2\times\dots` unit cells (in the
    order of *finite_model*), and *sys.hop* / *sys.onsite* the model's
    hoppings and onsite energies, so that *sys.get_ham()* gives
    *ks.finite_ham(n_cells, periodic)*. Every real-space tool (*get_eig*,
    *get_ldos*, *Plot*, disorder, ...) then applies.

    In *sys.hop*, each bond is stored with the conventions of
    *System.set_hopping*: a Hermitian model keeps one orientation per bond
    (angle in [0, 180), *get_ham* adds the conjugate); a non-reciprocal
    one keeps both, the missing direction with a zero amplitude. 'n' is the
    neighbour order of the bond (0 for coinciding orbitals), 'tag' the
    sublattice pair. On a torus, a bond that wraps around keeps its short
    bond vector for its angle, and a hopping that wraps onto its own site
    is added to the onsite energy; the System has periodic boundaries
    (``sys.periodic``), so that further *set_hopping* calls, *Plot* and
    *get_bott_index* treat it as a torus.

    A spinful model gives an *OrbitalSystem* with ``spin=True`` and one
    orbital per site, whose rows run over the sites, then the spin (up,
    down), as in *ks.finite_ham*. *sys.hop* and *sys.onsite* hold the
    spin-independent part of the hoppings and onsite energies (a bond that
    only couples spins has a zero amplitude there), *sys.blocks* and
    *sys.onsite_blocks* the spin-dependent rest, under the name
    ``'model'``. The bond blocks of a non-reciprocal model are in
    *sys.directed_blocks* instead, one per direction.

    Parameters
    ----------
    ks : **KSpace** instance, spinless or spinful
    n_cells : Positive integer, or tuple of *dim* positive integers
    periodic : Boolean, default False
        Periodic boundaries (a torus).

    Returns
    -------
    sys : **System** instance (**OrbitalSystem** for a spinful model), with its hoppings set

    Examples
    --------
    Example usage::

        sys = finite_system(gra, (30, 30), periodic=True)
        sys.get_ham()
        sys.get_eig()   # = gra.mesh_bands((30, 30)), sorted

        sys = finite_system(models.kane_mele(1., 0.06, 0.05, 0.1), (20, 20))
        sys.set_zeeman((0., 0., 0.1))
        sys.get_ham()
    '''
    error_handling.kspace(ks, KSpace)
    error_handling.nk(n_cells, ks.dim)
    error_handling.boolean(periodic, 'periodic')
    n_cells = (n_cells,) * ks.dim if isinstance(n_cells, int) else n_cells
    pos, tags = _finite_sites(ks, n_cells)
    if ks.spin:
        pos, tags = pos[::2], tags[::2]
    lat = Lattice(unit_cell=list(ks.lat.unit_cell), prim_vec=list(ks.lat.prim_vec))
    coor = np.zeros(len(pos), dtype=lat.dtype)
    for axis, f in enumerate(('x', 'y', 'z')[:ks.space_dim]):
        coor[f] = pos[:, axis]
    coor['tag'] = tags
    lat.coor, lat.sites = coor, len(coor)
    lat.n1, lat.n2, lat.n3 = (tuple(n_cells) + (1, 1))[:3]
    sys = OrbitalSystem(lat, spin=True, periodic=periodic) if ks.spin else System(lat, periodic=periodic)
    _, n_tot, entries = ks._finite_entries(n_cells, periodic)
    tau, onsite = ks.orbital_positions(), ks.onsite
    rest = [np.zeros((2, 2))] * len(entries)
    if ks.spin:
        entries, rest = _site_entries(ks, entries)
        tau, onsite = tau[::2], (onsite[::2] + onsite[1::2]) / 2
    # all the bonds of an entry share their geometry: one row of `bonds` per entry
    own = np.zeros(len(onsite), 'c16')  # hoppings that wrap onto their own site
    own_rest = np.zeros((len(onsite), 2, 2), 'c16')
    used = []
    for e, (r, c, i, _, _, _, t) in enumerate(entries):
        if len(r) and r[0] == c[0]:
            own[i] += t
            own_rest[i] += rest[e]
        elif len(r):
            used.append(e)
    entries, rest = [entries[e] for e in used], [rest[e] for e in used]
    sys.onsite = np.tile(onsite + own, n_tot)
    d = np.array([R + tau[j] - tau[i] for _, _, i, j, _, R, _ in entries]).reshape(-1, ks.space_dim)
    length = np.linalg.norm(d, axis=1)
    zero = length <= ATOL
    ang = neighbours._bond_angles(d)
    along = _upper(ang)
    ang = np.where(zero, 0., np.maximum(np.where(along, ang, neighbours._bond_angles(-d)), 0.))
    bonds = np.zeros(len(entries), dtype=HOP_DTYPE)
    bonds['n'] = neighbours.shell_index(ks.lat, length)
    bonds['t'] = [e[6] for e in entries]
    bonds['tag'] = [str(tags[i]) + str(tags[j]) for _, _, i, j, *_ in entries]
    # (row of `bonds`, sites, sites, angles)
    forward: list[tuple] = []
    backward: list[tuple] = []
    for e, (r, c, *_) in enumerate(entries):
        first = r < c if zero[e] else np.full(len(r), along[e])
        if ks._nonreciprocal:
            forward.append((e, r, c, np.where(first, ang[e], ang[e] - 180.)))
            backward.append((e, c, r, np.where(first, ang[e] - 180., ang[e])))
        elif zero[e]:
            forward.append((e, r[first], c[first], ang[e]))
        elif along[e]:
            forward.append((e, r, c, ang[e]))
    pieces = forward + backward
    ends = [0] + np.cumsum([len(p[1]) for p in pieces], dtype=int).tolist()
    hop = np.empty(ends[-1], dtype=HOP_DTYPE)
    for k, (e, r, c, angle) in enumerate(pieces):
        part = hop[ends[k]:ends[k + 1]]
        part[:] = bonds[e]
        part['i'], part['j'], part['ang'] = r, c, angle
        if k >= len(forward):
            part['t'] = 0.
            part['tag'] = str(tags[entries[e][3]]) + str(tags[entries[e][2]])
    sys.hop = hop
    if isinstance(sys, OrbitalSystem):
        if any(np.any(rest[p[0]]) for p in forward):
            n = ends[len(forward)]
            mats = np.repeat(np.array([rest[p[0]] for p in forward]), [len(p[1]) for p in forward], axis=0)
            (sys.directed_blocks if ks._nonreciprocal else sys.blocks)['model'] = _BondBlocks(
                [(np.arange(n), hop['i'][:n].astype(int), hop['j'][:n].astype(int), mats)])
        onsite_blocks = _onsite_blocks(ks, onsite, n_tot, own_rest)
        if onsite_blocks is not None:
            sys.onsite_blocks['model'] = onsite_blocks
    return sys
