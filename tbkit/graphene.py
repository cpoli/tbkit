r"""
Graphene flakes and strained graphene.

**GrapheneLattice** and **GrapheneSystem** extend **Lattice** and **System**.
The distance between neighbouring sites is 1.
"""
from __future__ import annotations

from tbkit.lattice import *
from tbkit.plot import *
from tbkit.system import *
from math import sqrt
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

PI = np.pi
ATOL = 1e-3
DX = 0.5 * sqrt(3)
DY = 0.5

 
#################################
# CLASS GRAPHENE
#################################

       
class GrapheneLattice(Lattice):
    r'''
    Honeycomb lattice of graphene, with flake shapes.

    Two sublattices, 'a' at :math:`(0, 0)` and 'b' at
    :math:`(\sqrt3/2, 1/2)`, and primitive vectors
    :math:`\mathbf{a}_1 = (\sqrt3, 0)` and
    :math:`\mathbf{a}_2 = (\sqrt3/2, 3/2)`, so the nearest-neighbour
    distance is 1. It is a :class:`Lattice` with methods that cut flakes
    of the usual shapes: *triangle_zigzag*, *hexagon_zigzag*,
    *triangle_armchair*, *hexagon_armchair*, *square* and *circle*.

    *butterfly* and *betas* are empty here; *GrapheneSystem.get_butterfly*
    fills the ones of the system.

    Examples
    --------
    Example usage::

        from tbkit.graphene import GrapheneLattice, GrapheneSystem

        lat = GrapheneLattice()
        lat.hexagon_zigzag(n=4)
        sys = GrapheneSystem(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
    '''

    def __init__(self) -> None:
        unit_cell = [{'tag': 'a', 'r0': (0, 0)},
                          {'tag': 'b', 'r0': (DX, DY)}]
        prim_vec = [(2*DX, 0.), (DX, 1.5)]
        Lattice.__init__(self, unit_cell=unit_cell, prim_vec=prim_vec)
        self.butterfly = np.array([])
        self.betas = np.array([])

    def triangle_zigzag(self, n: int) -> None:
        '''
        Triangular flake with zigzag terminations.

        Parameters
        ----------
        n : Int
            Number of plaquettes along the edges.
        '''
        error_handling.positive_int(n, 'n')
        self.get_lattice(n1=n+2, n2=n+2)
        self.boundary_line(cx=-sqrt(3), cy=-1, co=-3*n+2)

    def hexagon_zigzag(self, n: int) -> None:
        '''
        Hexagonal flake with zigzag terminations.

        Parameters
        ----------
        n : Int
            Number of plaquettes along the edges.
        '''
        error_handling.positive_int(n, 'n')
        self.get_lattice(n1=2*n, n2=2*n)
        self.boundary_line(cx=sqrt(3), cy=1, co=3*(n-1))
        self.boundary_line(cx=-sqrt(3), cy=-1, co=-9*n+2.5)

    def triangle_armchair(self, n: int) -> None:
        '''
        Triangular flake with armchair terminations.

        Parameters
        ----------
        n : Int
            Number of plaquettes along the edges.
        '''
        error_handling.positive_int(n, 'n')
        self.get_lattice(n1=2*n, n2=2*n)
        self.boundary_line(cx=1, cy=0, co=sqrt(3)/2*(2*n-1)-0.1)
        self.boundary_line(cx=-1/sqrt(3), cy=1, co=-n-0.1)
        self.boundary_line(cx=-1/sqrt(3), cy=-1, co=-4*n+0.1)

    def hexagon_armchair(self, n: int) -> None:
        '''
        Hexagonal flake with armchair terminations.

        Parameters
        ----------
        n : Int
            Number of plaquettes along each edge.
        '''
        error_handling.positive_int(n, 'n')
        nn = 3 * n - 2
        self.get_lattice(n1=2*nn, n2=2*nn)
        self.boundary_line(cx=1, cy=0, co=sqrt(3)/2* (2*nn-1)-.1)
        self.boundary_line(cx=-1/sqrt(3), cy=1, co=-nn -.1)
        self.boundary_line(cx=-1/sqrt(3), cy=-1, co=-4*nn +1-.1)
        self.coor['x'] -= self.coor['x'].min()
        self.boundary_line(cx=-1, cy=0, co=-DX * 2*nn-0.1)
        self.boundary_line(cx=1/sqrt(3), cy=1, co=3*n -3.)
        self.boundary_line(cx=1/sqrt(3), cy=-1, co=-6*n+4)

    def square(self, n: int) -> None:
        '''
        Square flake, with zigzag edges along x and armchair edges along y.

        Parameters
        ----------
        n : Int
            Number of plaquettes along x.
        '''
        error_handling.positive_int(n, 'n')
        n2 = int(1.5*DX*n)
        self.get_lattice(n1=2*n, n2=n2)
        self.boundary_line(cx=1, cy=0, co=DX*(2*n-2)+0.1)
        self.boundary_line(cx=-1, cy=0, co=-DX*(4*n)+0.5)

    def circle(self, n: int) -> None:
        '''
        Circular flake, centred at the origin. Dangling sites are removed.

        Parameters
        ----------
        n : Int
            Number of plaquettes along the diameter.
        '''
        error_handling.positive_int(n, 'n')
        self.get_lattice(n1=2*n, n2=2*n)
        self.sites = len(self.coor)
        self.center()
        if n % 2 == 0:
            self.shift_x(shift=-DX)
        self.ellipse_in(rx=DX*(n+1), ry=DX*(n+1), x0=0., y0=0.)
        self.remove_dangling()
        
class GrapheneSystem(System):
    r'''
    Graphene :class:`System`, with triaxial strain.

    Adds to *System* the nearest-neighbour hoppings of a linear triaxial
    strain (*set_hop_linear_strain*), which acts as a uniform
    pseudo-magnetic field, the range of strains that keeps every hopping
    positive (*get_beta_lims*), and the spectrum as a function of the strain
    (*get_butterfly*).

    Parameters
    ----------
    lat : Lattice, usually a :class:`GrapheneLattice` flake

    Examples
    --------
    Example usage::

        from tbkit.graphene import GrapheneLattice, GrapheneSystem

        lat = GrapheneLattice()
        lat.hexagon_zigzag(n=10)
        lat.center()
        sys = GrapheneSystem(lat)
        sys.set_hop_linear_strain(t=1., beta=0.1)
        sys.get_ham()
    '''

    def __init__(self, lat: Lattice) -> None:
        System.__init__(self, lat)

    def _strain_projection(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        r'''
        Private method.

        Get, for every nearest-neighbor bond, the projection

        .. math::

            s_{ij} = \hat{\boldsymbol\delta}_{ij}\cdot\mathbf{r}_{ij}

        of its midpoint :math:`\mathbf{r}_{ij}` on its direction
        :math:`\hat{\boldsymbol\delta}_{ij}`, oriented from its 'b' site to
        its 'a' site (the same orientation for all three bond families), so
        that the strained hopping is :math:`t_{ij} = t(1 + \tfrac14\beta s_{ij})`.

        Returns
        -------
        i, j : Integer ndarrays
            Bond end points, oriented as in
            *System.get_bonds*.
        ang : Real ndarray
            Bond angles (from *i* to *j*), in degrees,
            in [0, 180).
        s : Real ndarray
            The projections above.

        Only the nearest-neighbour bonds are needed, so they are taken from
        the k-d tree search of *System._sparse_distances* at every size
        rather than from the table of all pairwise distances.
        '''
        error_handling.sites(self.lat.sites)
        self._sparse_distances(1)
        i, j, ang = self.get_bonds(1)
        # direction from the 'b' end to the 'a' end of each bond
        ang_ba = np.where(self.lat.coor['tag'][i] == 'a', ang - 180., ang)
        x_center = .5 * (self.lat.coor['x'][i] + self.lat.coor['x'][j])
        y_center = .5 * (self.lat.coor['y'][i] + self.lat.coor['y'][j])
        s = (np.cos(PI / 180 * ang_ba) * x_center + np.sin(PI / 180 * ang_ba) * y_center)
        return i, j, ang, s

    def set_hop_linear_strain(self, t: complex, beta: float) -> None:
        r'''
        Set nearest-neighbor hoppings according to a linear triaxial strain:

        .. math::

            t_{ij} = t\left(1 + \tfrac14\beta\,
                     \hat{\boldsymbol\delta}_{ij}\cdot\mathbf{r}_{ij}\right)

        with :math:`\hat{\boldsymbol\delta}_{ij}` the bond direction (from its
        'b' site to its 'a' site) and
        :math:`\mathbf{r}_{ij}` its midpoint. The strain is measured from the
        coordinate origin, so centre the flake on it (see *lattice.center*)
        before calling this.

        Parameters
        ----------
        t : Complex number
            Hopping without strain.
        beta : Real number
            Strength of the strain. *get_beta_lims* gives the range that keeps
            every hopping positive.
        '''
        error_handling.number(t, 't')
        error_handling.real_number(beta, 'beta')
        self._set_strain(self._strain_projection(), t, beta)

    def _set_strain(self, bonds: tuple[NDArray, NDArray, NDArray, NDArray], t: complex, beta: float) -> None:
        '''
        Private method. *set_hop_linear_strain* for the bonds of
        *_strain_projection*, so that several strains reuse them.
        '''
        i, j, ang, s = bonds
        self.clear_hopping()
        self.hop = np.zeros(len(i), dtype=HOP_DTYPE)
        self.hop['n'] = 1
        self.hop['i'] = i
        self.hop['j'] = j
        self.hop['ang'] = ang
        self.hop['tag'] = npc.add(self.lat.coor['tag'][i], self.lat.coor['tag'][j])
        self.hop['t'] = t * (1. + 0.25 * beta * s)

    def get_butterfly(self, t: complex, N: int) -> None:
        r'''
        Get the spectrum as a function of the strain *beta* (see
        *set_hop_linear_strain*), stored in *sys.butterfly*, shape
        (N, sites), with the strain values in *sys.betas*. The hoppings and
        Hamiltonian are left at the last strain.

        The Hamiltonian is linear in the strain,
        :math:`H(\beta) = H(0) + \beta\,[H(1) - H(0)]`, so it is built only
        twice. Without onsite terms it is chiral,
        :math:`H = \begin{pmatrix}0 & B\\ B^\dagger & 0\end{pmatrix}` on the
        sublattices 'a' and 'b', and its spectrum is :math:`\pm` the singular
        values of the half-size block :math:`B`, plus
        :math:`|N_a - N_b|` zero modes.

        Parameters
        ----------
        t : Complex number
            Hopping without strain.
        N : Positive integer
            Number of strain values between the
            minimal and maximal strains given by *get_beta_lims*.
        '''
        error_handling.number(t, 't')
        error_handling.positive_int(N, 'N')
        bonds = self._strain_projection()
        beta_lims = _beta_lims(bonds[3])
        self.betas = np.linspace(beta_lims[0], beta_lims[1], N)
        self._set_strain(bonds, t, 0.)
        self.get_ham()
        ham0 = self.ham.tocsr(copy=True)
        self._set_strain(bonds, t, 1.)
        self.get_ham()
        self.butterfly = _strain_spectra(ham0, (self.ham - ham0).tocsr(), self.betas,
                                         self.lat.coor['tag'] == 'a',
                                         np.column_stack([self.lat.coor['x'], self.lat.coor['y']]))
        self._set_strain(bonds, t, self.betas[-1])
        self.get_ham()

    def get_beta_lims(self) -> NDArray[np.float64]:
        r'''
        Get the extremal strain values keeping every hopping positive.

        Under *set_hop_linear_strain* a bond's amplitude is
        :math:`t(1+\tfrac14\beta s_{ij})`, so it stays positive for every bond
        iff :math:`-4/\max_{ij} s_{ij} < \beta < -4/\min_{ij} s_{ij}`.

        Returns
        -------
        beta_lims : Real ndarray of length 2, ``[beta_min, beta_max]`` (ascending)
            A bound is infinite if the corresponding
            :math:`s_{ij}` never takes that sign.
        '''
        return _beta_lims(self._strain_projection()[3])


def _beta_lims(s: NDArray[np.float64]) -> NDArray[np.float64]:
    '''
    Private function. *GrapheneSystem.get_beta_lims* for the projections *s*.
    '''
    eps = 1e-6
    s_min, s_max = s.min(), s.max()
    beta_min = -4. / s_max + eps if s_max > 0 else -np.inf
    beta_max = -4. / s_min - eps if s_min < 0 else np.inf
    return np.array([beta_min, beta_max])


def _strain_spectra(
    ham0: sparse.csr_matrix, dham: sparse.csr_matrix, betas: NDArray[np.float64], sub_a: NDArray[np.bool_],
    xy: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r'''
    Private function. Ascending eigenvalues of :math:`H_0 + \beta\,\Delta H`
    for every *beta*, shape (len(betas), sites).

    With the site coordinates *xy*, the point operations about the origin
    that keep both matrices (*_point_operations*) block-diagonalize them
    (*_symmetry_blocks*), and blocks with the same spectrum (rows of one
    irreducible representation) are diagonalized once. A triaxially strained
    flake centred on the origin keeps :math:`C_{3v}`, which cuts the work
    about 20 times in flops. When no hopping or onsite term stays within the
    sublattice *sub_a* or its complement, a block's eigenvalues are
    :math:`\pm` the singular values of its 'a'-'b' part, plus zero modes for
    its unbalanced sublattices; else they come from the whole block. An
    operation that swaps the sublattices and reverses the strain maps
    *beta* onto *-beta*, so the spectrum at -beta is reused. Real
    matrices are diagonalized as such.
    '''
    sub_b = ~sub_a
    chiral = not any(m[sub][:, sub].count_nonzero() for m in (ham0, dham) for sub in (sub_a, sub_b))
    if not (np.any(ham0.data.imag) or np.any(dham.data.imag)):
        ham0, dham = ham0.real, dham.real
    n = len(sub_a)
    ops = [] if xy is None else _point_operations(xy)
    perms = [p for p in ops if np.all(sub_a[p] == sub_a)
             and all(_unchanged(m, m, p) for m in (ham0, dham))] or [np.arange(n)]
    # an operation swapping the sublattices with H0 -> H0, dH -> -dH maps the strain beta to -beta
    flip = any(np.all(sub_a[p] != sub_a) and _unchanged(ham0, ham0, p) and _unchanged(dham, -dham, p)
               for p in ops)
    clusters, q, site = _symmetry_blocks(perms, n)
    blocks = []
    for cols in clusters:
        cols_a, cols_b = cols[sub_a[site[cols]]], cols[sub_b[site[cols]]]
        ql, qr = (q[:, cols_a], q[:, cols_b]) if chiral else (q[:, cols], q[:, cols])
        blocks.append(((ql.T @ ham0 @ qr).toarray(), (ql.T @ dham @ qr).toarray(), len(cols_a), len(cols_b)))

    def spectrum(block: tuple[NDArray, NDArray, int, int], beta: float) -> NDArray[np.float64]:
        h0, dh, n_a, n_b = block
        if not chiral:
            return LA.eigvalsh(h0 + beta * dh, check_finite=False)
        sv = LA.svdvals(h0 + beta * dh, check_finite=False) if n_a and n_b else np.zeros(0)
        return np.concatenate([-sv, np.zeros(abs(n_a - n_b)), sv])

    first = [spectrum(b, betas[0]) for b in blocks]
    copies = _equivalent_blocks(perms, q, clusters, first)
    keep = [c for c in range(len(blocks)) if copies[c]]
    spectra = np.empty((len(betas), n))
    for k, beta in enumerate(betas):
        mirror = np.flatnonzero(np.abs(betas[:k] + beta) <= 1e-14 * np.abs(betas).max())
        if flip and mirror.size:
            spectra[k] = spectra[mirror[0]]
            continue
        spectra[k] = np.sort(np.concatenate([np.tile(first[c] if k == 0 else spectrum(blocks[c], beta), copies[c])
                                             for c in keep]))
    return spectra


def _point_operations(xy: NDArray[np.float64]) -> list[NDArray[np.int64]]:
    '''
    Private function. Site permutations *p* (site *i* goes to *p[i]*) of
    those of the twelve point operations of the honeycomb about the origin
    (rotations by multiples of 60 degrees and the mirrors through it) that
    map the sites at *xy* onto themselves.
    '''
    tree = cKDTree(xy)
    perms = []
    for k in range(6):
        c, s = np.cos(PI / 3 * k), np.sin(PI / 3 * k)
        for rot in (np.array([[c, -s], [s, c]]), np.array([[c, s], [s, -c]])):
            dist, p = tree.query(xy @ rot.T)
            if dist.max() <= ATOL and np.unique(p).size == len(xy):
                perms.append(p)
    return perms


def _unchanged(m: sparse.csr_matrix, target: sparse.csr_matrix, p: NDArray[np.int64]) -> bool:
    r'''
    Private function. Whether the site permutation *p* takes *m* to
    *target* (:math:`P m P^T`, with :math:`P e_i = e_{p_i}`), to 1e-12 of
    the largest entry of *m*.
    '''
    inv = np.argsort(p)
    diff = abs(m[inv][:, inv] - target)
    return diff.nnz == 0 or diff.max() <= 1e-12 * abs(m).max()


def _symmetry_blocks(
    perms: list[NDArray[np.int64]], n: int,
) -> tuple[list[NDArray[np.int64]], sparse.csc_matrix, NDArray[np.int64]]:
    r'''
    Private function. Orthonormal real basis *q* (sparse, n x n, one column
    per basis vector) in which every matrix commuting with the site
    permutations *perms* is block-diagonal, the columns of each block, and
    a site on which each basis vector lives.

    The basis vectors are the eigenvectors of a random symmetric element
    :math:`X = \sum_g c_g (P_g + P_g^T)` of the group algebra. A matrix
    commuting with the group commutes with :math:`X`, so it keeps each
    eigenspace of :math:`X`, and these are the blocks. :math:`X` only
    connects sites of one orbit (at most 12 sites), so it is diagonalized
    orbit by orbit, every orbit of one size in one batch, and each basis
    vector lives on one orbit, hence on one sublattice.
    '''
    coef = np.random.default_rng(0).uniform(1., 2., len(perms))
    rows = np.tile(np.arange(n), len(perms))
    graph = sparse.csr_matrix((np.ones(rows.size), (rows, np.concatenate(perms))), shape=(n, n))
    label = connected_components(graph, directed=False)[1]
    order = np.argsort(label, kind='stable')
    size = np.bincount(label)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n) - start[label[order]]
    vals, vecs, sites = [], [], []
    for sz in np.unique(size):
        members = order[start[size == sz][:, None] + np.arange(sz)]
        x = np.zeros((len(members), sz, sz))
        orbit = np.repeat(np.arange(len(members)), sz)
        here = np.tile(np.arange(sz), len(members))
        for c, p in zip(coef, perms):
            there = pos[p[members.ravel()]]
            np.add.at(x, (orbit, here, there), c)
            np.add.at(x, (orbit, there, here), c)
        w, v = np.linalg.eigh(x)
        vals.append(w.ravel())
        vecs.append(v.transpose(0, 2, 1).reshape(-1, sz))
        sites.append(np.repeat(members, sz, axis=0))
    # columns sorted by eigenvalue of X, split where it changes
    lam = np.concatenate(vals)
    order = np.argsort(lam, kind='stable')
    cuts = np.flatnonzero(np.diff(lam[order]) > 1e-8 * coef.sum()) + 1
    col = np.empty(n, dtype=int)
    col[order] = np.arange(n)
    support = np.concatenate([np.full(len(v), v.shape[1]) for v in vecs])
    q = sparse.csc_matrix((np.concatenate([v.ravel() for v in vecs]),
                           (np.concatenate([s.ravel() for s in sites]), np.repeat(col, support))),
                          shape=(n, n))
    site = np.empty(n, dtype=int)
    site[col] = np.concatenate([s[:, 0] for s in sites])
    return np.split(np.arange(n), cuts), q, site


def _equivalent_blocks(
    perms: list[NDArray[np.int64]], q: sparse.csc_matrix, clusters: list[NDArray[np.int64]],
    first: list[NDArray[np.float64]],
) -> list[int]:
    r'''
    Private function. For every block of *_symmetry_blocks*, the number of
    blocks it stands for: blocks that are rows of one irreducible
    representation have the same spectrum, so the first counts them all and
    the others count 0.

    Two blocks are taken as rows of one representation when a random
    element :math:`R = \sum_g r_g P_g` of the group algebra connects them
    (:math:`Q_j^T R\, Q_i \neq 0`, which it does only between copies of one
    representation) and their spectra *first* at the first strain agree.
    '''
    n = q.shape[0]
    coef = np.random.default_rng(1).uniform(1., 2., len(perms))
    r = sparse.csr_matrix((np.repeat(coef, n), (np.concatenate(perms), np.tile(np.arange(n), len(perms)))),
                          shape=(n, n))
    scale = max(max((abs(f).max() for f in first if f.size), default=0.), 1.)
    copies = [1] * len(clusters)
    for j in range(len(clusters)):
        for i in range(j):
            if (copies[i] and len(clusters[i]) == len(clusters[j]) and first[i].shape == first[j].shape
                    and np.abs(first[i] - first[j]).max() <= 1e-10 * scale
                    and abs(q[:, clusters[j]].T @ r @ q[:, clusters[i]]).max() > 1e-6):
                copies[i] += 1
                copies[j] = 0
                break
    return copies


# Backward-compatible camelCase aliases (pre-0.2 API).
grapheneLat = GrapheneLattice
grapheneSys = GrapheneSystem
