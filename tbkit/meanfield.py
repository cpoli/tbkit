r"""
The Hubbard model in the (collinear, unrestricted Hartree-Fock) mean-field
approximation:

.. math::

    H = \sum_{ij\sigma} t_{ij}c^\dagger_{i\sigma}c_{j\sigma}
        + U\sum_i n_{i\uparrow}n_{i\downarrow}
    \;\to\;
    \sum_\sigma\Big[\sum_{ij} t_{ij}c^\dagger_{i\sigma}c_{j\sigma}
        + U\sum_i\langle n_{i\bar\sigma}\rangle n_{i\sigma}\Big]
        - U\sum_i\langle n_{i\uparrow}\rangle\langle n_{i\downarrow}\rangle\, .

Each spin moves in the density of the other; the densities are iterated
(by optimal damping and Newton steps, or linear mixing) until
self-consistent. With :math:`U > 0` on a
bipartite lattice at half filling it reproduces Lieb's theorem (the total
moment :math:`S = ||A| - |B||/2`) and the edge magnetism of zigzag graphene.

*hubbard_mean_field* and *hubbard_mean_field_noncollinear* solve a finite
sample. *hartree_fock* solves a crystal, a **KSpace** on a k-mesh, with
onsite and extended interactions (*screened_coulomb*), and returns its
mean-field bands as a **KSpace**: spin- and charge-density waves (in an
enlarged cell, see *moire.supercell*), bond and loop-current orders.
*electron_lattice* also relaxes the atoms, whose displacements change the
hoppings: the Peierls distortion and its solitons.
"""
from __future__ import annotations

import copy

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.linalg as LA
import scipy.sparse.linalg as sla
from scipy.special import k0, xlogy

import tbkit.error_handling as error_handling
import tbkit.neighbours as neighbours
import tbkit.occupation as occupation
from tbkit.kspace import KSpace, _phases
from tbkit.lattice import Lattice
from tbkit.wannier import ANDERSON_DEPTH, _anderson


class MeanFieldResult():
    '''
    Self-consistent solution of *hubbard_mean_field*.

    Attributes
    ----------
    n_up : Real ndarray
        Spin-up density on every site.
    n_dn : Real ndarray
        Spin-down density on every site.
    magnetization : Real ndarray
        :math:`m_i = (n_{i\\uparrow} - n_{i\\downarrow})/2`.
    en_up : Real ndarray
        Spin-up mean-field energies.
    en_dn : Real ndarray
        Spin-down mean-field energies.
    e_fermi : Real number
        Fermi level.
    energy : Real number
        Mean-field ground-state (free, at T > 0) energy
        :math:`\\sum f E - U\\sum_i n_{i\\uparrow}n_{i\\downarrow}`.
    iterations : Integer
        Number of iterations.
    '''

    def __init__(self, n_up, n_dn, en_up, en_dn, e_fermi, energy, iterations) -> None:
        self.n_up, self.n_dn = n_up, n_dn
        self.magnetization = (n_up - n_dn) / 2
        self.en_up, self.en_dn = en_up, en_dn
        self.e_fermi = e_fermi
        self.energy = energy
        self.iterations = iterations

    @property
    def total_spin(self) -> float:
        r'''
        Total magnetization :math:`\sum_i m_i`, summed over the sites.

        Returns
        -------
        total_spin : Real number
        '''
        return float(np.sum(self.magnetization))


def _occupy(en_up, en_dn, n_electrons, temperature):
    '''
    Private function. Occupations of both spins sharing one Fermi level: at
    T = 0 the lowest levels, the electrons left for a degenerate level at
    the Fermi energy shared equally among its states (a fixed, arbitrary
    choice among them would make the iteration oscillate), else Fermi-Dirac.
    '''
    energies = np.concatenate([en_up, en_dn])
    if temperature == 0:
        n = int(round(n_electrons))
        order = np.sort(energies)
        f = np.zeros(len(energies))
        if n:
            e_f = order[n - 1]
            tol = 1e-8 * max(1., np.max(np.abs(energies)))
            below = energies < e_f - tol
            shell = np.abs(energies - e_f) <= tol
            f[below] = 1.
            f[shell] = (n - below.sum()) / shell.sum()
        mu = occupation.fermi_level(energies, n_electrons)
    else:
        mu = occupation.fermi_level(energies, n_electrons, temperature)
        f = occupation.fermi_dirac(energies, mu, temperature)
    return f[:len(en_up)], f[len(en_up):], mu


#: Newton steps below this change of the densities, on at most _NEWTON of them.
_SWITCH, _NEWTON = 1e-2, 512
#: Largest Newton step, in units of the change of the densities.
_TRUST = 100.
#: Size of the first kick off a saddle point (doubled at each), at most _KICKS.
_KICK, _KICKS = 0.05, 8
#: Dense stability matrices up to _DENSE densities; pair matrices up to _PAIRS entries.
_DENSE, _PAIRS = 128, 2 ** 18


def _response(en, vec, f, temperature, spin):
    r"""
    Private function. Static response of the states *vec* (columns, of
    energies *en*, occupations *f*, *spin* orbitals per site) to onsite
    potentials: ``chi(pot) -> drho``, both of shape (k, sites, spin, spin),
    for a stack of k potentials. Lindhard weights
    :math:`(f_a - f_b)/(E_a - E_b)`; at T = 0 only between occupied and
    empty states (the levels of a degenerate shell do not respond), at
    T > 0 between all, :math:`-f_a(1 - f_a)/T` for degenerate ones. Small
    problems use the matrix of the pair densities
    :math:`\psi_{ia}\psi^*_{jb}`, larger ones apply the potential to the
    states.
    """
    tol = 1e-8 * max(1., np.max(np.abs(en)))
    if temperature == 0:
        occ, emp = f > 0, f < 1
    else:
        occ = emp = np.ones(len(en), dtype=bool)
    de = en[occ, None] - en[None, emp]
    close = np.abs(de) <= tol
    weights = (f[occ, None] - f[None, emp]) / np.where(close, 1., de)
    weights[close] = 0.
    if temperature > 0:
        weights[close] = np.broadcast_to((-f * (1 - f) / temperature)[:, None], weights.shape)[close]
    else:
        weights *= 2
    sites = len(vec) // spin
    left, right = vec[:, occ].reshape(sites, spin, -1), vec[:, emp].reshape(sites, spin, -1)
    if weights.size * sites * spin ** 2 <= _PAIRS:
        pairs = (left[:, :, None, :, None] * right.conj()[:, None, :, None, :]).reshape(sites * spin ** 2, -1)
        weights = weights.ravel()[:, None]

        def chi(pot):
            flat = pot.reshape(len(pot), -1).T
            return (pairs @ (weights * (pairs.conj().T @ flat))).T.reshape(pot.shape)
        return chi
    left = left.reshape(sites * spin, -1)

    def chi(pot):
        mixed = left.conj().T @ (pot @ right).reshape(len(pot), sites * spin, -1)
        return (left @ (mixed * weights)).reshape(pot.shape[:-1] + (-1,)) @ right.conj().swapaxes(-1, -2)
    return chi


def _matrix(op, dim):
    """
    Private function. Matrix (transposed) of the linear map *op* of stacks
    of real vectors of length *dim*, applied to the unit vectors in chunks.
    """
    eye = np.eye(dim)
    return np.concatenate([op(eye[i:i + 64]) for i in range(0, dim, 64)])


def _lowest_mode(op, dim):
    """
    Private function. Lowest eigenvalue and eigenvector of the symmetric
    linear map *op* of real vectors of length *dim* (stacked along the
    first axis).
    """
    if dim <= _DENSE:
        mat = _matrix(op, dim)
        val, vec = np.linalg.eigh((mat + mat.T) / 2)
        return val[0], vec[:, 0]
    # shifted by its scale: the tolerance of ARPACK is relative to the eigenvalue,
    # out of reach for a lowest one at zero (often degenerate)
    v0 = np.random.default_rng(0).uniform(-1., 1., dim)
    shift = np.linalg.norm(op(v0[None])) / np.linalg.norm(v0)
    oper = sla.LinearOperator((dim, dim), matvec=lambda v: op(v.reshape(1, -1))[0] + shift * v.ravel(),
                              matmat=lambda v: op(v.T).T + shift * v, dtype='f8')
    val, vec = sla.eigsh(oper, k=1, which='SA', tol=1e-5, v0=v0)
    return val[0] - shift, vec[:, 0]


def _self_consistent(step, potential, response, x, mixing, tol, max_iter, method, name):
    r'''
    Private function. Self-consistent densities, as a fixed point
    :math:`x = g(x)` of ``step(x) -> (g(x), sum f E, aux)``.

    *x* holds the onsite densities (a real vector), *potential* the linear
    map from them to the mean-field potential :math:`Px`, and the mean-field
    energy of a density matrix :math:`\rho` with these densities is
    :math:`E(\rho) = \mathrm{Tr}(h\rho) + B(x, x)`, with
    :math:`B(x, y) = Px\cdot y/2`. :math:`g(x)` holds the densities of the
    aufbau (lowest-energy) state of the mean-field Hamiltonian of *x*,
    whose band energy is :math:`\mathrm{Tr}(h\rho') = \sum fE - 2B(x, g(x))`.

    ``method='linear'``: :math:`x \to x + \beta(g(x) - x)`, :math:`\beta` =
    *mixing*. ``method='fast'``: the optimal damping algorithm (Cances and
    Le Bris 2000), :math:`\rho \to \rho + \lambda(\rho' - \rho)` with the
    :math:`\lambda \in [0, 1]` minimizing the energy (exactly: it is
    quadratic in :math:`\lambda`), :math:`\rho'` the aufbau state of the
    mean-field Hamiltonian of a trial :math:`y`. The trial is the current
    :math:`x` until :math:`\max|g(y) - y|` is small, then the Newton
    estimate of the fixed point, :math:`y + (1 - J)^{-1}(g(y) - y)` with
    the Jacobian :math:`J = \chi P`, :math:`\chi` the static response
    (``response(aux)``, a map of potentials to densities); the change
    must then shrink, else Newton waits for optimal damping to get ten
    times closer. Newton converges to the nearest solution, a saddle point
    (such as an unstable paramagnet) as readily as a minimum, so every
    solution is checked for the stability of Thouless (1960): the
    second-order change of the energy along a change :math:`\chi w` of the
    densities is :math:`w\cdot(-\chi + \chi P\chi)w/2`. A negative
    eigenvalue gives a direction in which the energy decreases: the
    iteration starts again from there (unless that direction breaks a
    symmetry of the start, which the iteration keeps). Returns ``(g(y),
    aux, iterations)`` at the first stable :math:`\max|g(y) - y| <` *tol*
    (with ``'fast'``, on up to ``_NEWTON`` densities, also the Newton
    correction, the error along a soft mode).
    '''
    def correction(aux, res):
        chi = response(aux)
        jac = _matrix(lambda w: chi(potential(w)), len(res)).T
        return np.linalg.lstsq(np.eye(len(res)) - jac, res, rcond=1e-6)[0]

    band, y, last, limit, kicks, guard, start = None, x, None, _SWITCH, 0, None, x
    for it in range(1, max_iter + 1):
        new, eband, aux = step(y)
        r = np.max(np.abs(new - y))
        if r < tol:
            if method == 'linear':
                return new, aux, it
            if guard is None and limit >= tol and len(x) <= _NEWTON:
                # small change, but along a soft mode the error may not be
                dy = correction(aux, new - y)
                if np.max(np.abs(dy)) >= tol:
                    y, last = y + dy * min(1., _TRUST * r / np.max(np.abs(dy))), r
                    continue
            chi = response(aux)

            def hessian(w):
                dx = chi(w)
                return chi(potential(dx)) - dx
            val, w = _lowest_mode(hessian, len(x))
            mode = chi(w[None])[0]
            if val > -1e-6 or kicks == _KICKS or \
                    abs(mode @ (start - new)) <= 1e-8 * np.linalg.norm(mode) * np.linalg.norm(start - new):
                return new, aux, it
            guard = [eband - potential(y) @ new + potential(new) @ new / 2, None]
            x = y = new + _KICK * 2 ** kicks * mode / np.max(np.abs(mode))
            band, last, limit, kicks = None, None, _SWITCH, kicks + 1
            continue
        if method == 'linear':
            y = y + mixing * (new - y)
            continue
        band_new = eband - potential(y) @ new
        newton = y is not x
        if band is None:
            x, band = new, band_new
        else:
            delta = new - x
            a = potential(delta) @ delta / 2
            b = band_new - band + potential(x) @ delta
            lam = min(1., -b / (2 * a)) if a > 0 and b < 0 else float(a + b < 0)
            if lam <= 0 and not newton:
                lam = mixing
            x, band = x + lam * delta, band + lam * (band_new - band)
        if guard is not None:
            if guard[1] is None:
                guard[1] = r
            elif r < guard[1] / 10 and band + potential(x) @ x / 2 < guard[0]:
                guard = None
        if newton and last is not None and r > last:
            limit = last / 10
        if guard is None and r < limit and len(x) <= _NEWTON:
            last = r
            dy = correction(aux, new - y)
            y = y + dy * min(1., _TRUST * r / np.max(np.abs(dy)))
        else:
            y, last = x, None
    error_handling.converged(False, name)


def hubbard_mean_field(
    ham, U: float | ArrayLike, n_electrons: float, temperature: float = 0.,
    n_up: ArrayLike | None = None, n_dn: ArrayLike | None = None, mixing: float = 0.5,
    tol: float = 1e-8, max_iter: int = 20000, seed=None, method: str = 'fast',
) -> MeanFieldResult:
    r'''
    Solve the Hubbard model in mean field, self-consistently.

    The iteration converges to *a* self-consistent solution, not
    necessarily the one of lowest energy: compare the *energy* of the
    solutions reached from several starts (random seeds, or a staggered
    magnetization on the two sublattices of a bipartite lattice).

    Parameters
    ----------
    ham : Square Hermitian matrix, sparse or dense
        The spin-independent single-particle Hamiltonian (e.g. *System.ham*).
    U : Real number, or array of one per site
        Onsite repulsion.
    n_electrons : Positive real, at most 2N
        Number of electrons (both
        spins; N for half filling). An integer at T = 0.
    temperature : Positive real or zero, default 0
    n_up : Real array, default None
        Initial spin-up density.
    n_dn : Real array, default None
        Initial spin-down density.
        By default, a small random magnetization on top of the uniform
        density (to break the spin symmetry).
    mixing : Real in (0, 1], default 0.5
        Fraction of the new
        density mixed in at each iteration of ``method='linear'`` (and in
        the rare steps where the optimal damping of ``'fast'`` finds no
        decrease). Linear mixing converges only to stable solutions, but
        slowly near a magnetic transition: raise *max_iter* there.
    tol : Positive real, default 1e-8
        Convergence threshold on
        the largest density change.
    max_iter : Positive integer, default 20000
    seed : Integer, default None
        Seed of the random initial magnetization.
    method : {'fast', 'linear'}, default 'fast'
        ``'fast'``: optimal damping (each step lowers the energy) and Newton
        steps near the solution, checked for Thouless stability (an
        unstable solution is left along its unstable mode).
        ``'linear'``: plain linear mixing (the only method up to tbkit
        0.9.0; many more iterations).

    Returns
    -------
    result : :class:`MeanFieldResult`
    '''
    ham = ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)
    error_handling.square_matrix(ham, 'ham')
    n = len(ham)
    error_handling.hermitian_dense(ham)
    U = np.broadcast_to(np.asarray(U, dtype='f8'), (n,)).copy() if np.ndim(U) == 0 \
        else np.asarray(U, dtype='f8')
    error_handling.ndarray(U, 'U', n)
    error_handling.electrons(n_electrons, 2 * n)
    error_handling.positive_real_zero(temperature, 'temperature')
    if temperature == 0:
        error_handling.integer_electrons(n_electrons)
    error_handling.mixing(mixing)
    error_handling.scf_method(method)
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    if n_up is None or n_dn is None:
        rng = np.random.default_rng(seed)
        kick = 0.1 * rng.uniform(-1., 1., n)
        n_up = np.full(n, n_electrons / (2 * n)) + kick
        n_dn = np.full(n, n_electrons / (2 * n)) - kick
    up, dn = np.asarray(n_up, dtype='f8').copy(), np.asarray(n_dn, dtype='f8').copy()
    error_handling.ndarray(up, 'n_up', n)
    error_handling.ndarray(dn, 'n_dn', n)
    if not np.any(ham.imag):
        ham = ham.real
    diag = np.arange(n)
    h_up, h_dn = ham.copy(), ham.copy()

    def step(x):
        h_up[diag, diag] = ham[diag, diag] + U * x[n:]
        h_dn[diag, diag] = ham[diag, diag] + U * x[:n]
        en_up, v_up = LA.eigh(h_up, driver='evd', check_finite=False)
        en_dn, v_dn = LA.eigh(h_dn, driver='evd', check_finite=False)
        f_up, f_dn, mu = _occupy(en_up, en_dn, n_electrons, temperature)
        new = np.concatenate([(np.abs(v_up) ** 2) @ f_up, (np.abs(v_dn) ** 2) @ f_dn])
        return new, f_up @ en_up + f_dn @ en_dn, (en_up, en_dn, v_up, v_dn, f_up, f_dn, mu)

    def potential(x):
        return np.concatenate([U * x[..., n:], U * x[..., :n]], axis=-1)

    def response(aux):
        en_up, en_dn, v_up, v_dn, f_up, f_dn, _ = aux
        chis = _response(en_up, v_up, f_up, temperature, 1), _response(en_dn, v_dn, f_dn, temperature, 1)
        uniform = np.concatenate([np.abs(v) ** 2 @ (f * (1 - f)) for v, f in ((v_up, f_up), (v_dn, f_dn))])

        def chi(w):
            dx = np.real(np.concatenate([chi_s(pot[:, :, None, None])[:, :, 0, 0]
                                         for chi_s, pot in zip(chis, (w[:, :n], w[:, n:]))], axis=1))
            if temperature > 0:
                dx = dx - uniform * np.sum(dx, axis=1, keepdims=True) / np.sum(uniform)
            return dx
        return chi

    new, (en_up, en_dn, _, _, f_up, f_dn, mu), it = _self_consistent(
        step, potential, response, np.concatenate([up, dn]), mixing, tol, max_iter, method,
        'hubbard_mean_field')
    new_up, new_dn = new[:n], new[n:]
    energy = float(np.sum(f_up * en_up) + np.sum(f_dn * en_dn) - np.sum(U * new_up * new_dn))
    return MeanFieldResult(new_up, new_dn, en_up, en_dn, mu, energy, it)


#: Pauli matrices sigma_x, sigma_y, sigma_z.
_SIGMA = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]], dtype='c16')


class NonCollinearResult():
    r'''
    Self-consistent solution of *hubbard_mean_field_noncollinear*.

    Attributes
    ----------
    rho : Complex ndarray, shape (N, 2, 2)
        Onsite spin density
        matrices :math:`\rho_{i,\alpha\beta} = \langle c^\dagger_{i\beta}c_{i\alpha}\rangle`.
    density : Real ndarray
        :math:`n_i = \mathrm{Tr}\,\rho_i`.
    magnetization : Real ndarray, shape (N, 3)
        :math:`\mathbf{m}_i = \mathrm{Tr}(\rho_i\boldsymbol\sigma)/2`.
    energies : Real ndarray
        Mean-field energies (2N).
    states : Complex ndarray, shape (2N, 2N)
        Eigenvectors (columns),
        rows site-major (spin up, down).
    e_fermi : Real number
        Fermi level.
    energy : Real number
        Mean-field ground-state energy
        :math:`\sum f E - U\sum_i(\rho_{i\uparrow\uparrow}\rho_{i\downarrow\downarrow}
        - |\rho_{i\uparrow\downarrow}|^2)`.
    iterations : Integer
        Number of iterations.
    '''

    def __init__(self, rho, energies, states, e_fermi, energy, iterations) -> None:
        self.rho = rho
        self.density = np.real(np.trace(rho, axis1=1, axis2=2))
        self.magnetization = np.real(np.einsum('iab,sba->is', rho, _SIGMA)) / 2
        self.energies, self.states = energies, states
        self.e_fermi = e_fermi
        self.energy = energy
        self.iterations = iterations

    @property
    def total_spin(self) -> NDArray[np.float64]:
        r'''
        Total magnetization :math:`\sum_i\mathbf{m}_i`, summed over the sites.

        Returns
        -------
        total_spin : Real ndarray, shape (3,)
        '''
        return self.magnetization.sum(axis=0)


def hubbard_mean_field_noncollinear(
    ham, U: float | ArrayLike, n_electrons: float, temperature: float = 0.,
    magnetization: ArrayLike | None = None, spinful: bool = False, mixing: float = 0.5,
    tol: float = 1e-8, max_iter: int = 20000, seed=None, method: str = 'fast',
) -> NonCollinearResult:
    r'''
    Solve the Hubbard model in the non-collinear (spin-rotation invariant)
    Hartree-Fock approximation: the onsite spin density matrix
    :math:`\rho_i` is kept whole, so the moments may point in any
    direction (spirals, the 120-degree order of frustrated lattices,
    moments canted by spin-orbit coupling). The Hartree and Fock terms of
    :math:`Un_{i\uparrow}n_{i\downarrow}` add, on every site,

    .. math::

        V_i = U\,(n_i\mathbb{1} - \rho_i) = U\begin{pmatrix}\rho_{\downarrow\downarrow} & -\rho_{\uparrow\downarrow}\\
        -\rho_{\downarrow\uparrow} & \rho_{\uparrow\uparrow}\end{pmatrix}
        = U\Big(\frac{n_i}{2}\mathbb{1} - \mathbf{m}_i\cdot\boldsymbol\sigma\Big)\, ,

    iterated until :math:`\rho` is self-consistent. With
    :math:`\rho_{\uparrow\downarrow} = 0` it is *hubbard_mean_field*
    (collinear moments along :math:`z` stay collinear, and give the same
    solution). As there, several starts should be compared by *energy*.

    Parameters
    ----------
    ham : Square Hermitian matrix
        The single-particle Hamiltonian: (N, N) and spin independent, or, with
        ``spinful=True``, (2N, 2N) with rows site-major (spin up, down), e.g.
        with spin-orbit coupling.
    U : Real number, or array of one per site
        Onsite repulsion.
    n_electrons : Positive real, at most 2N
        An integer at T = 0.
    temperature : Positive real or zero, default 0
    magnetization : Real array, shape (N, 3)
        Default value None
        (random directions of length 0.1). Initial moments, on top of a
        uniform density.
    spinful : Boolean, default False
        Whether *ham* acts on both spin components. See *ham*.
    mixing : Real in (0, 1], default 0.5
    tol : Positive real, default 1e-8
        Convergence threshold on
        the largest change of :math:`\rho`.
    max_iter : Positive integer, default 20000
    seed : Integer, default None
        Seed of the random initial moments.
    method : {'fast', 'linear'}, default 'fast'
        ``'fast'``: optimal damping (each step lowers the energy) and Newton
        steps near the solution, checked for Thouless stability (an
        unstable solution is left along its unstable mode).
        ``'linear'``: plain linear mixing (the only method up to tbkit
        0.9.0; many more iterations).

    Returns
    -------
    result : :class:`NonCollinearResult`
    '''
    ham = ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)
    error_handling.square_matrix(ham, 'ham')
    error_handling.hermitian_dense(ham)
    error_handling.boolean(spinful, 'spinful')
    if spinful:
        error_handling.even_dimension(len(ham))
        h0 = ham.astype('c16')
    else:
        h0 = np.kron(ham, np.eye(2)).astype('c16')
    n = len(h0) // 2
    U = np.full(n, U, dtype='f8') if np.ndim(U) == 0 else np.asarray(U, dtype='f8')
    error_handling.ndarray(U, 'U', n)
    error_handling.electrons(n_electrons, 2 * n)
    error_handling.positive_real_zero(temperature, 'temperature')
    if temperature == 0:
        error_handling.integer_electrons(n_electrons)
    error_handling.mixing(mixing)
    error_handling.scf_method(method)
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    if magnetization is None:
        vec = np.random.default_rng(seed).normal(size=(n, 3))
        magnetization = 0.1 * vec / np.linalg.norm(vec, axis=1)[:, None]
    magnetization = np.asarray(magnetization, dtype='f8')
    error_handling.magnetization(magnetization, n)
    # rho = n/2 + m.sigma (so that Tr(rho sigma)/2 = m)
    rho = (n_electrons / (2 * n) * np.eye(2)[None]
              + np.einsum('is,sab->iab', magnetization, _SIGMA)).astype('c16')
    diag = np.arange(2 * n)
    pairs = 2 * np.arange(n)
    h = h0.copy()

    def step(x):
        rho = x.view('c16').reshape(n, 2, 2)
        pot = U[:, None, None] * (np.trace(rho, axis1=1, axis2=2)[:, None, None] * np.eye(2)[None] - rho)
        h[diag, diag] = h0[diag, diag] + pot[:, [0, 1], [0, 1]].ravel()
        h[pairs, pairs + 1] = h0[pairs, pairs + 1] + pot[:, 0, 1]
        h[pairs + 1, pairs] = h0[pairs + 1, pairs] + pot[:, 1, 0]
        en, vec = LA.eigh(h, driver='evd', check_finite=False)
        f, _, mu = _occupy(en, en[:0], n_electrons, temperature)
        v = vec.reshape(n, 2, 2 * n)
        new = np.einsum('iam,ibm->iab', v * f, v.conj())
        return new.view('f8').ravel(), f @ en, (en, vec, f, mu)

    def potential(x):
        rho = np.ascontiguousarray(x).view('c16').reshape(x.shape[:-1] + (n, 2, 2))
        pot = U[:, None, None] * (np.trace(rho, axis1=-2, axis2=-1)[..., None, None] * np.eye(2) - rho)
        return pot.view('f8').reshape(x.shape)

    def response(aux):
        en, vec, f, _ = aux
        chi_s = _response(en, vec, f, temperature, 2)
        v = vec.reshape(n, 2, 2 * n)
        uniform = np.einsum('iam,ibm->iab', v * (f * (1 - f)), v.conj())

        def chi(w):
            k = len(w)
            pot = np.ascontiguousarray(w).view('c16').reshape(k, n, 2, 2)
            pot = (pot + pot.conj().swapaxes(-1, -2)) / 2
            drho = chi_s(pot)
            drho = (drho + drho.conj().swapaxes(-1, -2)) / 2
            if temperature > 0:
                drho = drho - uniform * np.trace(drho, axis1=-2, axis2=-1).real.sum(axis=1)[:, None, None, None] / \
                    np.trace(uniform, axis1=1, axis2=2).real.sum()
            return np.ascontiguousarray(drho).view('f8').reshape(k, -1)
        return chi

    new, (en, vec, f, mu), it = _self_consistent(
        step, potential, response, rho.view('f8').ravel(), mixing, tol, max_iter, method,
        'hubbard_mean_field_noncollinear')
    new = new.view('c16').reshape(n, 2, 2)
    double = U * np.real(new[:, 0, 0] * new[:, 1, 1] - np.abs(new[:, 0, 1]) ** 2)
    energy = float(np.sum(f * en) - np.sum(double))
    return NonCollinearResult(new, en, vec, mu, energy, it)


class HartreeFockResult():
    r'''
    Self-consistent solution of *hartree_fock*. Densities and energies are
    per unit cell of the model.

    Attributes
    ----------
    kspace : **KSpace** instance
        The mean-field Hamiltonian: the model (of the same type) plus the
        Hartree and Fock potentials, onsite and on the bonds of the
        interaction. Every band and topology tool applies to it. Its band
        energy counts the interaction twice, see *energy*.
    rho : Complex ndarray, shape (n_sites, s, s)
        Onsite density matrices
        :math:`\rho_{i,\alpha\beta} = \langle c^\dagger_{i\beta}c_{i\alpha}\rangle`
        (:math:`s` = 2 spins, or 1 for a spinless model).
    density : Real ndarray, shape (n_sites,)
        :math:`n_i = \mathrm{Tr}\,\rho_i`.
    magnetization : Real ndarray, shape (n_sites, 3), or None if spinless
        :math:`\mathbf{m}_i = \mathrm{Tr}(\rho_i\boldsymbol\sigma)/2`.
    bonds : list of dictionaries {'i', 'j', 'R', 't'}
        The interacting pairs, once each, 't' the interaction
        :math:`V_{ij}(\mathbf{R})`.
    bond_rho : Complex ndarray, shape (len(bonds), s, s)
        Their density matrices
        :math:`\langle c^\dagger_{j\mathbf{R}\beta}c_{i\mathbf{0}\alpha}\rangle`,
        the bond orders.
    energies : Real ndarray, shape (number of k-points, norb)
        Mean-field energies on the mesh.
    e_fermi : Real number
        Fermi level.
    gap : Real number
        Lowest empty minus highest occupied level of the mesh (zero for a
        partly filled level, infinite for an empty or full spectrum).
    energy : Real number
        Mean-field energy per cell
        :math:`\frac{1}{N_k}\sum fE - E_\mathrm{int}`, with
        :math:`E_\mathrm{int}` the interaction energy, which the band energy
        counts twice. Compare it between solutions at T = 0.
    free_energy : Real number
        *energy* minus :math:`TS`, :math:`S` the entropy per cell: the
        quantity to compare at T > 0.
    iterations : Integer
        Number of iterations.
    '''

    def __init__(self, kspace, rho, bonds, bond_rho, energies, e_fermi, gap, energy,
                 free_energy, iterations) -> None:
        self.kspace = kspace
        self.rho = rho
        self.density = np.real(np.trace(rho, axis1=1, axis2=2))
        self.magnetization = np.real(np.einsum('iab,sba->is', rho, _SIGMA)) / 2 if kspace.spin else None
        self.bonds, self.bond_rho = bonds, bond_rho
        self.energies = energies
        self.e_fermi = e_fermi
        self.gap = gap
        self.energy, self.free_energy = energy, free_energy
        self.iterations = iterations


def _pairs(ks, V):
    '''
    Private function. The interacting pairs of *V* (a number, or a list, see
    *hartree_fock*), as (i, j, R, V) arrays with each pair once: the bonds
    given twice, in either orientation, are added up.
    '''
    if V is None:
        V = []
    elif not isinstance(V, list):
        error_handling.real_number(V, 'V')
        V = [{'n': 1, 't': V}]
    if error_handling.hopping_form(V):
        V = neighbours.neighbour_hoppings(ks.lat, V)
    error_handling.bond_interactions(V, ks.n_sites, ks.dim)
    pairs: dict = {}
    for dic in V:
        key = (dic['R'], dic['i'], dic['j'])
        back = (tuple(-n for n in dic['R']), dic['j'], dic['i'])
        key = key if key[0] > back[0] or (key[0] == back[0] and key[1] < key[2]) else back
        pairs[key] = pairs.get(key, 0.) + dic['t']
    i = np.array([key[1] for key in pairs], dtype=int)
    j = np.array([key[2] for key in pairs], dtype=int)
    R = np.array([key[0] for key in pairs], dtype=int).reshape(-1, ks.dim)
    return i, j, R, np.array(list(pairs.values()), dtype='f8')


def hartree_fock(
    ks: KSpace, n_electrons: float, U: float | ArrayLike = 0., V: float | list[dict] | None = None,
    nk: int | tuple[int, ...] = 12, temperature: float = 0., density: ArrayLike | None = None,
    magnetization: ArrayLike | None = None, start: KSpace | None = None, mixing: float = 0.5,
    tol: float = 1e-8, max_iter: int = 20000, seed=None, method: str = 'fast',
) -> HartreeFockResult:
    r'''
    Solve an interacting crystal in the unrestricted Hartree-Fock
    approximation, on a k-mesh. The onsite repulsion and the density-density
    interaction of the sites,

    .. math::

        H = H_0 + \sum_i U_i n_{i\uparrow}n_{i\downarrow}
        + \frac{1}{2}\sum_{(i\mathbf{R})\neq(j\mathbf{R}')} V_{ij}(\mathbf{R}' - \mathbf{R})\,
        n_{i\mathbf{R}}n_{j\mathbf{R}'}\, ,\qquad n_i = n_{i\uparrow} + n_{i\downarrow}\, ,

    become, for a state with the translations of the cell of *ks*, an onsite
    potential and a correction of the hoppings (matrices in spin space),

    .. math::

        \Delta\varepsilon_i = U_i(n_i\mathbb{1} - \rho_i)
        + \sum_{j\mathbf{R}}V_{ij}(\mathbf{R})\,n_j\mathbb{1}\, ,\qquad
        \Delta t_{ij}(\mathbf{R}) = -V_{ij}(\mathbf{R})\,\rho_{ij}(\mathbf{R})\, ,\qquad
        \rho_{ij,\alpha\beta}(\mathbf{R}) = \langle c^\dagger_{j\mathbf{R}\beta}c_{i\mathbf{0}\alpha}\rangle
        = \frac{1}{N_k}\sum_{n\mathbf{k}}f_{n\mathbf{k}}\,
        \psi_{i\alpha}\psi^*_{j\beta}\,e^{-i\mathbf{k}\cdot\mathbf{R}}\, ,

    iterated until :math:`\rho` is self-consistent (the same iteration as
    *hubbard_mean_field_noncollinear*, whose results it reproduces on a
    torus of *nk* cells for :math:`V = 0`).

    The order has the period of the cell: a density wave of a larger one
    needs that cell, built beforehand with ``moire.supercell(ks, matrix)``
    (its bands unfold with *moire.unfold*). The stability check
    (``method='fast'``) knows only the changes with the period of the cell
    too. The iteration converges to *a* self-consistent solution: compare
    the *energy* of several starts.
    At T = 0 it can fail to converge when an order melts into a metal with a
    degenerate level at the Fermi energy (nested bands on a commensurate
    mesh, which any order splits): a small *temperature* smooths it.

    Parameters
    ----------
    ks : **KSpace** instance
        The non-interacting model, Hermitian and without overlaps. With
        ``spin=True``, electrons with spin (see *KSpace.with_spin* for a
        spinless model); with ``spin=False``, spinless (spin-polarized) ones.
    n_electrons : Real between 0 and *ks.norb* (both excluded at T > 0)
        Number of electrons per unit cell (*ks.n_sites* for half filling
        with spin). At T = 0, its product with the number of k-points
        must be an integer.
    U : Real number, or array of one per site, default 0
        Onsite repulsion (zero for spinless electrons).
    V : Real number, or list of dictionaries, default None
        Interaction between the sites. A number: between nearest
        neighbours. A list: as in *KSpace.set_hopping* (``{'n': 1, 't': V1}``
        by neighbour order, or ``{'i', 'j', 'R', 't'}``), each pair once,
        't' the real interaction, e.g. from *screened_coulomb*.
    nk : Positive integer, or tuple of *dim* positive integers, default 12
        k-points along each reciprocal vector. The mesh is that of a torus
        of *nk* cells: it should exceed the range of *V*.
    temperature : Positive real or zero, default 0
    density : Real array, shape (n_sites,), default None
        Initial densities (uniform if only *magnetization* is given).
    magnetization : Real array, shape (n_sites, 3), default None
        Initial moments (zero if only *density* is given).
    start : **KSpace** instance, default None
        Model whose ground state at this filling and temperature is the
        initial state: *ks* with a small symmetry-breaking term, or the
        *kspace* of another result (to follow a solution as a parameter
        changes). It also sets the initial bond orders. By default (none of
        the three), small random densities, moments and bond orders.
    mixing : Real in (0, 1], default 0.5
    tol : Positive real, default 1e-8
        Convergence threshold on the largest change of :math:`\rho`.
    max_iter : Positive integer, default 20000
    seed : Integer, default None
        Seed of the random start.
    method : {'fast', 'linear'}, default 'fast'
        ``'fast'``: optimal damping (each step lowers the energy) and Newton
        steps near the solution, checked for Thouless stability.
        ``'linear'``: plain linear mixing (many more iterations). See
        *hubbard_mean_field*.

    Returns
    -------
    result : :class:`HartreeFockResult`

    Examples
    --------
    Example usage::

        # charge-density wave of spinless fermions on a chain, period 2
        cell = supercell(chain, [[2]])
        res = hartree_fock(cell, n_electrons=1, V=2., nk=100, density=[1., 0.])
        res.density, res.gap
        res.kspace.k_path([(0.,), (PI / 2,)], nk=100)
    '''
    error_handling.kspace(ks, KSpace)
    if type(ks).get_ham is not KSpace.get_ham:
        error_handling.not_floquet()
    error_handling.hermitian_model(ks.is_hermitian())
    error_handling.no_overlap(ks._overlap_hop)
    n, norb, spin = ks.n_sites, ks.norb, 2 if ks.spin else 1
    U = np.full(n, U, dtype='f8') if np.ndim(U) == 0 else np.asarray(U, dtype='f8')
    error_handling.ndarray(U, 'U', n)
    error_handling.spinless_interaction(U, ks.spin)
    bi, bj, bR, bV = _pairs(ks, V)
    error_handling.electrons(n_electrons, norb)
    _, mesh = ks.mesh_grid(nk)
    n_k = len(mesh)
    error_handling.positive_real_zero(temperature, 'temperature')
    if temperature == 0:
        error_handling.mesh_electrons(n_electrons, n_k)
    else:
        error_handling.partial_filling(n_electrons, norb)
    error_handling.mixing(mixing)
    error_handling.scf_method(method)
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    error_handling.one_start(start, (density, magnetization))

    # The unknown x: the density matrices (spin, spin) of the sites, then of one
    # orientation of every bond, as real numbers. They sit in rho(R), an array
    # (cells, norb, norb) over the cells R of the bonds, at the entries *place*.
    m = len(bi)
    cells, which = np.unique(np.concatenate([np.zeros((1, ks.dim), dtype=int), bR]), axis=0, return_inverse=True)
    which = which.ravel()
    which = np.concatenate([np.full(n, which[0]), which[1:]])
    rows, cols = np.concatenate([np.arange(n), bi]), np.concatenate([np.arange(n), bj])
    a = np.arange(spin)
    place = ((which[:, None, None] * norb + spin * rows[:, None, None] + a[:, None]) * norb
             + spin * cols[:, None, None] + a).ravel()
    prim = np.array(ks.lat.prim_vec, dtype='f8')
    phases = _phases(mesh @ ks.k_basis.T, cells @ prim)
    hartree = np.zeros((n, n))
    np.add.at(hartree, (bi, bj), bV)
    np.add.at(hartree, (bj, bi), bV)
    h0 = ks._hams(mesh)

    def blocks(x):
        return np.ascontiguousarray(x).view('c16').reshape(x.shape[:-1] + (n + m, spin, spin))

    def flat(b):
        return np.ascontiguousarray(b).view('f8').reshape(b.shape[:-3] + (-1,))

    def bloch(pot):
        # Hermitian part of the Bloch sum of a stack of potentials (k, n + m, spin, spin)
        cell = np.zeros((len(pot), len(cells) * norb ** 2), dtype='c16')
        cell[:, place] = pot.reshape(len(pot), -1)
        ham = (phases @ cell.reshape(len(pot), len(cells), -1)).reshape(-1, n_k, norb, norb)
        return (ham + ham.conj().swapaxes(-1, -2)) / 2

    def densities(rho):
        # density matrices of the sites and bonds, from rho(k), shape (k, n_k, norb, norb)
        cell = phases.conj().T @ rho.reshape(len(rho), n_k, -1) / n_k
        return cell.reshape(len(rho), -1)[:, place].reshape(-1, n + m, spin, spin)

    def solve(ham):
        parts = ks._chunks(np.linalg.eigh, ham)
        en, vec = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        return (en, vec) + occupied(en, vec)

    def occupied(en, vec):
        f, _, mu = _occupy(en.ravel(), en[:0].ravel(), n_electrons * n_k, temperature)
        f = f.reshape(en.shape)
        return f, mu, densities(((vec * f[:, None, :]) @ vec.conj().swapaxes(1, 2))[None])[0]

    def potential(x):
        rho = blocks(x)
        site = rho[..., :n, :, :]
        dens = np.trace(site, axis1=-2, axis2=-1)
        pot = np.empty_like(rho)
        pot[..., :n, :, :] = (U * dens + dens @ hartree)[..., None, None] * np.eye(spin) - U[:, None, None] * site
        # one orientation stands for both in the energy: twice the Fock potential
        pot[..., n:, :, :] = -2 * bV[:, None, None] * rho[..., n:, :, :]
        return flat(pot)

    def step(x):
        en, vec, f, mu, new = solve(h0 + bloch(blocks(potential(x))[None])[0])
        return flat(new), np.sum(f * en) / n_k, (en, vec, f, mu, x)

    def response(aux):
        en, vec, f = aux[:3]
        vec_h = vec.conj().swapaxes(1, 2)
        de = en[:, :, None] - en[:, None, :]
        close = np.abs(de) <= 1e-8 * max(1., np.max(np.abs(en)))
        weights = (f[:, :, None] - f[:, None, :]) / np.where(close, 1., de)
        weights[close] = 0.
        if temperature > 0:
            thermal = -f * (1 - f) / temperature
            weights[close] = np.broadcast_to(thermal[:, :, None], de.shape)[close]
            uniform = densities(((vec * thermal[:, None, :]) @ vec_h)[None])[0]
            total = np.trace(uniform[:n], axis1=1, axis2=2).real.sum()
        size = max(1, 2 ** 21 // (n_k * norb ** 2))

        def chi(w):
            out = np.empty_like(w)
            for c0 in range(0, len(w), size):
                drho = vec @ (weights * (vec_h @ bloch(blocks(w[c0:c0 + size])) @ vec)) @ vec_h
                new = densities(drho)
                if temperature > 0 and total < 0:
                    # the Fermi level moves to keep the number of electrons
                    change = np.trace(new[:, :n], axis1=2, axis2=3).real.sum(axis=1)
                    new = new - change[:, None, None, None] / total * uniform
                out[c0:c0 + size] = flat(new)
            return out
        return chi

    x0 = np.zeros((n + m, spin, spin), dtype='c16')
    if start is not None:
        error_handling.kspace(start, KSpace)
        error_handling.start_model(start, ks)
        error_handling.hermitian_model(start.is_hermitian())
        error_handling.no_overlap(start._overlap_hop)
        x0 = occupied(*start._eigs(mesh, eigenvec=True))[2]
    else:
        moments = np.zeros((n, 3))
        dens = np.full(n, n_electrons / n)
        if density is None and magnetization is None:
            rng = np.random.default_rng(seed)
            vecs = rng.normal(size=(n, 3))
            moments = 0.1 * vecs / np.linalg.norm(vecs, axis=1)[:, None]
            noise = rng.uniform(-0.1, 0.1, n)
            dens = dens + noise - noise.mean()
            x0[n:] = 0.1 * (rng.uniform(-1., 1., (m, spin, spin)) + 1j * rng.uniform(-1., 1., (m, spin, spin)))
        if density is not None:
            dens = np.asarray(density, dtype='f8')
            error_handling.ndarray(dens, 'density', n)
        if magnetization is not None:
            error_handling.spin_magnetization(ks.spin)
            moments = np.asarray(magnetization, dtype='f8')
            error_handling.magnetization(moments, n)
        x0[:n] = dens[:, None, None] / spin * np.eye(spin)
        if ks.spin:
            x0[:n] += np.einsum('is,sab->iab', moments, _SIGMA)

    x, (en, _, f, mu, last), it = _self_consistent(
        step, potential, response, flat(x0), mixing, tol, max_iter, method, 'hartree_fock')
    pot, rho = potential(x), blocks(x)
    # en belongs to the potential of the last trial, not of x: energy of the
    # density matrix x, whose error is of second order
    energy = float(np.sum(f * en) / n_k - potential(last) @ x + pot @ x / 2)
    entropy = -np.sum(xlogy(f, f) + xlogy(1 - f, 1 - f)) / n_k
    levels = np.concatenate([[-np.inf], np.sort(en.ravel()), [np.inf]])
    filled = int(np.floor(n_electrons * n_k + 1e-6))
    bonds = [{'i': int(i), 'j': int(j), 'R': tuple(int(r) for r in R), 't': float(v)}
             for i, j, R, v in zip(bi, bj, bR, bV)]
    return HartreeFockResult(
        _mean_field_kspace(ks, blocks(pot), bi, bj, bR @ prim), rho[:n].copy(), bonds, rho[n:].copy(), en,
        mu, float(levels[filled + 1] - levels[filled]), energy, float(energy - temperature * entropy), it)


def _mean_field_kspace(ks, pot, bi, bj, R_cart):
    '''
    Private function. A copy of *ks* plus the potentials *pot* of
    *hartree_fock*: of the sites, then of the bonds (i, j, R), doubled.
    '''
    n, spin = ks.n_sites, pot.shape[-1]
    new = copy.copy(ks)
    new.params = dict(ks.params)
    new.ks, new.ks_dist, new.nodes, new.en = (np.array([]) for _ in range(4))
    site = (pot[:n] + pot[:n].conj().swapaxes(1, 2)) / 2
    diag = np.arange(spin)
    new.onsite = ks.onsite + site[:, diag, diag].real.ravel()
    new._onsite_offdiag = ks._onsite_offdiag.copy()
    if ks.spin:
        up = 2 * np.arange(n)
        new._onsite_offdiag[up, up + 1] += site[:, 0, 1]
        new._onsite_offdiag[up + 1, up] = new._onsite_offdiag[up, up + 1].conj()
    new._hop_const = list(ks._hop_const)
    new._hop_values = list(ks._hop_values)
    new._overlap_hop, new._position_hop = [], list(ks._position_hop)
    for i, j, R, t in zip(bi, bj, R_cart, pot[n:] / 2):
        for a in range(spin):
            for b in range(spin):
                new._hop_const.append((int(spin * i + a), int(spin * j + b), R, t[a, b]))
                new._hop_const.append((int(spin * j + b), int(spin * i + a), -R, np.conj(t[a, b])))
    return new


def screened_coulomb(
    lat: Lattice, strength: float, length: float, r_max: float, screening: str = 'yukawa',
) -> list[dict]:
    r'''
    Screened Coulomb interaction between the sites of a lattice, as the
    list *V* of *hartree_fock* (each pair once). With
    :math:`A = e^2/4\pi\epsilon` the *strength*:

    * ``'yukawa'``: :math:`V(r) = A\,e^{-r/\lambda}/r`, with the screening
      length :math:`\lambda` = *length*;
    * ``'gates'``: a layer midway between two metallic gates a distance
      :math:`d` = *length* apart, whose image charges alternate in sign,

      .. math::

          V(r) = A\sum_{m=-\infty}^{\infty}\frac{(-1)^m}{\sqrt{r^2 + (md)^2}}
          = \frac{4A}{d}\sum_{n=0}^{\infty}K_0\Big(\frac{(2n+1)\pi r}{d}\Big)\, ,

      which decays as :math:`e^{-\pi r/d}`.

    Onsite, the interaction depends on the orbital: it is the parameter *U*
    of *hartree_fock*. There is no neutralizing background: it would shift
    the energy of equivalent sites equally, but for inequivalent ones the
    Hartree potential of the reference density has to be taken out of the
    onsite energies.

    Parameters
    ----------
    lat : **Lattice** instance
        Only *unit_cell* and *prim_vec* are used.
    strength : Positive real
        :math:`e^2/4\pi\epsilon`, in the units of energy times length of
        the model (1.44 eV nm in vacuum).
    length : Positive real
        Screening length, or distance between the gates.
    r_max : Positive real
        Largest distance between two sites. The interaction is cut there:
        take several *length*.
    screening : {'yukawa', 'gates'}, default 'yukawa'

    Returns
    -------
    list_V : list of dictionaries {'i', 'j', 'R', 't'}
    '''
    error_handling.lat(lat)
    error_handling.positive_real(strength, 'strength')
    error_handling.positive_real(length, 'length')
    error_handling.positive_real(r_max, 'r_max')
    error_handling.screening(screening)
    prim, tau, _ = neighbours._geometry(lat)
    i, j, R, _, dist = neighbours._candidates(prim, tau, np.linalg.pinv(prim), r_max)
    # one orientation of each pair: the first non-zero of (R, j - i) is positive
    side = np.column_stack([R, j - i])
    lead = side[np.arange(len(side)), np.argmax(side != 0, axis=1)]
    error_handling.distinct_sites(dist[lead != 0])
    keep = lead > 0
    i, j, R, dist = i[keep], j[keep], R[keep], dist[keep]
    if screening == 'yukawa':
        val = strength * np.exp(-dist / length) / dist
    else:
        val = np.empty(len(dist))
        for b, r in enumerate(dist):
            # up to K0(40) = 8e-19
            odd = np.arange(1., max(2., 40. * length / (np.pi * r)) + 2., 2.)
            val[b] = 4 * strength / length * np.sum(k0(odd * np.pi * r / length))
    order = np.lexsort((j, i, np.round(dist, 6)))
    return [{'i': int(i[b]), 'j': int(j[b]), 'R': tuple(int(c) for c in R[b]), 't': float(val[b])}
            for b in order]


class ElectronLatticeResult():
    r'''
    Relaxed crystal of *electron_lattice*. Energies are per unit cell.

    Attributes
    ----------
    displacements : Real ndarray, shape (n_sites, d)
        Displacements of the sites, of zero mean, *d* the number of
        coordinates of the positions.
    bonds : list of dictionaries {'i', 'j', 'R', 'strain'}
        The coupled bonds, once each, and their changes of length
        :math:`s_{ij}`.
    strains : Real ndarray, shape (len(bonds),)
        The same changes of length.
    kspace : **KSpace** instance
        The Hamiltonian of the distorted crystal, with the Hartree-Fock
        potentials if there is an interaction.
    electrons : **HartreeFockResult** instance
        The electrons of the distorted crystal: *density*, *energies*, *gap*.
    elastic_energy : Real number
        :math:`\frac12\sum K_{ij}s_{ij}^2`.
    energy, free_energy : Real numbers
        Those of the electrons plus *elastic_energy*.
    iterations : Integer
    '''

    def __init__(self, displacements, bonds, strains, electrons, elastic_energy, iterations) -> None:
        self.displacements = displacements
        self.bonds = bonds
        self.strains = strains
        self.electrons = electrons
        self.kspace = electrons.kspace
        self.elastic_energy = elastic_energy
        self.energy = electrons.energy + elastic_energy
        self.free_energy = electrons.free_energy + elastic_energy
        self.iterations = iterations


def electron_lattice(
    ks: KSpace, n_electrons: float, beta: float | list[dict], K: float | list[dict],
    U: float | ArrayLike = 0., V: float | list[dict] | None = None, displacements: ArrayLike | None = None,
    nk: int | tuple[int, ...] = 12, temperature: float = 0., tol: float = 1e-7, max_iter: int = 2000, seed=None,
) -> ElectronLatticeResult:
    r'''
    Relax the atoms of a crystal whose hoppings depend on the lengths of the
    bonds (Peierls 1955; Su, Schrieffer and Heeger 1979). With
    :math:`s_{ij} = (\mathbf{u}_j - \mathbf{u}_i)\cdot\hat{\mathbf{d}}_{ij}`
    the change of length of a bond, to first order in the displacements,

    .. math::

        H = \sum_{ij}t_{ij}(1 - \beta_{ij}s_{ij})\,c^\dagger_ic_j
        + \frac12\sum_{\langle ij\rangle}K_{ij}s_{ij}^2\, ,

    the atoms being classical. A half-filled chain dimerizes and becomes an
    insulator, the Peierls instability.

    The energy of the electrons is a concave function of the hoppings, so its
    tangent at the present ones lies above it. Every iteration minimizes the
    tangent plus the elastic energy, a linear problem: the total energy can
    only decrease. Anderson mixing speeds the iteration up, and a step of its
    own that raises the energy is discarded.

    The unit cell keeps its shape, and the displacements its period: a
    distortion of a larger period needs that cell, built beforehand with
    ``moire.supercell(ks, matrix)``. A cell of many sites with ``nk=1`` is a
    ring, for solitons and polarons. The iteration finds *a* minimum, and
    stays on an undistorted crystal given as the start.

    Parameters
    ----------
    ks : **KSpace** instance
        The undistorted model, Hermitian and without overlaps. With
        ``spin=True``, electrons with spin (see *KSpace.with_spin*).
    n_electrons : Real number
        Number of electrons per unit cell, as in *hartree_fock*.
    beta : Real number, or list of dictionaries
        Relative decrease of the hopping per unit of length,
        :math:`\beta = -d\ln|t|/ds`. A number: on the bonds between nearest
        neighbours. A list: as *V* of *hartree_fock*, 't' the coupling.
    K : Positive real, or list of dictionaries
        Spring constants. A number: on the bonds of *beta*. A list: as *beta*.
    U : Real number, or array of one per site, default 0
        Onsite repulsion. See *hartree_fock*.
    V : Real number, or list of dictionaries, default None
        Repulsion between nearest neighbours (a number), or between the pairs
        listed as in *KSpace.set_hopping*, each pair once. *U* and *V* do not
        depend on the displacements.
    displacements : Real array, shape (n_sites, d), default None
        Start. By default random, of 2% of the shortest coupled bond.
    nk : Positive integer, or tuple of *dim* positive integers, default 12
        k-points along each reciprocal vector.
    temperature : Positive real or zero, default 0
    tol : Positive real, default 1e-7
        Largest change of a displacement at convergence.
    max_iter : Positive integer, default 2000
    seed : Integer, default None
        Seed of the random start.

    Returns
    -------
    result : :class:`ElectronLatticeResult`

    Raises
    ------
    RuntimeError
        If not converged after *max_iter* iterations.

    Examples
    --------
    Example usage::

        # Peierls distortion of the half-filled chain
        cell = supercell(chain, [[2]]).with_spin()
        res = electron_lattice(cell, n_electrons=2, beta=1., K=1.5, nk=200)
        res.strains, res.electrons.gap
    '''
    error_handling.kspace(ks, KSpace)
    n, spin = ks.n_sites, 2 if ks.spin else 1
    bi, bj, bR, slope = _pairs(ks, beta)
    error_handling.coupled_bonds(slope, 'beta')
    prim = np.array(ks.lat.prim_vec, dtype='f8')
    tau = np.array([dic['r0'] for dic in ks.lat.unit_cell], dtype='f8').reshape(n, -1)
    dim = tau.shape[1]

    def strain_matrix(i, j, R):
        # s = B u, u flattened
        d = R @ prim + tau[j] - tau[i]
        length = np.linalg.norm(d, axis=1)
        error_handling.bond_lengths(length)
        out = np.zeros((len(i), n, dim))
        row = np.arange(len(i))
        np.add.at(out, (row, j), d / length[:, None])
        np.add.at(out, (row, i), -d / length[:, None])
        return out.reshape(len(i), -1), length

    b_t, length = strain_matrix(bi, bj, bR)
    if isinstance(K, list):
        ki, kj, kR, springs = _pairs(ks, K)
        b_k = strain_matrix(ki, kj, kR)[0]
    else:
        error_handling.real_number(K, 'K')
        b_k, springs = b_t, np.full(len(bi), float(K))
    error_handling.spring_constants(springs)
    stiff = np.linalg.pinv(b_k.T @ (springs[:, None] * b_k), hermitian=True)
    error_handling.springs_hold(np.allclose(b_t @ stiff @ (b_k.T @ (springs[:, None] * b_k)), b_t))
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    if displacements is None:
        u = np.random.default_rng(seed).uniform(-1., 1., n * dim) * 0.02 * length.min()
    else:
        u = np.array(displacements, dtype='f8')
        error_handling.site_displacements(u, n, dim)
        u = u.ravel()

    # every stored hopping of a coupled bond, and the bond it belongs to
    lookup = {}
    for b, (i, j, R) in enumerate(zip(bi, bj, bR)):
        lookup[i, j, tuple(R)] = lookup[j, i, tuple(-R)] = b
    hops = ks._hop
    inverse = np.linalg.pinv(prim)
    owner = [lookup.get((i // spin, j // spin, tuple(np.rint(R @ inverse).astype(int))), -1) for i, j, R, _ in hops]
    # their amplitudes on the orientation (i, j, R) of the bonds
    amplitude = np.zeros((len(bi), spin, spin), dtype='c16')
    for (i, j, R, t), b in zip(hops, owner):
        if b >= 0 and (i // spin, j // spin) == (bi[b], bj[b]) and np.allclose(R, bR[b] @ prim):
            amplitude[b, i % spin, j % spin] += t
    # with a zero interaction on them, hartree_fock gives the orders of the coupled bonds
    pairs = {(int(i), int(j), tuple(int(r) for r in R)): float(v) for i, j, R, v in zip(*_pairs(ks, V))}
    for i, j, R in zip(bi, bj, bR):
        pairs.setdefault((int(i), int(j), tuple(int(r) for r in R)), 0.)
    interaction = [{'i': i, 'j': j, 'R': R, 't': v} for (i, j, R), v in pairs.items()]
    rows = [list(pairs).index((int(i), int(j), tuple(int(r) for r in R))) for i, j, R in zip(bi, bj, bR)]

    interacting = np.any(np.asarray(U) != 0) or any(pairs.values())

    def solve(u, start):
        scale = 1. - slope * (b_t @ u)
        model = copy.copy(ks)
        model.params = dict(ks.params)
        model._hop = [(i, j, R, t if b < 0 else t * scale[b]) for (i, j, R, t), b in zip(hops, owner)]
        # without interaction one step is exact, and nothing can be unstable
        res = hartree_fock(model, n_electrons, U, interaction, nk, temperature, start=start or model, tol=1e-10,
                           **({} if interacting else {'method': 'linear', 'mixing': 1.}))
        # dE/ds of every bond, and the minimum of its tangent plus the springs
        slopes = -2 * slope * np.sum(amplitude * res.bond_rho[rows].conj(), axis=(1, 2)).real
        elastic = float(springs @ (b_k @ u) ** 2 / 2)
        return res, elastic, -stiff @ (b_t.T @ slopes)

    res, elastic, target = solve(u, None)
    memory: list = []
    size_old = np.inf
    for it in range(1, max_iter + 1):
        residual = target - u
        size = np.linalg.norm(residual)
        if np.abs(residual).max() < tol:
            break
        # as in *bdg.bond_gap*: no extrapolation while a distortion grows,
        # which would lead back to the undistorted crystal
        if np.linalg.norm(target) > np.linalg.norm(u) and size >= size_old:
            memory = []
        size_old = size
        memory = memory[-ANDERSON_DEPTH:] + [(u, residual)]
        trial = _anderson(memory, 1.)
        start = res.kspace if interacting else None
        new = solve(trial, start)
        total = res.free_energy + elastic
        if len(memory) > 1 and new[0].free_energy + new[1] > total + 1e-10 * max(1., abs(total)):
            memory, trial = [], target
            new = solve(trial, start)
        u, (res, elastic, target) = trial, new
    else:
        error_handling.converged(False, 'electron_lattice')
    u = u.reshape(n, dim)
    strains = b_t @ u.ravel()
    bonds = [{'i': int(i), 'j': int(j), 'R': tuple(int(r) for r in R), 'strain': float(x)}
             for i, j, R, x in zip(bi, bj, bR, strains)]
    return ElectronLatticeResult(u - u.mean(axis=0), bonds, strains, res, elastic, it)
