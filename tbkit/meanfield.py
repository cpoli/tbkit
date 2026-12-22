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
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.linalg as LA
import scipy.sparse.linalg as sla

import tbkit.error_handling as error_handling
import tbkit.occupation as occupation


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
        Total :math:`S_z = \sum_i m_i`.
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
    oper = sla.LinearOperator((dim, dim), matvec=lambda v: op(v.reshape(1, -1))[0],
                              matmat=lambda v: op(v.T).T, dtype='f8')
    val, vec = sla.eigsh(oper, k=1, which='SA', tol=1e-3,
                         v0=np.random.default_rng(0).uniform(-1., 1., dim))
    return val[0], vec[:, 0]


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
    ham
        Square Hermitian matrix (sparse or dense), the spin-independent
        single-particle Hamiltonian (e.g. *System.ham*).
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
    seed
        Default value None. Seed of the random initial magnetization.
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
        Total spin :math:`\sum_i\mathbf{m}_i`, shape (3,).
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
    ham
        Square Hermitian matrix: the single-particle Hamiltonian,
        (N, N) spin independent, or, with ``spinful=True``, (2N, 2N) with
        rows site-major (spin up, down) -- e.g. with spin-orbit coupling.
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
        See *ham*.
    mixing : Real in (0, 1], default 0.5
    tol : Positive real, default 1e-8
        Convergence threshold on
        the largest change of :math:`\rho`.
    max_iter : Positive integer, default 20000
    seed
        Default value None. Seed of the random initial moments.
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
