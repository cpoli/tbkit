r"""
Superconductivity in the Bogoliubov-de Gennes (BdG) formalism. With a
pairing term :math:`\sum_{ij}\Delta_{ij}c^\dagger_ic^\dagger_j + h.c.`,
the Hamiltonian is :math:`\frac12\Psi^\dagger H_{BdG}\Psi` in the Nambu
basis :math:`\Psi = (c_1, \dots, c_N, c_1^\dagger, \dots, c_N^\dagger)^T`,

.. math::

    H_{BdG} = \begin{pmatrix} h - \mu & \Delta \\ \Delta^\dagger & -(h-\mu)^T \end{pmatrix}\, ,

with :math:`\Delta^T = -\Delta` (Fermi statistics). Its spectrum is
symmetric, :math:`\pm E_n`, by the particle-hole symmetry
:math:`\tau_x H_{BdG}^*\tau_x = -H_{BdG}`; the quasiparticle energies are
the :math:`E_n \ge 0`, and a zero mode is a Majorana mode. Real-space
models come from *bdg_ham*, periodic ones from *bdg_kspace* (a
:class:`tbkit.kspace.KSpace` with the holes as extra orbitals, so its bands,
Berry phases, *finite_ham*, ... all apply).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sparse
from scipy.sparse.linalg import LinearOperator, eigsh

import tbkit.error_handling as error_handling
from tbkit.lattice import Lattice


def bdg_ham(ham, pairing, mu: float = 0.) -> sparse.csr_matrix:
    r'''
    Get the real-space BdG Hamiltonian (see the module docstring).

    Parameters
    ----------
    ham : Square Hermitian matrix, shape (N, N) (e.g. *System.ham*)
    pairing
        Square antisymmetric matrix, shape (N, N): :math:`\Delta`
        (see *pairing_bonds*, *pairing_s_wave*).
    mu : Real number, default 0
        Chemical potential.

    Returns
    -------
    ham_bdg : Sparse CSR matrix, shape (2N, 2N)
    '''
    h = sparse.csr_matrix(ham, dtype='c16')
    delta = sparse.csr_matrix(pairing, dtype='c16')
    error_handling.square_matrix(h, 'ham')
    error_handling.hermitian(h)
    error_handling.pairing(delta, h.shape[0])
    error_handling.real_number(mu, 'mu')
    h = h - mu * sparse.identity(h.shape[0], dtype='c16', format='csr')
    return sparse.csr_matrix(sparse.bmat([[h, delta], [delta.conj().T, -h.T]]))


def pairing_bonds(sys, delta: complex) -> sparse.csr_matrix:
    r'''
    Get a p-wave (odd) pairing on the bonds of *sys.hop*:
    :math:`\Delta_{ij} = \Delta`, :math:`\Delta_{ji} = -\Delta` for every
    stored hopping :math:`i\to j` (oriented as *System.set_hopping* stores
    them: angle in :math:`[0, 180)`). On a chain it is Kitaev's
    :math:`\Delta\,c^\dagger_jc^\dagger_{j+1}`.

    Parameters
    ----------
    sys : **System** instance, with hoppings
    delta : Complex number
        :math:`\Delta`.

    Returns
    -------
    pairing : Sparse CSR matrix, shape (sites, sites)
    '''
    error_handling.empty_hop(sys.hop)
    error_handling.number(delta, 'delta')
    i, j = sys.hop['i'].astype(int), sys.hop['j'].astype(int)
    n = sys.lat.sites
    vals = np.full(len(i), delta, dtype='c16')
    return sparse.csr_matrix((np.concatenate([vals, -vals]), (np.concatenate([i, j]), np.concatenate([j, i]))),
                                      shape=(n, n))


def pairing_s_wave(n_sites: int, delta: complex) -> sparse.csr_matrix:
    r'''
    Get an onsite singlet (s-wave) pairing
    :math:`\Delta\sum_i c^\dagger_{i\uparrow}c^\dagger_{i\downarrow} + h.c.`
    for a spinful model with rows ordered site by site, spin up then down
    (as *KSpace* with ``spin=True`` and *OrbitalSystem* with one orbital).

    Parameters
    ----------
    n_sites : Positive integer
        Number of sites.
    delta : Complex number
        :math:`\Delta`.

    Returns
    -------
    pairing : Sparse CSR matrix, shape (2 n_sites, 2 n_sites)
    '''
    error_handling.positive_int(n_sites, 'n_sites')
    error_handling.number(delta, 'delta')
    block = np.array([[0., delta], [-delta, 0.]], dtype='c16')
    return sparse.csr_matrix(sparse.kron(sparse.identity(n_sites), block))


def bdg_kspace(ks, pairing: list[dict], mu: float = 0.):
    r'''
    Get the BdG Bloch Hamiltonian of a periodic model,

    .. math::

        H_{BdG}(\mathbf{k}) = \begin{pmatrix} h(\mathbf{k})-\mu & \Delta(\mathbf{k}) \\
        \Delta(\mathbf{k})^\dagger & -[h(-\mathbf{k})-\mu]^T\end{pmatrix}\, ,\qquad
        \Delta(\mathbf{k}) = \sum_{\mathbf{R}}\Delta_{ij}(\mathbf{R})\,e^{i\mathbf{k}\cdot\mathbf{R}}\, ,

    as a new **KSpace** whose orbitals are those of *ks* (particles,
    ``0 ... norb-1``) followed by their holes (``norb ... 2 norb-1``, at the
    same positions). Each pairing :math:`\Delta\,c^\dagger_{i,\mathbf{0}}c^\dagger_{j,\mathbf{R}} + h.c.`
    enters antisymmetrized, :math:`\Delta_{ij}(\mathbf{R}) = -\Delta_{ji}(-\mathbf{R})`.

    Parameters
    ----------
    ks : **KSpace** instance (Hermitian, orthogonal basis)
    pairing
        List of dictionaries with keys ('i', 'j', 'R', 'delta'):
        orbital indices of *ks* (``0 ... norb-1``; with ``spin=True``,
        ``2*site + spin``), lattice vector, amplitude.
    mu : Real number, default 0
        Chemical potential.

    Returns
    -------
    ks_bdg : **KSpace** instance, 2 norb orbitals

    Examples
    --------
    Example usage::

        # Kitaev chain: E(k) = +-sqrt((2t cos k - mu)^2 + 4 Delta^2 sin^2 k)
        chain = KSpace(lattices.chain())
        chain.set_hopping([{'i': 0, 'j': 0, 'R': (1,), 't': t}])
        kit = bdg_kspace(chain, [{'i': 0, 'j': 0, 'R': (1,), 'delta': delta}], mu=mu)
    '''
    from tbkit.kspace import KSpace
    error_handling.hermitian_kspace(ks.is_hermitian(), ks._overlap_hop)
    error_handling.pairing_kspace(pairing, ks.norb, ks.dim)
    error_handling.real_number(mu, 'mu')
    norb = ks.norb
    tau = ks.orbital_positions()
    tags = np.repeat(ks.tags, 2) if ks.spin else ks.tags
    cell = [{'tag': str(t), 'r0': tuple(float(c) for c in r)} for t, r in zip(tags, tau)]
    new = KSpace(Lattice(unit_cell=cell + [dict(c) for c in cell], prim_vec=ks.lat.prim_vec))
    h0 = np.diag(ks.onsite) + ks._onsite_offdiag - mu * np.eye(norb)
    new.onsite = np.concatenate([np.diag(h0), -np.diag(h0)]).astype('c16')
    off = h0 - np.diag(np.diag(h0))
    new._onsite_offdiag = np.block([[off, np.zeros((norb, norb))], [np.zeros((norb, norb)), -off.T]]).astype('c16')
    hops = [(i, j, R, t) for i, j, R, t in ks._hop]
    hops += [(j + norb, i + norb, -R, -t) for i, j, R, t in ks._hop]
    for dic in pairing:
        R = np.zeros(ks.space_dim)
        for n, a in zip(dic['R'], ks.lat.prim_vec):
            R += n * np.array(a)
        i, j, d = dic['i'], dic['j'], complex(dic['delta'])
        hops += [(i, j + norb, R, d), (j, i + norb, -R, -d),
                     (j + norb, i, -R, np.conj(d)), (i + norb, j, R, -np.conj(d))]
    new._hop = hops
    return new


def particle_hole(n: int) -> NDArray[np.float64]:
    r'''
    Get the unitary part :math:`\tau_x` of the BdG particle-hole symmetry
    :math:`C = \tau_x\mathcal{K}` (:math:`C^2 = +1`), for *n* particle
    orbitals: pass it to *KSpace.symmetry_error* (``antiunitary=True``,
    ``anti=True``) or *KSpace.tenfold_class* (``particle_hole=``).

    Parameters
    ----------
    n : Positive integer
        Number of particle orbitals.

    Returns
    -------
    tau_x : Real ndarray, shape (2n, 2n)
    '''
    error_handling.positive_int(n, 'n')
    return np.kron(np.array([[0., 1.], [1., 0.]]), np.eye(n))


def pfaffian(a) -> complex:
    r'''
    Get the Pfaffian of an antisymmetric matrix,
    :math:`\mathrm{Pf}(A)^2 = \det A`, by the Parlett-Reid reduction to
    tridiagonal form with pivoting (Wimmer, ACM Trans. Math. Softw. 38, 30
    (2012)). For a 2x2 block :math:`\begin{pmatrix}0 & a\\ -a & 0\end{pmatrix}`
    it is :math:`a`; it is 0 for an odd dimension.

    Parameters
    ----------
    a : Square antisymmetric matrix, shape (n, n)

    Returns
    -------
    pf : Complex number (a float for a real matrix)
    '''
    real = not np.iscomplexobj(a)
    a = np.array(a, dtype='c16')
    error_handling.square_matrix(a, 'a')
    error_handling.antisymmetric(a)
    n = len(a)
    if n % 2:
        return 0.
    pf = 1. + 0j
    for k in range(0, n - 1, 2):
        # bring the largest entry of column k below the diagonal to row k + 1
        p = k + 1 + int(np.argmax(np.abs(a[k + 1:, k])))
        if p != k + 1:
            a[[k + 1, p], :] = a[[p, k + 1], :]
            a[:, [k + 1, p]] = a[:, [p, k + 1]]
            pf = -pf
        if a[k + 1, k] == 0.:
            return 0.
        pf *= a[k, k + 1]
        if k + 2 < n:
            tau = a[k, k + 2:] / a[k, k + 1]
            a[k + 2:, k + 2:] += np.outer(tau, a[k + 2:, k + 1]) - np.outer(a[k + 2:, k + 1], tau)
    return float(pf.real) if real else complex(pf)


def majorana_number(ks) -> int:
    r'''
    Get Kitaev's Majorana number of a BdG model (Kitaev, Physics-Uspekhi
    44, 131 (2001)): the product, over the time-reversal-invariant momenta
    :math:`\Gamma_i`, of the signs of the Pfaffians of the Hamiltonian in
    the Majorana basis,

    .. math::

        \mathcal{M} = \prod_i \mathrm{sign}\,\mathrm{Pf}\,A(\Gamma_i)\, ,\qquad
        A = -i\,U H_{BdG} U^\dagger\, ,\qquad
        U = \frac{1}{\sqrt2}\begin{pmatrix}1 & 1\\ -i & i\end{pmatrix}\, ,

    :math:`U` taking the Nambu spinor :math:`(c, c^\dagger)` to the Majorana
    operators :math:`(c + c^\dagger, -i(c - c^\dagger))`. Particle-hole
    symmetry makes :math:`A(\Gamma_i)` real and antisymmetric. In 1D,
    :math:`\mathcal{M} = \mathrm{sign}\,\mathrm{Pf}A(0)\,\mathrm{Pf}A(\pi) = -1`
    in the topological phase (a Majorana zero mode at each end of an open
    chain), +1 in the trivial one: the :math:`\mathbb{Z}_2` invariant of
    class D. In 2D the product over the four momenta is
    :math:`(-1)^C`, the parity of the Chern number (Ghosh et al., Phys. Rev.
    B 82, 184525 (2010)). The invariant changes only where the gap closes
    at one of the :math:`\Gamma_i`.

    Parameters
    ----------
    ks
        **KSpace** instance of a BdG model, 2n orbitals: n particles
        then their n holes (see *bdg_kspace*).

    Returns
    -------
    m : Integer, -1 (topological) or +1 (trivial)
    '''
    from tbkit.kspace import KSpace
    error_handling.kspace(ks, KSpace)
    error_handling.bdg_orbitals(ks.norb)
    n = ks.norb // 2
    u = np.kron(np.array([[1., 1.], [-1j, 1j]]) / np.sqrt(2), np.eye(n))
    sign = 1
    for k in ks._trims():
        a = -1j * u @ ks.get_ham(k) @ u.conj().T
        error_handling.majorana_form(a)
        pf = pfaffian(a.real)
        error_handling.gapped_trim(pf)
        sign *= int(np.sign(pf))
    return sign


class GapResult():
    r'''
    Self-consistent s-wave pairing of *s_wave_gap*.

    Attributes
    ----------
    delta : Complex ndarray
        Gap :math:`\Delta_i` on every site.
    energies : Real ndarray, shape (2N,)
        Spectrum of the reduced BdG
        Hamiltonian (symmetric, :math:`\pm E_n`).
    states : Complex ndarray, shape (2N, 2N)
        Its eigenvectors
        :math:`(u_n, v_n)` (columns).
    iterations : Integer
        Number of iterations.
    '''

    def __init__(self, delta, energies, states, iterations) -> None:
        self.delta = delta
        self.energies = energies
        self.states = states
        self.iterations = iterations

    @property
    def mean_gap(self) -> float:
        r'''
        Average :math:`|\Delta_i|` over the sites.
        '''
        return float(np.mean(np.abs(self.delta)))


def s_wave_gap(
    ham, V: float | NDArray, mu: float = 0., temperature: float = 0., delta0: complex | NDArray = 0.1,
    mixing: float = 1., tol: float = 1e-8, max_iter: int = 10000,
) -> GapResult:
    r'''
    Solve the real-space gap equation of an s-wave superconductor
    self-consistently (the attractive Hubbard model
    :math:`-\sum_iV_in_{i\uparrow}n_{i\downarrow}` in the BCS mean-field
    approximation, de Gennes 1966). For a spin-independent *ham* the singlet
    BdG Hamiltonian reduces to the Nambu basis
    :math:`(c_{i\uparrow}, c^\dagger_{i\downarrow})`,

    .. math::

        H = \begin{pmatrix} h-\mu & \Delta\\ \Delta^* & -(h-\mu)^*\end{pmatrix}\, ,
        \qquad \Delta = \mathrm{diag}(\Delta_i)\, ,

    whose eigenvectors :math:`(u_n, v_n)`, :math:`E_n > 0`, give the gap
    equation

    .. math::

        \Delta_i = V_i\,\langle c_{i\downarrow}c_{i\uparrow}\rangle
        = V_i\sum_{E_n>0}u_n(i)\,v_n^*(i)\tanh\frac{E_n}{2T}\, ,

    solved by Newton's method until self-consistent. On a clean lattice
    it is the BCS gap equation :math:`1 = \frac{V}{N}\sum_{\mathbf{k}}
    \tanh(E_{\mathbf{k}}/2T)/2E_{\mathbf{k}}`, with
    :math:`\Delta(T_c) = 0` at :math:`T_c \approx \Delta(0)/1.764` at weak
    coupling. The chemical potential is fixed (the Hartree shift
    :math:`-V_in_i/2` is left out, i.e. absorbed in :math:`\mu`).

    Each Newton step takes the Jacobian of the gap map from the same
    eigenvectors (Daleckii-Krein) and solves for the step by GMRES, so it
    costs about one diagonalization, and a few steps converge even near
    :math:`T_c`, where plain iteration needs hundreds. The amplitude follows
    Newton's method in :math:`|\Delta|^2`, exact in the Ginzburg-Landau
    limit. Since :math:`\Delta = 0` is always a solution, Newton is taken
    only above the gap (where the map shrinks it) or where the steps
    contract, and a step that halves the gap only if the normal state is
    stable; elsewhere the growth of the map is extrapolated.

    Parameters
    ----------
    ham : Square Hermitian matrix, (N, N), spin independent (e.g. *System.ham*)
    V : Positive real, or array of N non-negative reals
        Attraction.
    mu : Real number, default 0
        Chemical potential.
    temperature : Positive real or zero, default 0
    delta0 : Number, or array of N numbers, default 0.1
        Initial gap.
    mixing : Real in (0, 1]
        Default value 1. Damps the steps taken while the gap grows towards
        its solution (from a small *delta0*).
    tol : Positive real, default 1e-8
        Convergence threshold
        on the largest change of :math:`\Delta_i`.
    max_iter : Positive integer, default 10000
        Largest number of diagonalizations (*GapResult.iterations*).

    Returns
    -------
    result : :class:`GapResult`
    '''
    h = ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)
    error_handling.square_matrix(h, 'ham')
    error_handling.hermitian_dense(h)
    n = len(h)
    error_handling.interaction(V, n)
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.pairing_amplitudes(delta0, n)
    error_handling.mixing(mixing)
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    V = np.broadcast_to(np.asarray(V, dtype='f8'), (n,))
    delta = np.broadcast_to(np.asarray(delta0, dtype='c16'), (n,))
    # a real ham and gap keep the BdG matrix real symmetric, and its eigh is
    # several times faster; the gap (u v^* summed per level) is gauge invariant
    real = not (np.iscomplexobj(h) and h.imag.any()) and not delta.imag.any()
    dtype = 'f8' if real else 'c16'
    delta = (delta.real if real else delta).copy()
    xi = (h.real if real else h).astype(dtype) - mu * np.eye(n)
    big = np.zeros((2 * n, 2 * n), dtype)
    big[:n, :n], big[n:, n:] = xi, -xi.conj()
    diag = np.arange(n)
    # Newton's method on G(Delta) - Delta, G = V F, in real coordinates
    # (G is not complex-analytic): G' comes from the same eigenvectors, so a
    # Newton step costs about one plain iteration and converges quadratically
    pack = (lambda d: d) if real else (lambda d: np.concatenate([d.real, d.imag]))
    unpack = (lambda x: x) if real else (lambda x: x[:n] + 1j * x[n:])
    x, res_old, stable = pack(delta), 0., None
    for it in range(1, max_iter + 1):
        delta = unpack(x)
        big[diag, diag + n] = delta
        big[diag + n, diag] = delta.conj()
        en, vec = np.linalg.eigh(big)
        pos = en > 0
        weight = np.tanh(en[pos] / (2 * temperature)) if temperature > 0 else np.ones(pos.sum())
        new = V * np.einsum('in,in,n->i', vec[:n, pos], vec[n:, pos].conj(), weight)
        if np.max(np.abs(new - delta)) < tol:
            break
        res, grow = pack(new) - x, np.linalg.norm(new) / np.linalg.norm(x)
        # Newton where it cannot fall back to the normal state Delta = 0:
        # above the root (G shrinks Delta) or where the steps contract
        if grow <= 1 or np.linalg.norm(res) < res_old:
            dF = _gap_derivative(en, vec, temperature)
            step = _gmres(lambda p: pack(V * dF(unpack(p))) - p, -res, min(0.1, np.linalg.norm(res)))
            # G = Delta phi(|Delta|^2) with phi nearly linear in |Delta|^2 (Ginzburg-Landau):
            # take the amplitude from Newton's method in |Delta|^2, exact in that limit
            c = x @ step / (x @ x)
            norm2 = (1 + 3 * c) / (1 + c) * (x @ x)
            trial = x + step
            if 1 + c > 0 and norm2 > 0:
                trial *= np.sqrt(norm2) / np.linalg.norm(trial)
            # a step towards Delta = 0 is only right if the normal state is stable
            if np.linalg.norm(trial) < np.linalg.norm(x) / 2 and stable is None:
                stable = _normal_state_stable(xi, V, temperature, pack, unpack)
            x = trial if np.linalg.norm(trial) >= np.linalg.norm(x) / 2 or stable else pack(new)
        else:
            # running away from Delta = 0: extrapolate the growth (overshooting
            # the root is harmless, Newton converges from above)
            x = x + mixing * (grow * pack(new) - x)
        res_old = np.linalg.norm(res)
    else:
        error_handling.converged(False, 's_wave_gap')
    return GapResult(new.astype('c16'), en, vec.astype('c16'), it)


def _normal_state_stable(xi, V, temperature, pack, unpack) -> bool:
    """
    Whether the normal state Delta = 0 is a stable fixed point of the gap map:
    the pair susceptibility V F'(0) (from the eigenvectors of xi, with which the
    BdG matrix is block diagonal at Delta = 0) has all eigenvalues below 1.
    """
    n = len(xi)
    e, w = np.linalg.eigh(xi)
    # F'(0) d = chi d: electron level a paired with hole level b, Daleckii-Krein
    f = np.tanh(e / (2 * temperature)) if temperature > 0 else np.sign(e)
    slope = (1 - f ** 2) / (2 * temperature) if temperature > 0 else np.zeros_like(e)
    total = e[:, None] + e[None, :]
    close = np.abs(total) < 1e-8
    k = np.where(close, (slope[:, None] + slope[None, :]) / 2, (f[:, None] + f[None, :]) / np.where(close, 1., total))

    def dF(d):
        return 0.5 * np.sum((w @ (k * ((w.conj().T * d) @ w.conj()))) * w, axis=1)

    # V F'(0) is similar to the symmetric sqrt(V) F'(0) sqrt(V)
    root = np.tile(np.sqrt(V), len(pack(V)) // n)
    op = LinearOperator((len(root), len(root)), lambda p: root * pack(dF(unpack(root * p.ravel()))), dtype='f8')
    return bool(eigsh(op, k=1, which='LA', v0=np.ones(len(root)), tol=1e-6, return_eigenvectors=False)[0] < 1)


def _gap_derivative(en, vec, temperature):
    r'''
    Derivative of the pair amplitude
    :math:`F_i = \frac12[\tanh(H/2T)]_{i,N+i}` (:math:`\mathrm{sign}\,H` at
    :math:`T = 0`; the sum over :math:`E_n > 0` of *s_wave_gap* by
    particle-hole symmetry) along a change :math:`\delta\Delta` of the gap,
    from the eigenpairs of :math:`H` (Daleckii-Krein):
    :math:`\delta f(H) = U[f^{[1]}(E_m, E_n)\circ U^\dagger\delta HU]U^\dagger`.

    Returns
    -------
    dF : Function of :math:`\delta\Delta` (shape (N,)), giving :math:`\delta F`
    '''
    n = len(en) // 2
    f = np.tanh(en / (2 * temperature)) if temperature > 0 else np.sign(en)
    slope = (1 - f ** 2) / (2 * temperature) if temperature > 0 else np.zeros_like(en)
    gap = en[:, None] - en[None, :]
    close = np.abs(gap) < 1e-8
    k = np.where(close, (slope[:, None] + slope[None, :]) / 2,
                  (f[:, None] - f[None, :]) / np.where(close, 1., gap))
    ua, ub = vec[:n], vec[n:]

    def dF(d):
        w = (ua.conj().T * d) @ ub
        return 0.5 * np.sum((ua @ (k * (w + w.conj().T))) * ub.conj(), axis=1)
    return dF


def _gmres(apply, b, rtol: float, max_dim: int = 40):
    r'''
    Solve :math:`Ax = b` (real) by GMRES without restart, to the relative
    residual *rtol* or *max_dim* Krylov vectors: the inexact Newton steps of
    *s_wave_gap*.
    '''
    beta = np.linalg.norm(b)
    q = np.zeros((min(max_dim, len(b)) + 1, len(b)))
    hess = np.zeros((len(q), len(q) - 1))
    q[0] = b / beta
    for j in range(len(q) - 1):
        w = apply(q[j])
        for i in range(j + 1):  # modified Gram-Schmidt
            hess[i, j] = q[i] @ w
            w = w - hess[i, j] * q[i]
        hess[j + 1, j] = np.linalg.norm(w)
        rhs = np.zeros(j + 2)
        rhs[0] = beta
        y = np.linalg.lstsq(hess[:j + 2, :j + 1], rhs, rcond=None)[0]
        if np.linalg.norm(hess[:j + 2, :j + 1] @ y - rhs) <= rtol * beta or hess[j + 1, j] < 1e-14 * beta:
            break
        q[j + 1] = w / hess[j + 1, j]
    return q[:j + 1].T @ y


def superfluid_weight(
    ks, delta: complex | NDArray, mu: float = 0., nk: int | tuple[int, ...] = 60,
    temperature: float = 0., dq: float = 1e-3,
) -> NDArray[np.float64]:
    r'''
    Get the superfluid weight of an s-wave superconductor,
    :math:`D_{\mu\nu} = \partial^2\Omega/\partial A_\mu\partial A_\nu` at
    :math:`\mathbf{A} = 0` (:math:`\hbar = e = 1`): the curvature of the
    grand potential per unit volume in a uniform vector potential, which
    gives the supercurrent :math:`j_\mu = -D_{\mu\nu}A_\nu` (London). *ks* is
    the spin-up model; the spin-down electrons are its time-reversed
    partners, :math:`h_\downarrow(\mathbf{k}) = h(-\mathbf{k})^*`, so the
    Kramers pairs :math:`(\mathbf{k}\uparrow, -\mathbf{k}\downarrow)` pair
    even when *ks* is a Chern band (for real hoppings, the spin-independent
    model). In the Nambu basis
    :math:`(c_{\mathbf{k}\uparrow}, c^\dagger_{-\mathbf{k}\downarrow})`,

    .. math::

        H_{\mathbf{A}}(\mathbf{k}) = \begin{pmatrix} h_{\mathbf{A}}(\mathbf{k})-\mu & \Delta \\
        \Delta^* & -[h_{-\mathbf{A}}(\mathbf{k})-\mu]\end{pmatrix}\, ,\qquad
        \Omega(\mathbf{A}) = \frac{1}{N_kV}\sum_{\mathbf{k}}\Big[\mathrm{Tr}\,
        [h_{-\mathbf{A}}(\mathbf{k})-\mu] - T\sum_n\ln\big(1 + e^{-E_n/T}\big)\Big]\, ,

    with :math:`h_{\mathbf{A}}` the Peierls Hamiltonian of
    *get_ham_peierls* (phases on the bond vectors, orbital positions
    included), :math:`\Delta = \mathrm{diag}(\Delta_i)` the onsite pairing,
    :math:`E_n` the eigenvalues and :math:`V` the cell volume.
    :math:`\Delta` is held fixed (not re-solved in the field), which is
    exact when symmetry fixes it, e.g. uniform pairing. The derivatives are
    central differences in :math:`\mathbf{A}`.

    For a dispersive band it is the conventional :math:`n/m`. For an
    isolated flat band at filling :math:`\nu`, with uniform :math:`\Delta`
    small compared to the band gaps, there is no dispersion, and
    :math:`D` is purely geometric (Peotta and Törmä, Nat. Commun. 6, 8944
    (2015)),

    .. math::

        D_{\mu\nu} = 8\Delta\sqrt{\nu(1-\nu)}\int\frac{d^d\mathbf{k}}{(2\pi)^d}\,g_{\mu\nu}(\mathbf{k})
        \, ,\qquad \mathrm{Tr}\,D \ge \frac{4\Delta}{\pi}\sqrt{\nu(1-\nu)}\,|C|\ \ (2D)\, ,

    with :math:`g` the quantum metric of the band (see
    *KSpace.quantum_geometric_tensor*) and :math:`C` its Chern number.

    Parameters
    ----------
    ks : **KSpace** instance (Hermitian, orthogonal basis, spinless)
        Spin-up model.
    delta : Number, or array of norb numbers
        Onsite pairing :math:`\Delta_i`.
    mu : Real number, default 0
        Chemical potential.
    nk : Positive integer, or tuple of *dim* positive integers, default 60
        k-mesh (see *mesh_grid*).
    temperature : Positive real or zero, default 0
    dq : Positive real, default 1e-3
        Finite-difference step in :math:`\mathbf{A}`.

    Returns
    -------
    D : Real ndarray, shape (dim, dim), in the k coordinates of *get_ham*

    Examples
    --------
    Example usage::

        # BCS chain: D = (1/2 pi) int dk 2t cos k (1 - xi/E)
        chain = KSpace(lattices.chain())
        chain.set_hopping([{'i': 0, 'j': 0, 'R': (1,), 't': -1.}])
        d = superfluid_weight(chain, 0.2, mu=-0.5)
    '''
    from tbkit.kspace import KSpace
    error_handling.kspace(ks, KSpace)
    error_handling.hermitian_kspace(ks.is_hermitian(), ks._overlap_hop)
    error_handling.spin_up_model(ks.spin)
    error_handling.pairing_amplitudes(delta, ks.norb, 'delta')
    error_handling.real_number(mu, 'mu')
    error_handling.nk(nk, ks.dim)
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_real(dq, 'dq')
    n, dim = ks.norb, ks.dim
    k_cart = ks.mesh_grid(nk)[1] @ ks.k_basis.T
    diag = np.arange(n)
    pair = np.broadcast_to(np.asarray(delta, dtype='c16'), (n,))
    volume = (2 * np.pi) ** dim / abs(np.linalg.det(ks.rec_vec_k))

    def omega(q):
        A = ks.k_basis @ q
        hole = ks._bloch_ham(k_cart, A=-A) - mu * np.eye(n)
        big = np.zeros((len(k_cart), 2 * n, 2 * n), 'c16')
        big[:, :n, :n] = ks._bloch_ham(k_cart, A=A) - mu * np.eye(n)
        big[:, n:, n:] = -hole
        big[:, diag, diag + n] = pair
        big[:, diag + n, diag] = pair.conj()
        en = np.linalg.eigvalsh(big)
        free = (-temperature * np.logaddexp(0., -en / temperature) if temperature > 0
                   else np.minimum(en, 0.))
        return (np.trace(hole, axis1=1, axis2=2).real.sum() + free.sum()) / (len(k_cart) * volume)

    step = dq * np.eye(dim)
    w0 = omega(np.zeros(dim))
    d = np.zeros((dim, dim))
    for a in range(dim):
        d[a, a] = (omega(step[a]) - 2 * w0 + omega(-step[a])) / dq ** 2
        for b in range(a):
            d[a, b] = d[b, a] = (omega(step[a] + step[b]) - omega(step[a] - step[b])
                                      - omega(step[b] - step[a]) + omega(-step[a] - step[b])) / (4 * dq ** 2)
    return d
