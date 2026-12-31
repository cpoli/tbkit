r"""
Quantum transport through a finite Tight-Binding device attached to
semi-infinite leads: the Landauer-Buttiker picture, in which the (linear,
zero-temperature) conductance between two leads is the transmission
probability at the Fermi energy,

.. math::

    G = \frac{e^2}{h}\,T(E_F)\, ,\qquad
    T(E) = \mathrm{Tr}\left[\Gamma_{out}\,G^r\,\Gamma_{in}\,G^a\right]\, ,

(the Caroli formula) with :math:`G^r = [E + i\eta - H - \sum_l\Sigma_l]^{-1}`
the device's retarded Green's function, :math:`\Sigma_l` the self-energy of
lead :math:`l` and :math:`\Gamma_l = i(\Sigma_l - \Sigma_l^\dagger)`.

A lead is a semi-infinite repetition of a unit cell with Hamiltonian
:math:`h_0`, each cell coupled to the next one (away from the device) by
:math:`v`; its surface cell is coupled to some device sites by
:math:`\tau`. Its surface Green's function comes from the decimation
algorithm of Lopez Sancho, Lopez Sancho and Rubio (J. Phys. F 15, 851
(1985)), and :math:`\Sigma = \tau\, g_s\,\tau^\dagger`.

Examples
--------
Example usage::

    # a perfect chain of 10 sites between two chain leads: T = 1 in the band
    tr = Transport(sys.ham)
    h0, v = np.zeros((1, 1)), np.ones((1, 1))
    tr.add_lead(h0, v, coupling=np.ones((1, 1)), sites=[0])
    tr.add_lead(h0, v, coupling=np.ones((1, 1)), sites=[9])
    T = tr.transmission(np.linspace(-1.9, 1.9, 50))

*Transport.attach_lead* builds the coupling and finds the device sites
itself, from a lead given as a 1D *KSpace* model placed in the device's
coordinates (e.g. ``tr.attach_lead(sys, strip, 1)``).

*Transport.smatrix* gives the scattering matrix itself. It uses the exact
propagating and evanescent modes of the leads (*lead_modes*, with no
broadening) and one sparse factorization of the device per energy (the
formulation of Groth et al. 2014, as in Kwant). *Transport.wave_function*
and *Transport.ldos* give the scattering states and the local density of
states they carry. *Transport.transmission* uses the scattering matrix by
default. *Transport.bound_states* gives the states that no lead feeds
(impurity levels, Andreev levels).

With more leads, *Transport.conductance_matrix* and
*four_terminal_resistance* solve the Landauer-Buttiker equations (Hall
bars); *bond_currents* and *local_currents* map the current;
*transmission_eigenvalues*, *shot_noise* and *fano_factor* give the shot
noise. By default they too come from the scattering matrix and the
scattering states, on the same sparse factorization. *RecursiveTransport* computes the two-terminal transmission of long
quasi-1D devices slice by slice (recursive Green's function), without
inverting the whole device.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, NamedTuple, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.linalg as LA
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import tbkit.error_handling as error_handling
from tbkit.system import _window_pairs

_MUMPS: list = []  # [the python-mumps module, or None without it], once looked for
_MUMPS_LOCK = threading.Lock()  # MUMPS is not thread-safe: one call at a time
_MUMPS_WIDTH = 50  # orbitals of the widest lead from which solver 'auto' takes MUMPS
_POOL = threading.local()  # .active is set in the threads of _EnergyWorkers._map
_SCHUR_FILL = 64  # largest Schur complement of _mumps_schur, in entries per unknown
_SCHUR_GROWTH = 1e3  # largest Schur entry, over the largest of the matrix, that is trusted

_BOUND_DENSE = 300  # unknowns up to which _BoundProblem.null uses a dense SVD

_T = TypeVar('_T')

def surface_green(
    h0: ArrayLike, v: ArrayLike, energy: float, eta: float = 1e-9, tol: float = 1e-12,
    max_iter: int = 10000,
) -> NDArray[np.complex128]:
    r'''
    Get the surface Green's function of a semi-infinite lead: cells
    :math:`0, 1, 2, \dots`, with :math:`H_{nn} = h_0` and
    :math:`H_{n,n+1} = v`, :math:`H_{n+1,n} = v^\dagger`, by the
    Lopez Sancho-Rubio decimation (each iteration doubles the number of
    cells accounted for, so it converges in a few tens of steps inside the
    bands, as :math:`\eta\to0^+`).

    Parameters
    ----------
    h0 : Square complex array
        Cell Hamiltonian.
    v : Square complex array, same shape
        Coupling of a cell to the next one.
    energy : Real number
        Energy.
    eta : Positive real, default 1e-9
        Broadening.
    tol : Positive real, default 1e-12
        Convergence threshold on
        the norm of the renormalized couplings.
    max_iter : Positive integer, default 10000

    Returns
    -------
    gs
        Complex ndarray, same shape as *h0*: :math:`g_s = [E+i\eta - h_0 - \Sigma_{bulk}]^{-1}`.
    '''
    h0 = np.atleast_2d(np.asarray(h0, dtype='c16'))
    v = np.atleast_2d(np.asarray(v, dtype='c16'))
    error_handling.lead(h0, v)
    error_handling.real_number(energy, 'energy')
    error_handling.positive_real(eta, 'eta')
    error_handling.positive_real(tol, 'tol')
    error_handling.positive_int(max_iter, 'max_iter')
    gs, _ = _green_surface_bulk(np.array([energy + 1j * eta]), h0, v, v.conj().T, tol, max_iter,
                                             'surface_green')
    return gs[0]


def _green_surface_bulk(
    z: NDArray[np.complex128], h0: NDArray[np.complex128], alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128], tol: float, max_iter: int, name: str,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r'''
    Private function. The surface and bulk Green's functions of one cell
    of the semi-infinite chain of *_decimation* (*h0*, *alpha*, *beta* of
    shape (m, m)) at the complex energies *z*, shapes (nz, m, m).

    The first decimation step inverts :math:`z - h_0`: at an energy equal to
    an eigenvalue of :math:`h_0` (E = 0 for a plain chain) that is
    :math:`\sim1/\eta`, and the precision is lost. Regrouping n = 1, 2 or 3
    cells into one (the same chain) moves those energies: at each energy,
    the best-conditioned grouping is used.
    '''
    m = len(h0)
    # Scaling cell n by r**n is a similarity transform that leaves the
    # Green's function of every cell unchanged: balancing the couplings of a
    # non-reciprocal chain keeps the renormalized ones from overflowing
    # (r = 1 when beta = alpha^dagger).
    n_a, n_b = np.linalg.norm(alpha), np.linalg.norm(beta)
    if n_a > 0 and n_b > 0:
        r = np.sqrt(n_b / n_a)
        alpha, beta = alpha * r, beta / r
    hermitian = np.array_equal(beta, alpha.conj().T) and np.array_equal(h0, h0.conj().T)
    groups, best, choice = [], None, np.zeros(len(z), int)
    for c, n in enumerate((1, 2, 3)):
        hn = (np.kron(np.eye(n), h0) + np.kron(np.eye(n, k=1), alpha)
               + np.kron(np.eye(n, k=-1), beta))
        an = np.kron(np.eye(n, k=1 - n), alpha)
        bn = np.kron(np.eye(n, k=n - 1), beta)
        groups.append((hn, an, bn))
        if hermitian:
            smin = np.min(np.abs(z[:, None] - np.linalg.eigvalsh(hn)), axis=1)
        else:
            smin = np.linalg.svd(z[:, None, None] * np.eye(n * m)[None] - hn, compute_uv=False)[:, -1]
        if best is None:
            best = smin
        else:
            better = smin > best * (1. + 1e-12)
            choice[better], best = c, np.where(better, smin, best)
    gs, gb = np.empty((len(z), m, m), 'c16'), np.empty((len(z), m, m), 'c16')
    for c, (hn, an, bn) in enumerate(groups):
        sel = choice == c
        if np.any(sel):
            s_, b_ = _decimation(z[sel], hn, an, bn, tol, max_iter, name)
            gs[sel], gb[sel] = s_[:, :m, :m], b_[:, :m, :m]
    return gs, gb


def _decimation(
    z: NDArray[np.complex128], h0: NDArray[np.complexfloating], alpha: NDArray[np.complexfloating],
    beta: NDArray[np.complexfloating], tol: float, max_iter: int, name: str,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r'''
    Private function. The Lopez Sancho-Rubio decimation of a semi-infinite
    chain of cells :math:`0, 1, 2, \dots` (:math:`H_{nn} = h_0`,
    :math:`H_{n,n+1} = \alpha`, :math:`H_{n+1,n} = \beta`, with
    :math:`\beta = \alpha^\dagger` unless the chain is non-reciprocal) at
    many complex energies *z* (shape (nz,)) at once; *h0*, *alpha* and *beta*
    have shape (m, m) or (nz, m, m). Used by *surface_green* and
    *KSpace.surface_spectral_function*, which validate the arguments. It
    stops when the renormalized couplings are below *tol* at every energy
    (a RuntimeError naming *name* after *max_iter* iterations).

    Returns
    -------
    gs : Complex ndarray, shape (nz, m, m)
        Surface Green's function (cell 0).
    gb : Complex ndarray, shape (nz, m, m)
        Bulk Green's function
        (one cell of the infinite chain).
    '''
    m = h0.shape[-1]
    zi = np.asarray(z, dtype='c16')[:, None, None] * np.eye(m)[None]
    eps_s = np.broadcast_to(h0, zi.shape).astype('c16')
    eps = eps_s.copy()
    alpha = np.broadcast_to(alpha, zi.shape).astype('c16')
    beta = np.broadcast_to(beta, zi.shape).astype('c16')
    for _ in range(max_iter):
        g = np.linalg.inv(zi - eps)
        ag, bg = alpha @ g, beta @ g
        eps_s = eps_s + ag @ beta
        eps = eps + ag @ beta + bg @ alpha
        alpha, beta = ag @ alpha, bg @ beta
        if np.all(np.linalg.norm(alpha, axis=(1, 2)) + np.linalg.norm(beta, axis=(1, 2)) < tol):
            break
    else:
        error_handling.converged(False, name)
    return np.linalg.inv(zi - eps_s), np.linalg.inv(zi - eps)


def lead_from_kspace(ks, direction: int = 1) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r'''
    Get the cell Hamiltonian :math:`h_0` and coupling :math:`v` of a lead
    from a 1D periodic model (e.g. a ribbon, see *kspace.ribbon*), whose
    hoppings reach at most the neighbouring cells.

    Parameters
    ----------
    ks : **KSpace** instance, 1D
    direction : +1 or -1, default 1
        Direction, along the
        model's primitive vector, in which the lead extends away from the
        device: :math:`v` gathers the hoppings to the cell at
        :math:`\mathbf{R} = \pm\mathbf{a}_1`.

    Returns
    -------
    h0 : Complex ndarray, shape (norb, norb)
    v : Complex ndarray, shape (norb, norb)
    '''
    error_handling.dim_exact(ks.dim, 1)
    error_handling.lead_direction(direction)
    h0 = np.diag(ks.onsite).astype('c16') + ks._onsite_offdiag
    v = np.zeros((ks.norb, ks.norb), 'c16')
    for i, j, (n,), t in ks._hop_cells():
        error_handling.nearest_cells(n)
        if n == 0:
            h0[i, j] += t
        elif n == direction:
            v[i, j] += t
    return h0, v


class LeadModes(NamedTuple):
    r'''
    The propagating modes of a lead at one energy (see *lead_modes*):
    the incoming ones first (moving towards the device, velocity < 0), then
    the outgoing ones, each group by block of the conservation law, then in
    increasing momentum.

    * **wave_functions** -- Complex ndarray, shape (m, n_modes). Mode :math:`\phi`
      on the lead's surface cell: cell :math:`n` carries :math:`\lambda^n\phi`,
      with :math:`\lambda = e^{ik}`. Normalized to unit current.
    * **momenta** -- Real ndarray, shape (n_modes,). :math:`k` in :math:`(-\pi, \pi]`.
    * **velocities** -- Real ndarray, shape (n_modes,). :math:`dE/dk`,
      positive away from the device.
    * **blocks** -- Integer ndarray, shape (n_modes,). The block of the
      conservation law each mode belongs to: the index of its eigenvalue,
      in increasing order (all 0 without a conservation law).
    '''
    wave_functions: NDArray[np.complex128]
    momenta: NDArray[np.float64]
    velocities: NDArray[np.float64]
    blocks: NDArray[np.int64]


def lead_modes(
    h0: ArrayLike, v: ArrayLike, energy: float, conservation_law: ArrayLike | None = None,
) -> LeadModes:
    r'''
    Get the propagating modes of a semi-infinite lead (cells
    :math:`0, 1, 2, \dots` away from the device, :math:`H_{nn} = h_0`,
    :math:`H_{n,n+1} = v`) at one energy. A mode :math:`\psi_n = \lambda^n\phi`
    solves :math:`(E - h_0 - \lambda v - \lambda^{-1}v^\dagger)\phi = 0`, the
    generalized eigenproblem of the transfer matrix

    .. math::

        \begin{pmatrix} 0 & 1\\ -v^\dagger & E - h_0\end{pmatrix}
        \begin{pmatrix}\phi\\ \lambda\phi\end{pmatrix} = \lambda
        \begin{pmatrix} 1 & 0\\ 0 & v\end{pmatrix}
        \begin{pmatrix}\phi\\ \lambda\phi\end{pmatrix}\, ,

    solved as an ordinary eigenproblem when :math:`v` is well conditioned,
    and by the QZ algorithm otherwise, so that a singular :math:`v` is
    allowed (in real arithmetic for a real lead). The
    modes with :math:`|\lambda| = 1` propagate with the velocity
    :math:`dE/dk = -2\,\mathrm{Im}(\lambda\phi^\dagger v\phi)` (diagonalized
    within degenerate modes). There is no broadening :math:`\eta`, so the
    modes are exact up to the band edges.

    A *conservation_law* :math:`Q` (spin :math:`\sigma_z`, the electron-hole
    :math:`\tau_z` of a normal lead, a valley) commutes with :math:`h_0` and
    :math:`v`. The modes are then found in each eigenspace of :math:`Q`
    separately, so that every mode carries one of its eigenvalues, even
    when modes of different blocks are degenerate.

    Parameters
    ----------
    h0 : Square complex array, Hermitian
        Cell Hamiltonian.
    v : Square complex array, same shape
        Coupling of a cell to the
        next one, away from the device.
    energy : Real number
        Energy, not at a band edge of the lead.
    conservation_law : Hermitian complex array, shape of *h0*, or None, default None

    Returns
    -------
    modes : **LeadModes**: the wave functions, momenta, velocities and blocks
    '''
    h0 = np.atleast_2d(np.asarray(h0, dtype='c16'))
    v = np.atleast_2d(np.asarray(v, dtype='c16'))
    error_handling.lead(h0, v)
    error_handling.real_number(energy, 'energy')
    law = _law_blocks(h0, v, conservation_law)
    return _lead_modes(h0, v, float(energy), law)[0]


def _law_blocks(
    h0: NDArray[np.complex128], v: NDArray[np.complex128], law: ArrayLike | None,
) -> list[NDArray[np.complex128]] | None:
    r'''
    Private function. Validate a conservation law of a lead and return an
    orthonormal basis (shape (m, d)) of each of its eigenspaces, in
    increasing eigenvalue (None without a conservation law).
    '''
    if law is None:
        return None
    law = np.atleast_2d(np.asarray(law, dtype='c16'))
    error_handling.conservation_law(law, h0, v)
    w, u = np.linalg.eigh(law)
    breaks = np.flatnonzero(np.diff(w) > 1e-8 * max(1., np.max(np.abs(w)))) + 1
    return [u[:, g] for g in np.split(np.arange(len(w)), breaks)]


def _lead_modes(
    h0: NDArray[np.complex128], v: NDArray[np.complex128], energy: float,
    law: list[NDArray[np.complex128]] | None = None, tol: float = 1e-6,
) -> tuple[LeadModes, int, NDArray[np.complex128], NDArray[np.complex128]]:
    r'''
    Private function. The modes of a lead (see *lead_modes*), the number of
    incoming ones, and a basis of every solution that leaves the device or
    decays away from it: its values on cells 0 and 1, *u0* and *u1* of shape
    (m, m). Its first columns are the outgoing modes of *LeadModes*, the
    others span the evanescent modes (a Schur basis of the pencil, which
    stays well conditioned when :math:`v` is singular and many
    :math:`\lambda` vanish). Modes with :math:`||\lambda| - 1| \le` *tol*
    propagate. With the eigenspaces *law* of a conservation law
    (*_law_blocks*), each block :math:`P^\dagger h_0P`, :math:`P^\dagger vP`
    is solved on its own and embedded back.
    '''
    if law is not None:
        # the incoming modes of every block, then the outgoing ones, then
        # the evanescent ones: the order of the single-block case
        phi_parts, k_parts, vel_parts, block, out0, out1, ev0, ev1 = ([] for _ in range(8))
        for ib, p in enumerate(law):
            md, n, u0, u1 = _lead_modes(p.conj().T @ h0 @ p, p.conj().T @ v @ p, energy, None, tol)
            phi_parts.append((p @ md.wave_functions[:, :n], p @ md.wave_functions[:, n:]))
            k_parts.append((md.momenta[:n], md.momenta[n:]))
            vel_parts.append((md.velocities[:n], md.velocities[n:]))
            block.append(np.full(n, ib))
            out0.append(p @ u0[:, :n])
            out1.append(p @ u1[:, :n])
            ev0.append(p @ u0[:, n:])
            ev1.append(p @ u1[:, n:])
        modes = LeadModes(np.hstack([f[0] for f in phi_parts] + [f[1] for f in phi_parts]),
                          np.concatenate([f[0] for f in k_parts] + [f[1] for f in k_parts]),
                          np.concatenate([f[0] for f in vel_parts] + [f[1] for f in vel_parts]),
                          np.concatenate(block * 2))
        return modes, sum(len(b) for b in block), np.hstack(out0 + ev0), np.hstack(out1 + ev1)
    error_handling.hermitian_operator(h0)
    m = len(h0)
    # real arithmetic for a real lead: about twice as fast
    real = not (np.any(h0.imag) or np.any(v.imag))
    hr, vr = (h0.real, v.real) if real else (h0, v)
    output = 'real' if real else 'complex'
    eye, zero = np.eye(m), np.zeros((m, m))
    a = np.block([[zero, eye], [-vr.conj().T, energy * eye - hr]])
    # decaying (|lambda| < 1, including lambda = 0) first; beta = 0 is lambda = infinity
    if np.linalg.cond(v) < 1e4:
        # invertible v: the ordinary eigenproblem of B^-1 A, an order of magnitude faster than QZ
        a[m:] = LA.solve(vr, a[m:])
        sort = (lambda x, y: np.hypot(x, y) < 1 - tol) if real else (lambda x: np.abs(x) < 1 - tol)
        _, z, n_dec = LA.schur(a, output=output, sort=sort)
        alpha, vecs = LA.eig(a)
        beta = np.ones(2 * m)
    else:
        b = np.block([[eye, zero], [zero, vr]])
        _, _, alpha, beta, _, z = LA.ordqz(a, b, sort=lambda al, be: np.abs(al) < (1 - tol) * np.abs(be),
                                           output=output)
        n_dec = int(np.sum(np.abs(alpha) < (1 - tol) * np.abs(beta)))
        (alpha, beta), vecs = LA.eig(a, b, homogeneous_eigvals=True)
    unit = (np.abs(np.abs(alpha) - np.abs(beta)) <= tol * np.abs(beta)) & (beta != 0)
    lams, vecs = alpha[unit] / beta[unit], vecs[:m, unit]
    phi_cols: list = []
    k_list: list = []
    vel_list: list = []
    left = list(range(len(lams)))
    while left:
        # a group of degenerate lambdas: its modes span the kernel of the
        # Hermitian E - h0 - lam v - lam^* v^dagger; diagonalize the velocity there
        group = [i for i in left if abs(lams[i] - lams[left[0]]) < tol]
        left = [i for i in left if i not in group]
        lam = np.mean(lams[group])
        lam /= abs(lam)
        if len(group) == 1:
            phi = vecs[:, group] / np.linalg.norm(vecs[:, group])
        else:
            # an orthonormal basis of the kernel, which eig does not guarantee
            w, u = np.linalg.eigh(energy * eye - h0 - lam * v - np.conj(lam) * v.conj().T)
            phi = u[:, np.argsort(np.abs(w))[:len(group)]]
        vel, rot = np.linalg.eigh(1j * (lam * phi.conj().T @ v @ phi
                                        - np.conj(lam) * phi.conj().T @ v.conj().T @ phi))
        error_handling.lead_band_edge(np.min(np.abs(vel)) > tol, energy)
        phi_cols.append(phi @ rot / np.sqrt(np.abs(vel)))
        k_list += [np.angle(lam)] * len(group)
        vel_list.append(vel)
    phis = np.hstack(phi_cols) if phi_cols else np.zeros((m, 0), 'c16')
    ks, vels = np.array(k_list), np.concatenate(vel_list) if vel_list else np.zeros(0)
    order = np.lexsort((ks, vels > 0))  # incoming (v < 0) first, then by momentum
    phis, ks, vels = phis[:, order], ks[order], vels[order]
    n_in = int(np.sum(vels < 0))
    error_handling.lead_band_edge(2 * n_in == len(vels) and n_in + n_dec == m, energy)
    out = phis[:, n_in:]
    u0 = np.hstack([out, z[:m, :n_dec]])
    u1 = np.hstack([out * np.exp(1j * ks[n_in:]), z[m:, :n_dec]])
    return LeadModes(phis, ks, vels, np.zeros(len(ks), int)), n_in, u0, u1


def _each_lead(leads: list, laws: list, solve: Callable) -> list:
    r'''
    Private function. *solve* (h0, v, law) of every lead, computed once for
    leads of equal matrices.
    '''
    out: list = []
    for l, ((h0, v, _, _), law) in enumerate(zip(leads, laws)):
        same = next((k for k in range(l) if laws[k] is None and law is None and np.array_equal(leads[k][0], h0)
                     and np.array_equal(leads[k][1], v)), None)
        out.append(solve(h0, v, law) if same is None else out[same])
    return out


def _lead_modes_many(
    h0: NDArray[np.complex128], v: NDArray[np.complex128], energies: NDArray[np.float64],
    law: list[NDArray[np.complex128]] | None = None, tol: float = 1e-6,
) -> list[tuple[LeadModes, int, NDArray[np.complex128], NDArray[np.complex128]]]:
    r'''
    Private function. *_lead_modes* at many energies, from one batch of
    eigenproblems. The
    evanescent modes are spanned by their eigenvectors. The energies where
    this is not safe (singular :math:`v`, degenerate modes, nearly dependent
    eigenvectors, thresholds) and the leads with a conservation law go
    through *_lead_modes*.
    '''
    m, n_e = len(h0), len(energies)
    if law is not None or np.linalg.cond(v) >= 1e4:
        return [_lead_modes(h0, v, float(e), law, tol) for e in energies]
    error_handling.hermitian_operator(h0)
    real = not (np.any(h0.imag) or np.any(v.imag))
    hr, vr = (h0.real, v.real) if real else (h0, v)
    inv = np.linalg.inv(vr)
    a = np.zeros((n_e, 2 * m, 2 * m), hr.dtype)
    a[:, :m, m:] = np.eye(m)
    a[:, m:, :m] = -inv @ vr.conj().T
    a[:, m:, m:] = energies[:, None, None] * inv - inv @ hr
    lams, vecs = np.linalg.eig(a)
    lams, vecs = lams.astype('c16'), vecs.astype('c16')
    size = np.abs(lams)
    unit = np.abs(size - 1) <= tol
    phi = vecs[:, :m] / np.linalg.norm(vecs[:, :m], axis=1, keepdims=True)
    vel = -2 * np.imag(lams * np.sum(phi.conj() * (v @ phi), axis=1))
    # incoming, outgoing, evanescent, growing
    kind = np.where(unit, np.where(vel < 0, 0, 1), np.where(size < 1, 2, 3))
    order = np.argsort(kind, axis=1, kind='stable')
    gaps = np.abs(lams[:, :, None] - lams[:, None]) + 2 * np.eye(2 * m)
    gaps[~(unit[:, :, None] & unit[:, None])] = 2
    n_in, n_out, n_dec = (np.sum(kind == i, axis=1) for i in range(3))
    safe = (np.min(gaps, axis=(1, 2)) > 1e-4) & (n_in == n_out) & (n_in + n_dec == m)
    safe &= np.min(np.where(unit, np.abs(vel), 1), axis=1) > tol
    phi = phi / np.sqrt(np.where(unit, np.abs(vel), 1))[:, None]
    phi = np.take_along_axis(phi, order[:, None], axis=2)
    lams = np.take_along_axis(lams, order, axis=1)
    vel = np.take_along_axis(vel, order, axis=1)
    out = []
    for i, (n, ok) in enumerate(zip(n_in, safe)):
        u0 = phi[i, :, n:n + m]
        u1 = u0 * lams[i, n:n + m]
        if ok and np.linalg.cond(np.vstack([u0, u1]) / np.linalg.norm(u0, axis=0)) < 1e6:
            modes = LeadModes(phi[i, :, :2 * n], np.angle(lams[i, :2 * n]), vel[i, :2 * n], np.zeros(2 * n, int))
            out.append((modes, int(n), u0, u1))
        else:
            out.append(_lead_modes(h0, v, float(energies[i]), law, tol))
    return out


def _merge_layers(label: NDArray[np.int64], least: int) -> list[NDArray[np.int64]]:
    '''
    Private function. The indices of each value of *label*, in increasing
    order, with consecutive values merged into layers of at least *least*
    indices (but the last one).
    '''
    order = np.argsort(label, kind='stable')
    ends = np.append(np.flatnonzero(np.diff(label[order])) + 1, len(label))
    cuts, start = [], 0
    for end in ends[:-1]:
        if end - start >= least:
            cuts.append(end)
            start = end
    return np.split(order, cuts)


class _LayeredGreen():
    r'''
    Private class. The Green's function :math:`[z - H - V - \sum_l\Sigma_l(z)]^{-1}`
    of a **Transport** device at many complex energies at once, in any
    potential :math:`V` (one number per site). The sites are sorted by their
    distance to the first lead, in number of bonds, so that only consecutive
    layers are coupled; the recursion over the layers runs on all the energies
    together, with dense blocks. Behind *tbkit.electrostatics*.
    '''

    def __init__(self, tr: Transport) -> None:
        n = tr._ham.shape[0]
        self.leads = [(h0, v, tau, np.asarray(sites, dtype=int)) for h0, v, tau, sites in tr.leads]
        self.laws = tr._laws
        rows, cols = [np.arange(n)], [np.arange(n)]
        for _, _, _, sites in tr.leads:
            rr, cc = np.meshgrid(sites, sites, indexing='ij')
            rows.append(rr.ravel())
            cols.append(cc.ravel())
        rc = np.concatenate(rows), np.concatenate(cols)
        graph = (abs(tr._ham) + sp.csr_matrix((np.ones(len(rc[0])), rc), shape=(n, n))).tocsr()
        graph = (graph + graph.T).tocsr()
        label = np.full(n, -1)
        front = np.unique(tr.leads[0][3]) if tr.leads else np.zeros(1, int)
        depth = 0
        while len(front):
            label[front] = depth
            depth += 1
            near = np.unique(graph[front].indices)
            front = near[label[near] < 0]
            if not len(front):  # a part without a bond to the others
                front = np.flatnonzero(label < 0)[:1]
        self.layers = _merge_layers(label, 8)
        layer, self.place = np.empty(n, int), np.empty(n, int)
        for i, s in enumerate(self.layers):
            layer[s], self.place[s] = i, np.arange(len(s))
        # the dense blocks (i, i), (i, i + 1) and (i + 1, i)
        ham = tr._ham.tocoo()
        widths = np.array([len(s) for s in self.layers])
        count = len(widths)
        blocks = []
        for shift in (0, 1, -1):
            row = np.arange(max(0, -shift), count - max(0, shift))
            size = widths[row] * widths[row + shift]
            start = np.zeros(count + 1, int)
            start[row + 1] = size
            start = np.cumsum(start)
            on = layer[ham.col] - layer[ham.row] == shift
            i, j = ham.row[on], ham.col[on]
            flat = start[layer[i]] + self.place[i] * widths[layer[j]] + self.place[j]
            data = np.zeros(start[-1], 'c16')
            np.add.at(data, flat, ham.data[on])
            blocks.append([data[start[k]:start[k + 1]].reshape(widths[k], widths[k + shift]) for k in row])
        self.diag, self.up, self.down = blocks
        # the blocks of every lead: (layer, sites of the lead there)
        self.parts = [[(int(i), np.flatnonzero(layer[sites] == i)) for i in np.unique(layer[sites])]
                      for _, _, _, sites in self.leads]
        # energies treated together: at most 2^24 complex numbers in the blocks
        self.batch = max(1, 2 ** 24 // sum(len(s) ** 2 for s in self.layers))

    def self_energies(self, z: NDArray) -> list[NDArray[np.complex128]]:
        '''Private method. The self-energy of every lead at *z*, on its sites, shape (nz, n_l, n_l).'''
        green = _each_lead(self.leads, self.laws, lambda h0, v, _: _green_surface_bulk(
            z, h0, v, v.conj().T, 1e-12, 10000, 'surface_green')[0])
        return [tau @ g @ tau.conj().T for g, (_, _, tau, _) in zip(green, self.leads)]

    def injection(self, energies: NDArray[np.float64], found: list, lead: int) -> tuple:
        r'''
        Private method. The self-energies at real energies from the modes
        *found* there (one list of *_lead_modes* per energy), and the sources
        :math:`S` of *lead* on its sites, one column per incoming mode: the
        scattering states are :math:`GS` (*Transport._scattering* without the
        amplitudes in the leads). The last array is False at the energies where
        a lead cut from the device has a bound state, and
        :math:`\Sigma` diverges.
        '''
        sigma = [np.zeros((len(energies), len(sites), len(sites)), 'c16') for _, _, _, sites in self.leads]
        source = np.zeros((len(energies), len(self.leads[lead][3]), len(self.leads[lead][0])), 'c16')
        regular = np.ones(len(energies), bool)
        for i, e in enumerate(energies):
            for l, ((h0, v, tau, _), (modes, n_in, u0, u1)) in enumerate(zip(self.leads, found[i])):
                e_h0 = e * np.eye(len(h0)) - h0
                surface = e_h0 @ u0 - v @ u1
                if np.linalg.cond(surface / np.linalg.norm(np.vstack([u0, u1]), axis=0)) > 1e8:
                    regular[i] = False
                    break
                g = u0 @ np.linalg.inv(surface)
                sigma[l][i] = tau @ g @ tau.conj().T
                if l == lead:
                    phi = modes.wave_functions[:, :n_in]
                    back = e_h0 @ phi - v @ phi * np.exp(1j * modes.momenta[:n_in])
                    source[i, :, :n_in] = tau @ (phi - g @ back)
        return sigma, source, regular

    def _forward(self, z, sigma, pot) -> tuple[list, list, list]:
        '''
        Private method. The Green's function of every layer connected to the
        ones before it only, and the couplings up and down with the
        self-energies.
        '''
        up, down = list(self.up), list(self.down)
        extra: dict = {}
        for sig, parts, (_, _, _, sites) in zip(sigma, self.parts, self.leads):
            for i, a in parts:
                for j, b in parts:
                    size = len(z), len(self.layers[i]), len(self.layers[j])
                    block = extra.setdefault((i, j), np.zeros(size, 'c16'))
                    block[:, self.place[sites[a]][:, None], self.place[sites[b]]] += sig[:, a[:, None], b]
        green: list = []
        for i, s in enumerate(self.layers):
            mat = np.broadcast_to(-self.diag[i], (len(z), len(s), len(s))).copy()
            mat[:, np.arange(len(s)), np.arange(len(s))] += z[:, None] - pot[s]
            if (i, i) in extra:
                mat -= extra[i, i]
            if i:
                if (i - 1, i) in extra:
                    up[i - 1] = up[i - 1] + extra[i - 1, i]
                    down[i - 1] = down[i - 1] + extra[i, i - 1]
                mat -= down[i - 1] @ green[-1] @ up[i - 1]
            green.append(np.linalg.inv(mat))
        return green, up, down

    def diagonal(self, z: NDArray, sigma: list, pot: NDArray[np.float64]) -> NDArray[np.complex128]:
        '''Private method. The diagonal of the Green's function, shape (nz, n_sites).'''
        out = np.empty((len(z), len(pot)), 'c16')
        for a in range(0, len(z), self.batch):
            part = slice(a, a + self.batch)
            green, up, down = self._forward(z[part], [s[part] for s in sigma], pot)
            full = green[-1]
            for i in reversed(range(len(green))):
                if i + 1 < len(green):
                    left, right = green[i] @ up[i], down[i] @ green[i]
                    full = green[i] + left @ full @ right
                out[part, self.layers[i]] = np.diagonal(full, axis1=1, axis2=2)
        return out

    def solve(
        self, z: NDArray, sigma: list, pot: NDArray[np.float64], lead: int, source: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        '''
        Private method. The Green's function times a *source* on the sites of
        *lead* (shape (nz, n_l, k)), shape (nz, n_sites, k).
        '''
        out = np.empty((len(z), len(pot), source.shape[2]), 'c16')
        sites = self.leads[lead][3]
        for a in range(0, len(z), self.batch):
            part = slice(a, a + self.batch)
            green, up, down = self._forward(z[part], [s[part] for s in sigma], pot)
            rhs = np.zeros((len(green[0]), *out.shape[1:]), 'c16')
            rhs[:, sites] = source[part]
            psi: list = []
            for i, s in enumerate(self.layers):
                psi.append(green[i] @ (rhs[:, s] + down[i - 1] @ psi[-1] if i else rhs[:, s]))
            for i in reversed(range(len(psi))):
                if i + 1 < len(psi):
                    psi[i] = psi[i] + green[i] @ (up[i] @ psi[i + 1])
                out[part, self.layers[i]] = psi[i]
        return out


def _mumps_module(solver: str, width: int):
    r'''
    Private function. The python-mumps module that the sparse solver
    *solver* (*Transport.solver*) uses, or None for SuperLU. ``'auto'`` is
    MUMPS when python-mumps is installed and the widest lead has at least
    *_MUMPS_WIDTH* orbitals (*width*): below, on narrow or small devices,
    SuperLU is as fast or faster. In the threads of *set_workers* it is
    SuperLU too: MUMPS runs one factorization at a time, SuperLU one per
    thread.
    '''
    error_handling.transport_solver(solver)
    if solver == 'superlu' or (solver == 'auto' and (width < _MUMPS_WIDTH or getattr(_POOL, 'active', False))):
        return None
    if not _MUMPS:
        try:
            import mumps
        except ImportError:
            mumps = None
        _MUMPS.append(mumps)
    if _MUMPS[0] is None and solver == 'mumps':
        raise ImportError("\n\nTransport.solver = 'mumps' needs the python-mumps package "
                          "(conda install -c conda-forge python-mumps).\n")
    return _MUMPS[0]


def _solve(mat, rhs, rows: NDArray[np.int64] | None, solver: str, width: int) -> NDArray[np.complex128]:
    r'''
    Private function. Solve the sparse system *mat* x = *rhs* (both CSC,
    one column of *rhs* per right-hand side) with one factorization, and
    return the rows *rows* of x (every row for None), as a dense array.
    *solver* and *width* (the orbitals of the widest lead) choose between
    MUMPS and SuperLU (*_mumps_module*).

    With MUMPS and *rows*, nothing but the interface (*rows* and the rows
    where *rhs* is not zero) is solved for: MUMPS eliminates the other
    unknowns and returns the Schur complement on the interface
    (*_mumps_schur*), a small dense system. Otherwise the matrix is
    factorized (MUMPS or *scipy.sparse.linalg.splu*) and the right-hand
    sides are solved in column blocks.
    '''
    mumps = _mumps_module(solver, width)
    if mumps is None or mat.shape[0] == 1:  # python-mumps 0.0.6 refuses a 1 x 1 solution
        lu = spla.splu(mat)
        return _solve_columns(lambda b: lu.solve(b.toarray()), rhs, rows)
    with _MUMPS_LOCK:
        sol = None if rows is None else _mumps_schur(mumps, mat, rhs, rows)
        return _mumps_columns(mumps, mat, rhs, rows) if sol is None else sol


def _solve_columns(solve: Callable, rhs, rows: NDArray[np.int64] | None) -> NDArray[np.complex128]:
    r'''
    Private function. The rows *rows* of the solutions *solve* (rhs), from
    the sparse right-hand sides in column blocks whose dense solutions
    take at most 64 MB.
    '''
    size, n_rhs = rhs.shape
    chunk = max(1, 2**22 // size)
    keep = slice(None) if rows is None else rows
    return np.hstack([solve(rhs[:, c:c + chunk])[keep] for c in range(0, n_rhs, chunk)])


def _mumps_columns(mumps, mat, rhs, rows: NDArray[np.int64] | None) -> NDArray[np.complex128]:
    r'''
    Private function. *_solve* by a MUMPS factorization of the whole matrix.
    '''
    ctx = mumps.Context()
    try:  # the MUMPS instance is freed here, under _MUMPS_LOCK, even after an error
        ctx.factor(mat.tocoo())
        return _solve_columns(ctx.solve, rhs, rows)
    finally:
        del ctx


def _mumps_schur(mumps, mat, rhs, rows: NDArray[np.int64]) -> NDArray[np.complex128] | None:
    r'''
    Private function. *_solve* through the Schur complement. With I the
    interface (*rows* and the non-zero rows of *rhs*) and D the other
    unknowns, where the right-hand side vanishes,

    .. math::

        S x_I = b_I\, ,\qquad S = A_{II} - A_{ID}A_{DD}^{-1}A_{DI}\, ,

    and MUMPS returns S without the triangular solves of a full solution.

    Returns None, for *_solve* to factorize the whole matrix instead, when
    the interface is the whole system or too large for a dense S (more
    than *_SCHUR_FILL* entries per unknown), or when :math:`A_{DD}` is singular or nearly so
    (an eigenstate of the device cut from its leads at this energy), which
    shows as an S with entries above *_SCHUR_GROWTH* times those of the matrix.
    '''
    idx = np.union1d(rows, rhs.indices)
    if idx.size == mat.shape[0] or idx.size**2 > _SCHUR_FILL * mat.shape[0]:
        return None
    ctx = mumps.Context()
    try:  # the MUMPS instance is freed here, under _MUMPS_LOCK
        schur = ctx.schur(idx, mat.tocoo(), discard_factors=True)
    except mumps.MUMPSError:
        return None
    finally:
        del ctx
    if not np.all(np.isfinite(schur)) or np.abs(schur).max() > _SCHUR_GROWTH * np.abs(mat.data).max():
        return None
    return np.linalg.solve(schur, rhs.tocsr()[idx].toarray())[np.searchsorted(idx, rows)]


class BoundStates(NamedTuple):
    '''
    The bound states of a device with leads (see *Transport.bound_states*).

    * **energies** -- Real ndarray, shape (n_states,), increasing.
    * **wave_functions** -- Complex ndarray, shape (n_states, n_sites). One
      row per state, on the device. The states are orthonormal over the
      device and its leads: the squared norm of a row is the probability to
      be in the device, at most 1.
    '''

    energies: NDArray[np.float64]
    wave_functions: NDArray[np.complex128]


class _BoundProblem():
    r'''
    Private class. The matching problem of *Transport.bound_states* at one
    energy: the equations of *Transport._scattering* without incoming modes,
    and with the evanescent modes alone. A bound state is a null vector of

    .. math::

        M(E) = \begin{pmatrix}E - H & -\tau U_0\\
        -\tau^\dagger & (E - h_0)U_0 - vU_1\end{pmatrix}\, ,

    which has more rows than columns where a lead has propagating modes.
    *norm* is the metric of the scalar product over the whole system, with
    :math:`\sum_n (S^\dagger)^nU_0^\dagger U_0S^n` for the lead, *S* the
    matrix that takes the evanescent amplitudes one cell further.
    '''

    def __init__(self, tr: Transport, energy: float) -> None:
        found = _each_lead(tr.leads, tr._laws, lambda h0, v, law: _lead_modes(h0, v, energy, law))
        n = tr._ham.shape[0]
        self.energy = energy
        corner: list = []
        self.lift: list = []  # evanescent amplitudes -> wave function on cell 0
        norm = [sp.eye(n, dtype='c16')]
        top, bottom = [], []
        for (h0, v, tau, sites), (_, n_out, u0, u1) in zip(tr.leads, found):
            m = len(h0)
            u0, u1 = u0[:, n_out:], u1[:, n_out:]
            embed = sp.csr_matrix((np.ones(len(sites)), (sites, np.arange(len(sites)))), shape=(n, len(sites)))
            top.append(embed @ sp.csr_matrix(-tau @ u0))
            bottom.append(sp.csr_matrix(-tau.conj().T) @ embed.T)
            e_h0 = energy * np.eye(m) - h0
            corner.append(sp.csr_matrix(e_h0 @ u0 - v @ u1))
            step = np.linalg.lstsq(np.vstack([u0, v @ u1]), np.vstack([u1, e_h0 @ u1 - v.conj().T @ u0]),
                                   rcond=None)[0]
            gram = u0.conj().T @ u0
            if len(gram):
                gram = LA.solve_discrete_lyapunov(step.conj().T, gram)
            norm.append(sp.csr_matrix(gram))
            self.lift.append(u0)
        self.mat = sp.bmat([[energy * sp.eye(n) - tr._ham, sp.hstack(top)],
                            [sp.vstack(bottom), sp.block_diag(corner)]], format='csc')
        self.norm = sp.block_diag(norm, format='csr')

    def null(self, count: int) -> tuple[NDArray, NDArray]:
        '''
        The *count* smallest singular values of M and their right singular
        vectors, by block inverse iteration on M^dagger M.
        '''
        mat, size = self.mat, self.mat.shape[1]
        if size <= _BOUND_DENSE:
            _, s, vh = np.linalg.svd(mat.toarray(), full_matrices=False)
            return s[::-1][:count], vh[::-1][:count].conj().T
        square = (mat.conj().T @ mat).tocsc()
        lu = spla.splu(square + 1e-15 * abs(square).max() * sp.eye(size, format='csc'))
        x = np.random.default_rng(0).standard_normal((size, count)) + 0j
        for _ in range(6):
            x = np.linalg.qr(lu.solve(x))[0]
        _, s, vh = np.linalg.svd(mat @ x, full_matrices=False)
        return s[::-1], (x @ vh.conj().T)[:, ::-1]

    def rayleigh(self, x: NDArray[np.complex128]) -> float:
        r'''
        The Rayleigh quotient of H over the whole system in the state *x*:
        :math:`(E - H)\Psi` is *M x* on the device and on the first cell of
        the leads, and 0 beyond.
        '''
        res = self.mat @ x
        n = len(x) - sum(u.shape[1] for u in self.lift)
        overlap, a, b = np.vdot(x[:n], res[:n]), n, n
        for u in self.lift:
            overlap += np.vdot(u @ x[a:a + u.shape[1]], res[b:b + len(u)])
            a, b = a + u.shape[1], b + len(u)
        return float(self.energy - (overlap / np.vdot(x, self.norm @ x)).real)


class SMatrix():
    r'''
    The scattering matrix of a device at one energy (see
    *Transport.smatrix*): ``data[a, b]`` is the amplitude of outgoing mode
    *a* for an incoming mode *b* of unit current. The rows are the outgoing
    modes of lead 0, then lead 1, ...; the columns the incoming ones, in the
    order of *lead_info*. It is unitary for a Hermitian device.

    A lead is an integer, or a tuple ``(lead, block)`` that keeps only the
    modes in one block of the lead's conservation law (*Transport.add_lead*),
    for example ``(0, 1)`` for the electrons and ``(0, 0)`` for the holes of
    a normal lead with :math:`Q = \tau_z`.

    Attributes
    ----------
    data : Complex ndarray, shape (n_out, n_in)
        The amplitudes.
    lead_info : List of **LeadModes**, one per lead
        The modes of each lead, in the order of the rows and columns.
    '''

    def __init__(
        self, data: NDArray[np.complex128], lead_info: list[LeadModes], n_blocks: list[int] | None = None,
    ) -> None:
        self.data = data
        self.lead_info = lead_info
        self._n_blocks = [1] * len(lead_info) if n_blocks is None else list(n_blocks)
        counts = [int(np.sum(m.velocities < 0)) for m in lead_info]
        self._bounds = np.concatenate([[0], np.cumsum(counts)]).astype(int)

    def _modes(self, lead: int | tuple[int, int], outgoing: bool) -> NDArray[np.int64]:
        r'''
        Private method. The rows (*outgoing*) or columns of the modes of a
        lead, or of one block of it.
        '''
        error_handling.lead_block(lead, self._n_blocks)
        l = lead[0] if isinstance(lead, tuple) else lead
        idx = np.arange(self._bounds[l], self._bounds[l + 1])
        if isinstance(lead, tuple):
            n = len(idx)
            blocks = self.lead_info[l].blocks
            idx = idx[(blocks[n:] if outgoing else blocks[:n]) == lead[1]]
        return idx

    def num_propagating(self, lead: int | tuple[int, int]) -> int:
        r'''
        Get the number of propagating modes (incoming, as many as outgoing)
        of a lead, or of one block of it.

        Parameters
        ----------
        lead : Integer or tuple (lead, block)

        Returns
        -------
        n : Integer
        '''
        return len(self._modes(lead, False))

    def submatrix(
        self, lead_out: int | tuple[int, int], lead_in: int | tuple[int, int],
    ) -> NDArray[np.complex128]:
        r'''
        Get the block of the scattering matrix from lead *lead_in* to lead
        *lead_out*: the transmission amplitudes :math:`t`, or the reflection
        amplitudes :math:`r` if the two are equal.

        Parameters
        ----------
        lead_out : Integer or tuple (lead, block)
        lead_in : Integer or tuple (lead, block)

        Returns
        -------
        s
            Complex ndarray, shape (num_propagating(lead_out), num_propagating(lead_in)).
        '''
        return self.data[np.ix_(self._modes(lead_out, True), self._modes(lead_in, False))]

    def transmission(self, lead_out: int | tuple[int, int], lead_in: int | tuple[int, int]) -> float:
        r'''
        Get the transmission :math:`\sum_{ab}|S_{ab}|^2` from lead *lead_in*
        to lead *lead_out* (the reflection if they are equal). With blocks,
        ``transmission((0, 0), (0, 1))`` is, for example, the Andreev
        reflection of electrons into holes.

        Parameters
        ----------
        lead_out : Integer or tuple (lead, block)
        lead_in : Integer or tuple (lead, block)

        Returns
        -------
        T : Real number
        '''
        return float(np.sum(np.abs(self.submatrix(lead_out, lead_in)) ** 2))


class _EnergyWorkers():
    r'''
    Private mixin. The threads over which *Transport* and
    *RecursiveTransport* spread the energies of their many-energy methods.
    '''
    workers = 1  # threads over the energies, see set_workers

    def set_workers(self, workers: int) -> None:
        r'''
        Set the number of threads over which the methods taking many energies
        spread them: *transmission* and *fano_factor*, and for *Transport*
        also *shot_noise*, and *conductance*, *thermoelectric*,
        *conductance_matrix* and *four_terminal_resistance* at a finite
        temperature (the energies of the Fermi window). Each
        energy is one sparse factorization (or, for *RecursiveTransport*,
        dense inversions of slices), mostly in
        LAPACK and SuperLU, which release the GIL, so the energies run in
        parallel. In these threads the default *Transport.solver* keeps
        SuperLU, since MUMPS factorizes one matrix at a time. The
        results do not depend on *workers*, up to rounding.

        Parameters
        ----------
        workers : Positive integer
            Number of threads (default 1, no threads).

        Examples
        --------
        Example usage::

            tr.set_workers(4)
            T = tr.transmission(np.linspace(-2, 2, 400))
        '''
        error_handling.positive_int(workers, 'workers')
        self.workers = workers

    def _map(self, func: Callable[[float], _T], energies: NDArray[np.float64]) -> list[_T]:
        r'''
        Private method. *func* at every energy, in order, spread over
        *workers* threads.
        '''
        if self.workers > 1 and len(energies) > 1:
            with ThreadPoolExecutor(min(self.workers, len(energies)),
                                    initializer=setattr, initargs=(_POOL, 'active', True)) as pool:
                return list(pool.map(func, (float(e) for e in energies)))
        return [func(float(e)) for e in energies]


class Transport(_EnergyWorkers):
    r'''
    A finite device, of Hamiltonian *ham* (e.g. *System.ham*), to which
    semi-infinite leads are attached with *add_lead*; *transmission* then
    gives the Landauer transmission between two of them.

    The device is stored sparse. *smatrix*, *wave_function*, *ldos*, and by
    default (*eta* None) the transmissions, conductance matrix, currents and
    noise, only factorize the sparse matrix. With a broadening *eta* (and,
    as a fallback, for non-Hermitian leads, with *eta* = 1e-9) these use the
    Green's function, but only its columns on the sites of the leads, from
    one sparse factorization of :math:`E + i\eta - H - \sum_l\Sigma_l` per
    energy. So does *get_green* for chosen rows and columns, and
    *self_energy* can return a sparse matrix. Only the full matrices of these
    two build the dense matrix *ham* (once, the first time it is needed).

    The sparse solver is *solver*: ``'mumps'`` (the optional python-mumps
    package, ``conda install -c conda-forge python-mumps``), ``'superlu'``
    (SciPy) or ``'auto'``, the default. MUMPS is several times faster on
    large 2D and 3D devices, and where only the leads matter (*smatrix*,
    the transmissions, the noise) it solves for the lead sites alone.
    SuperLU is as fast or faster on small devices and on narrow ones,
    however long. ``'auto'`` takes MUMPS when it is installed and a lead
    has at least 50 orbitals, and SuperLU otherwise; for a wide device
    with narrow leads, set MUMPS, on the class or on one object::

        tr.solver = 'mumps'

    Parameters
    ----------
    ham : Square matrix (sparse or dense)
        Device Hamiltonian.
    '''
    #: Sparse solver, ``'auto'``, ``'mumps'`` or ``'superlu'``.
    solver = 'auto'

    def __init__(self, ham) -> None:
        ham = sp.csr_matrix(ham, dtype='c16')
        error_handling.square_matrix(ham, 'ham')
        self._ham = ham
        self._dense: NDArray[np.complex128] | None = None
        #: The leads added so far, a list of ``(h0, v, coupling, sites)``.
        self.leads: list = []
        self._laws: list = []  # eigenspaces of each lead's conservation law, or None
        self._added_pos = np.zeros((0, 0))  # sites added by attach_lead(extend=True), and tags
        self._added_tags: list[str] = []

    @property
    def ham(self) -> NDArray[np.complex128]:
        '''
        The device Hamiltonian, as a dense complex ndarray.

        It is stored sparse: the dense matrix is built the first time it is read,
        then kept.
        '''
        if self._dense is None:
            self._dense = self._ham.toarray()
        return self._dense

    def add_lead(
        self, h0: ArrayLike, v: ArrayLike, coupling: ArrayLike, sites: list[int],
        conservation_law: ArrayLike | None = None,
    ) -> None:
        r'''
        Attach a semi-infinite lead (see *surface_green*).

        A *conservation_law* :math:`Q`, Hermitian and commuting with
        :math:`h_0` and :math:`v`, sorts the lead's modes into the eigenspaces
        of :math:`Q` (*lead_modes*), and *smatrix* then resolves its blocks:
        :math:`\sigma_z` for spin-resolved transport, the electron-hole
        :math:`\tau_z` of a normal lead for Andreev reflection. The device
        itself need not conserve :math:`Q`.

        Parameters
        ----------
        h0 : Square complex array, shape (m, m)
            Lead cell Hamiltonian.
        v : Square complex array, shape (m, m)
            Coupling of a lead cell
            to the next one, away from the device.
        coupling : Complex array, shape (len(sites), m)
            Hoppings
            :math:`\tau` between the device *sites* and the lead's surface cell.
        sites : List of device site (row) indices the lead touches
        conservation_law : Hermitian complex array, shape (m, m), or None, default None
            Its blocks are numbered in increasing eigenvalue.
        '''
        h0 = np.atleast_2d(np.asarray(h0, dtype='c16'))
        v = np.atleast_2d(np.asarray(v, dtype='c16'))
        error_handling.lead(h0, v)
        coupling = np.atleast_2d(np.asarray(coupling, dtype='c16'))
        error_handling.lead_coupling(coupling, sites, len(h0), self._ham.shape[0])
        law = _law_blocks(h0, v, conservation_law)
        self.leads.append((h0, v, coupling, list(sites)))
        self._laws.append(law)

    def attach_lead(
        self, sys, ks, direction: int = 1, conservation_law: ArrayLike | None = None,
        extend: bool = False,
    ) -> tuple[sp.csr_matrix, NDArray[np.float64]] | None:
        r'''
        Attach a semi-infinite lead given as a 1D *KSpace* model (e.g. a
        ribbon, see *kspace.ribbon*) to the device built from *sys*, without
        writing the coupling by hand. Returns, with *extend*, the enlarged
        device (None otherwise).

        The lead's sites sit at :math:`\boldsymbol\tau_o + n\mathbf{a}_1`
        (its *unit_cell* positions, in the coordinates of *sys*, and its
        primitive vector). The device sites found at these positions, with
        the same tag, are copies of lead orbitals; the outermost cell along
        *direction* that holds some of them is the interface. The lead
        starts at the next cell, and couples to the interface sites through
        its own hoppings: :math:`\tau = v` restricted to their orbitals (see
        *lead_from_kspace*, which also gives :math:`h_0` and :math:`v`).
        Every lead orbital with a hopping into the next cell must be present
        in the interface cell.

        With *extend*, a device whose edge is ragged relative to the lead
        (a disc under a strip, a flake under a zigzag lead) is completed
        first, as Kwant's *attach_lead* does: starting from the lead's first
        cell, every lead site reached through the lead's hoppings and absent
        from the device is added to it, cell by cell towards the device,
        until the sites reached are all present. The added sites take the
        lead's onsite energies and its hoppings to their neighbours (device
        or added sites at lead positions). They come after the device
        sites, so the sites of the leads already attached keep their
        indices, and a later *attach_lead* with the same *sys* knows of them.

        Parameters
        ----------
        sys : **System** instance
            One orbital per site. Its Hamiltonian, in the same site order, is the
            device of this *Transport* (followed by the sites added by earlier
            *extend* calls).
        ks : **KSpace** instance
            1D and spinless, with hoppings between neighbouring cells only.
        direction : +1 or -1, default 1
            Direction, along the
            lead's primitive vector, in which the lead extends away from the device.
        conservation_law : Hermitian complex array, shape (norb, norb), default None
            A quantity conserved in the lead, which splits its modes into blocks,
            numbered in increasing eigenvalue. See *add_lead*.
        extend : Boolean, default False
            Add the missing lead
            sites to the device instead of refusing an incomplete interface.

        Returns
        -------
        ham : Sparse CSR complex matrix
            The device Hamiltonian,
            the added sites last.
        positions : Real ndarray, shape (n_sites, space_dim)
            The
            positions of its sites, those of *sys* first.

        Examples
        --------
        Example usage::

            strip = ribbon(lattices.square(), hoppings, width=5, direction=1)
            tr = Transport(sys.ham)
            tr.attach_lead(sys, strip, -1)   # at the left end of the device
            tr.attach_lead(sys, strip, 1)    # at the right end
            ham, pos = tr.attach_lead(disc, strip, 1, extend=True)  # ragged edge
        '''
        from tbkit.orbital import OrbitalSystem
        error_handling.sys(sys)
        error_handling.not_orbital_system(sys, OrbitalSystem)
        error_handling.empty_coor(sys.lat.coor)
        error_handling.boolean(extend, 'extend')
        error_handling.lead_device_size(sys.lat.sites + len(self._added_tags), self._ham.shape[0])
        error_handling.spinless(ks.spin)
        h0, v = lead_from_kspace(ks, direction)
        error_handling.lead_space_dim(ks.space_dim, sys.lat.space_dim)
        _law_blocks(h0, v, conservation_law)
        pos = self._site_positions(sys)
        tags = np.concatenate([sys.lat.coor['tag'], np.array(self._added_tags, dtype=str)])
        a = np.array(ks.lat.prim_vec[0], dtype='f8')
        tau = ks.orbital_positions()
        cell = np.zeros(len(pos), int)
        orb = np.full(len(pos), -1)
        for o in range(ks.norb):
            rel = pos - tau[o]
            n = np.rint(rel @ a / (a @ a)).astype(int)
            hit = (orb < 0) & (np.linalg.norm(rel - n[:, None] * a, axis=1) < error_handling.ATOL) \
                & (tags == ks.tags[o])
            cell[hit], orb[hit] = n[hit], o
        on_lead = orb >= 0
        error_handling.lead_overlap(bool(on_lead.any()))
        edge = direction * np.max(direction * cell[on_lead])
        if extend:
            added = self._extend(h0, v, direction, cell, orb, edge)
            new = np.reshape([tau[o] + n * a for n, o in added], (-1, pos.shape[1]))
            self._added_pos = np.concatenate([self._added_pos.reshape(-1, pos.shape[1]), new])
            self._added_tags += [str(ks.tags[o]) for _, o in added]
            cell = np.concatenate([cell, [n for n, _ in added]]).astype(int)
            orb = np.concatenate([orb, [o for _, o in added]]).astype(int)
            on_lead = orb >= 0
        interface = np.flatnonzero(on_lead & (cell == edge))
        bonded = np.flatnonzero(np.any(v != 0, axis=1))  # orbitals coupled to the next cell
        error_handling.lead_interface(sorted(set(bonded) - set(orb[interface])))
        sites = interface[np.isin(orb[interface], bonded)]
        self.add_lead(h0, v, v[orb[sites]], [int(s) for s in sites], conservation_law)
        if extend:
            return self._ham.copy(), self._site_positions(sys)
        return None

    def _site_positions(self, sys) -> NDArray[np.float64]:
        r'''
        Private method. The positions of the device sites: those of *sys*,
        then the sites added by *attach_lead* (*extend*).
        '''
        pos = np.stack([sys.lat.coor[f] for f in ('x', 'y', 'z')[:sys.lat.space_dim]], axis=1)
        return np.concatenate([pos, self._added_pos.reshape(-1, pos.shape[1])])

    def _extend(
        self, h0: NDArray[np.complex128], v: NDArray[np.complex128], direction: int,
        cell: NDArray[np.int64], orb: NDArray[np.int64], edge: int,
    ) -> list[tuple[int, int]]:
        r'''
        Private method. Add to the device the lead sites missing between the
        lead and the device (see *attach_lead*): a flood fill from the lead's
        first cell (*edge* + *direction*) over the lead's hoppings, which
        stops at the device sites (*cell*, *orb*: their lead cell and
        orbital, -1 off the lead) and may not go past the device's innermost
        lead cell. Returns the added sites as (cell, orbital), in the order
        they are appended to the device.
        '''
        norb = len(h0)
        present = {(int(n), int(o)): s for s, (n, o) in enumerate(zip(cell, orb)) if o >= 0}
        inner = np.min(direction * cell[orb >= 0])
        hop = (h0 != 0) & ~np.eye(norb, dtype=bool)

        def neighbours(n, o):
            return [(n, int(j)) for j in np.flatnonzero(hop[o] | hop[:, o])] \
                + [(n + direction, int(j)) for j in np.flatnonzero(v[o])] \
                + [(n - direction, int(i)) for i in np.flatnonzero(v[:, o])]

        stack = [(int(edge) + direction, o) for o in range(norb)]
        seen = set(stack)
        added: list[tuple[int, int]] = []
        while stack:
            for n, o in neighbours(*stack.pop()):
                if direction * n > direction * edge or (n, o) in seen:
                    continue
                seen.add((n, o))
                if (n, o) not in present:
                    error_handling.lead_extension(direction * n >= inner)
                    added.append((n, o))
                    stack.append((n, o))
        n_dev = self._ham.shape[0]
        index = {**present, **{site: n_dev + k for k, site in enumerate(added)}}
        rows, cols, vals = [], [], []
        for n, o in added:
            s = index[(n, o)]
            for m, p in [(n, o)] + neighbours(n, o):
                r = index.get((m, p))
                if r is None:
                    continue
                t = h0[o, p] if m == n else v[o, p] if m == n + direction else np.conj(v[p, o])
                rows += [s] if r >= n_dev else [s, r]
                cols += [r] if r >= n_dev else [r, s]
                vals += [t] if r >= n_dev else [t, np.conj(t)]
        size = n_dev + len(added)
        self._ham = sp.csr_matrix(
            sp.block_diag([self._ham, sp.csr_matrix((len(added), len(added)))], format='csr')
            + sp.csr_matrix((vals, (rows, cols)), shape=(size, size)), dtype='c16')
        self._dense = None
        return added

    def self_energy(self, lead: int, energy: float, eta: float = 1e-9, sparse: bool = False):
        r'''
        Get the self-energy :math:`\Sigma = \tau g_s \tau^\dagger` of a lead,
        embedded in the device space.

        Parameters
        ----------
        lead : Integer
            Lead index (in the order of *add_lead*).
        energy : Real number
        eta : Positive real, default 1e-9
        sparse : Boolean, default False
            Return a sparse matrix (its only entries are on the lead sites).

        Returns
        -------
        sigma : Complex ndarray or sparse csr matrix, shape of *ham*
        '''
        error_handling.lead_index(lead, len(self.leads))
        error_handling.boolean(sparse, 'sparse')
        h0, v, tau, sites = self.leads[lead]
        rows, cols = np.meshgrid(sites, sites, indexing='ij')
        sigma = sp.csr_matrix(((tau @ surface_green(h0, v, energy, eta) @ tau.conj().T).ravel(),
                               (rows.ravel(), cols.ravel())), shape=self._ham.shape)
        return sigma if sparse else sigma.toarray()

    def get_green(
        self, energy: float, eta: float = 1e-9,
        rows: ArrayLike | None = None, cols: ArrayLike | None = None,
    ) -> NDArray[np.complex128]:
        r'''
        Get the retarded Green's function of the device with all its leads,
        :math:`G^r = [E + i\eta - H - \sum_l \Sigma_l]^{-1}`, or the block
        :math:`G^r_{ij}` with *i* in *rows* and *j* in *cols*. It takes one
        sparse factorization and one solve per column: ask only for the
        columns that you need on a large device.

        Parameters
        ----------
        energy : Real number
        eta : Positive real, default 1e-9
        rows, cols : List of site indices or None, default None
            Sites of the block, every site for None.

        Returns
        -------
        G : Complex ndarray, shape (len(rows), len(cols)), of *ham* by default
        '''
        error_handling.real_number(energy, 'energy')
        error_handling.positive_real(eta, 'eta')
        n = self._ham.shape[0]
        for sites in (rows, cols):
            if sites is not None:
                error_handling.site_indices(sites, n)
        return self._green_columns(energy, eta, np.arange(n) if cols is None else cols, rows)[0]

    def transmission(
        self, energies: ArrayLike, lead_in: int = 0, lead_out: int = 1, eta: float | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the transmission from lead *lead_in* to lead *lead_out*: the
        two-terminal conductance in units of :math:`e^2/h` (per spin, for a
        spinless model).

        By default (*eta* None) it is :math:`\sum_{ab}|S_{ab}|^2` over the block of
        the scattering matrix (*smatrix*), exact up to the band edges of the
        leads. With a broadening *eta* (and, as a fallback, for non-Hermitian
        leads or *lead_in* = *lead_out*, with *eta* = 1e-9) it is the Caroli
        formula :math:`T(E) = \mathrm{Tr}[\Gamma_{out} G^r \Gamma_{in} G^a]`.
        The two agree to :math:`O(\eta)`.

        Parameters
        ----------
        energies : Real array
            Energies.
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real or None, default None

        Returns
        -------
        T : Real ndarray, same length as *energies*
        '''
        error_handling.lead_index(lead_in, len(self.leads))
        error_handling.lead_index(lead_out, len(self.leads))
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        if self._exact(eta) and lead_in != lead_out:
            return np.array(self._map(lambda e: np.sum(np.abs(self._amplitudes(e, lead_in, lead_out)) ** 2),
                                      energies), dtype='f8')
        eta = 1e-9 if eta is None else eta
        s_in, s_out = self.leads[lead_in][3], self.leads[lead_out][3]

        def caroli(e):
            g, gam = self._green_columns(e, eta, s_in, s_out)
            return np.trace(gam[lead_out] @ g @ gam[lead_in] @ g.conj().T).real
        return np.array(self._map(caroli, energies), dtype='f8')

    def _green_columns(
        self, energy: float, eta: float, cols: ArrayLike, keep: ArrayLike | None = None,
    ) -> tuple[NDArray[np.complex128], list[NDArray[np.complex128]]]:
        r'''
        Private method. The columns *cols* of the retarded Green's function,
        :math:`G^r_{:,c} = [E + i\eta - H - \sum_l\Sigma_l]^{-1}e_c` (shape
        (n_sites, len(cols)), or (len(keep), len(cols)) with only the sites
        *keep*), from one sparse factorization (*_solve*): the
        self-energies only fill the blocks of the lead sites. Also returns
        the broadening :math:`\Gamma_l = i(\Sigma_l - \Sigma_l^\dagger)` of
        every lead, restricted to its sites (shape (len(sites), len(sites))).
        '''
        n = self._ham.shape[0]
        mat = ((energy + 1j * eta) * sp.identity(n, dtype='c16', format='csr') - self._ham).tocoo()
        rows, columns, data = [mat.row], [mat.col], [mat.data]
        gam = []
        for h0, v, tau, sites in self.leads:
            sig = tau @ surface_green(h0, v, energy, eta) @ tau.conj().T
            gam.append(1j * (sig - sig.conj().T))
            rr, cc = np.meshgrid(sites, sites, indexing='ij')
            rows.append(rr.ravel())
            columns.append(cc.ravel())
            data.append(-sig.ravel())
        # duplicate entries (a site shared by two leads) are summed
        mat = sp.csc_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
                            shape=(n, n))
        cols = np.asarray(cols, dtype=int).ravel()
        rhs = sp.csc_matrix((np.ones(len(cols), 'c16'), (cols, np.arange(len(cols)))), shape=(n, len(cols)))
        return _solve(mat, rhs, None if keep is None else np.asarray(keep, dtype=int).ravel(),
                      self.solver, self._width()), gam

    def _width(self) -> int:
        r'''
        Private method. The number of orbitals of the widest lead, the
        cross-section by which the solver ``'auto'`` chooses (*_mumps_module*).
        '''
        return max((len(h0) for h0, _, _, _ in self.leads), default=0)

    # ------------------------------------------------------------------
    # Scattering matrix and scattering states
    # ------------------------------------------------------------------

    def _exact(self, eta: float | None) -> bool:
        r'''
        Private method. Whether a method with a broadening *eta* uses the
        scattering matrix and states (*eta* None and Hermitian leads) rather
        than the Green's function (*_green_columns*).
        '''
        return eta is None and all(np.allclose(h0, h0.conj().T) for h0, _, _, _ in self.leads)

    def _amplitudes(self, energy: float, lead_in: int, lead_out: int) -> NDArray[np.complex128]:
        r'''
        Private method. The block of the scattering matrix from lead
        *lead_in* to lead *lead_out*, from the modes injected by *lead_in*
        only: shape (outgoing modes of *lead_out*, incoming modes of *lead_in*).
        '''
        modes, sol = self._scattering(energy, [lead_in], slice(self._ham.shape[0], None))
        a = sum(len(h0) for h0, _, _, _ in self.leads[:lead_out])
        return sol[a:a + int(np.sum(modes[lead_out].velocities > 0))]

    def _scattering(self, energy: float, inject: list[int], keep: slice = slice(None),
                    found: list | None = None) -> tuple:
        r'''
        Private method. Solve the scattering problem for every incoming mode
        of the leads *inject* (Groth et al. 2014). In lead :math:`l`, the
        wave function on cells 0 and 1 is the incoming mode plus
        :math:`U_0 b_l`, :math:`U_1 b_l` (*_lead_modes*: outgoing and
        evanescent). The unknowns are the device wave function
        :math:`\psi` and the amplitudes :math:`b_l`, and the equations are
        the Schrodinger equation on the device and on the surface cell of
        every lead,

        .. math::

            (E - H)\psi - \sum_l\tau_l U_{0,l}b_l = \sum_l\tau_l\phi^{in}_l\, ,\qquad
            -\tau_l^\dagger\psi + [(E - h_0)U_0 - vU_1]b_l = -(E - h_0 - \lambda_{in}v)\phi^{in}_l\, ,

        one sparse system of size n_sites + sum_l m_l, factorized once
        (*_solve*) for every right-hand side. Only the rows
        *keep* of the solution are computed (e.g. the lead amplitudes for the
        scattering matrix). *found* are the modes of the leads (*_lead_modes*),
        if known.

        Returns
        -------
        modes : List of **LeadModes**, one per lead
        sol
            Complex ndarray, shape (n_sites + sum_l m_l, n_in) before
            *keep*: one column per incoming mode of the leads *inject*, in order.
        '''
        error_handling.real_number(energy, 'energy')
        n = self._ham.shape[0]
        if found is None:
            found = _each_lead(self.leads, self._laws, lambda h0, v, law: _lead_modes(h0, v, energy, law))
        size = n + sum(len(h0) for h0, _, _, _ in self.leads)
        device = (energy * sp.eye(n, dtype='c16') - self._ham).tocoo()
        coo = ([device.row], [device.col], [device.data])
        rhs_coo: tuple = ([], [], [])

        def block(r, c, values, out=coo):
            rr, cc = np.meshgrid(r, c, indexing='ij')
            out[0].append(rr.ravel())
            out[1].append(cc.ravel())
            out[2].append(values.ravel())

        n_rhs, a = 0, n
        for l, ((h0, v, tau, sites), (modes, n_in, u0, u1)) in enumerate(zip(self.leads, found)):
            m = len(h0)
            lead = np.arange(a, a + m)
            e_h0 = energy * np.eye(m) - h0
            block(sites, lead, -tau @ u0)
            block(lead, sites, -tau.conj().T)
            block(lead, lead, e_h0 @ u0 - v @ u1)
            if l in inject:
                phi = modes.wave_functions[:, :n_in]
                cols = np.arange(n_rhs, n_rhs + n_in)
                block(sites, cols, tau @ phi, rhs_coo)
                block(lead, cols, -(e_h0 @ phi - v @ phi * np.exp(1j * modes.momenta[:n_in])), rhs_coo)
                n_rhs += n_in
            a += m
        if n_rhs == 0:
            return [f[0] for f in found], np.zeros((size, 0), 'c16')[keep]
        mat, rhs = (sp.csc_matrix((np.concatenate(x), (np.concatenate(r), np.concatenate(c))), shape=(size, s))
                    for (r, c, x), s in ((coo, size), (rhs_coo, n_rhs)))
        rows = None if keep == slice(None) else np.arange(size)[keep]
        return [f[0] for f in found], _solve(mat, rhs, rows, self.solver, self._width())

    def smatrix(self, energy: float) -> SMatrix:
        r'''
        Get the scattering matrix at one energy: the amplitudes of the
        outgoing modes of every lead for each incoming mode of unit
        current, from the exact lead modes (*lead_modes*, no broadening) and
        one sparse factorization of the device. It is unitary for a
        Hermitian device. Every lead must be Hermitian. The blocks of the
        leads' conservation laws (*add_lead*) are addressed as
        ``(lead, block)`` in *SMatrix.submatrix* and *SMatrix.transmission*.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.

        Returns
        -------
        S : **SMatrix**: *data*, *lead_info*, *submatrix*, *transmission*

        Examples
        --------
        Example usage::

            s = tr.smatrix(0.3)
            t = s.submatrix(1, 0)           # transmission amplitudes, lead 0 to lead 1
            T = s.transmission(1, 0)        # = tr.transmission(0.3, 0, 1)
        '''
        modes, sol = self._scattering(energy, list(range(len(self.leads))), slice(self._ham.shape[0], None))
        rows, a = [], 0
        for (h0, _, _, _), mode in zip(self.leads, modes):
            rows.append(sol[a:a + int(np.sum(mode.velocities > 0))])
            a += len(h0)
        data = np.vstack(rows) if rows else np.zeros((0, 0), 'c16')
        return SMatrix(data, modes, [1 if law is None else len(law) for law in self._laws])

    def wave_function(self, energy: float, lead: int) -> NDArray[np.complex128]:
        r'''
        Get the scattering states injected from a lead: the wave function on
        the device of each incoming mode of unit current (*lead_modes*),
        with the scattered part leaving through every lead.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.
        lead : Integer
            Injecting lead.

        Returns
        -------
        psi
            Complex ndarray, shape (n_modes, n_sites): one row
            per incoming mode of the lead.
        '''
        error_handling.lead_index(lead, len(self.leads))
        _, sol = self._scattering(energy, [lead])
        return sol[:self._ham.shape[0]].T

    def ldos(self, energy: float) -> NDArray[np.float64]:
        r'''
        Get the local density of states carried by the scattering states,
        :math:`\rho_i(E) = \frac{1}{2\pi}\sum_{l,a}|\psi_{la}(i)|^2` over every
        incoming mode :math:`a` of every lead :math:`l` (unit current
        normalization). The bound states of the device, which no lead
        feeds, are left out.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.

        Returns
        -------
        rho : Real ndarray, shape (n_sites,)
        '''
        _, sol = self._scattering(energy, list(range(len(self.leads))))
        return np.sum(np.abs(sol[:self._ham.shape[0]]) ** 2, axis=1) / (2 * np.pi)

    def bound_states(self, e_min: float, e_max: float, n_cells: int = 50) -> BoundStates:
        r'''
        Get the bound states of the device and its semi-infinite leads with
        an energy in a window: the states that no lead feeds, missing from
        *ldos* and *wave_function*. They lie in the gaps of the leads
        (impurity and end states, Andreev states between superconducting
        leads), or in their bands when a symmetry decouples them (bound
        states in the continuum).

        The levels of the device with *n_cells* cells of every lead, from
        spectrum slicing (*System.get_eig_window*), are the candidates. Each
        is then solved for with the exact evanescent modes of the
        semi-infinite leads (*lead_modes*): a bound state is a null vector of
        the matching equations of *smatrix* without propagating modes. The
        energies are those of the infinite system, whatever *n_cells*, which
        only has to be large enough to give a candidate: a state that decays
        over more cells may be missed. A resonance so narrow that its
        coupling to the leads is below 1e-7 counts as a bound state.

        Every level of the finite system in the window costs a few
        factorizations, so keep to the gap when only its states matter.

        Parameters
        ----------
        e_min, e_max : Real numbers
            Energy window.
        n_cells : Positive integer. Default value 50
            Cells of every lead in the finite system.

        Returns
        -------
        states : **BoundStates**
            Energies, and wave functions on the device.
        '''
        error_handling.energy_window((e_min, e_max), '(e_min, e_max)')
        error_handling.positive_int(n_cells, 'n_cells')
        error_handling.lead_index(0, len(self.leads))
        error_handling.hermitian_matrix(self._ham, self.leads)
        blocks: list = [self._ham]
        rows, cols, data, a = [], [], [], self._ham.shape[0]
        for h0, v, tau, sites in self.leads:
            m = len(h0)
            blocks.append(sp.kron(sp.eye(n_cells), h0) + sp.kron(sp.eye(n_cells, k=1), v)
                          + sp.kron(sp.eye(n_cells, k=-1), v.conj().T))
            r, c = np.meshgrid(sites, np.arange(a, a + m), indexing='ij')
            rows.append(r.ravel())
            cols.append(c.ravel())
            data.append(np.asarray(tau).ravel())
            a += n_cells * m
        link = sp.csc_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(a, a))
        closed = sp.block_diag(blocks, format='csc') + link + link.conj().T
        scale = 1. + abs(closed).max()
        # the finite system shifts the levels: candidates from a little outside too
        margin = 1e-3 * scale
        levels, _ = _window_pairs(closed, e_min - margin, e_max + margin, False, 50)
        energies: list[float] = []
        states: list = []
        for level in levels:
            if any(abs(level - e) < 1e-9 * scale for e in energies):
                continue
            found = self._bound(float(level), 1e-7 * scale)
            if found is None:
                continue
            energy, psi = found
            if e_min <= energy <= e_max and not any(abs(energy - e) < 1e-9 * scale for e in energies):
                energies += [energy] * len(psi)
                states.append(psi)
        order = np.argsort(energies, kind='stable')
        wave = np.concatenate(states) if states else np.zeros((0, self._ham.shape[0]), 'c16')
        return BoundStates(np.array(energies, dtype='f8')[order], wave[order])

    def _bound(self, energy: float, tol: float) -> tuple[float, NDArray[np.complex128]] | None:
        '''
        Private method. The bound states nearest to the candidate *energy*:
        Rayleigh quotient iteration on *_BoundProblem*, until the smallest
        singular value of its matrix stops falling. Returns None unless that
        value is below *tol*, else the energy and the states (one row each).
        '''
        best = np.inf
        while True:
            try:
                problem = _BoundProblem(self, energy)
            except ValueError:  # a band edge of a lead
                break
            value, x = problem.null(1)
            if not value[0] < best / 2:
                break
            best, kept = value[0], problem
            energy = problem.rayleigh(x[:, 0])
        if best > tol:
            return None
        count, size = 4, kept.mat.shape[1]
        while True:
            values, x = kept.null(min(count, size))
            if values[-1] > tol or count >= size:
                break
            count *= 2
        x = x[:, values < tol]
        # orthonormal over the device and the leads
        chol = np.linalg.cholesky(x.conj().T @ (kept.norm @ x))
        psi = np.linalg.solve(chol.conj(), x[:self._ham.shape[0]].T)
        return kept.energy, psi

    # ------------------------------------------------------------------
    # Finite temperature: conductance and thermoelectric coefficients
    # ------------------------------------------------------------------

    def _onsager(
        self, mu: float, temperature: float, lead_in: int, lead_out: int, eta: float | None,
        n_points: int,
    ) -> tuple[float, float, float]:
        r'''
        Private method. The integrals :math:`L_n = \int dE\,(E - \mu)^n\,T(E)
        (-\partial f/\partial E)`, n = 0, 1, 2.
        '''
        energies, weights = _fermi_window(mu, temperature, n_points)
        t = self.transmission(energies, lead_in, lead_out, eta) * weights
        de = energies - mu
        return float(t.sum()), float(np.sum(t * de)), float(np.sum(t * de**2))

    def conductance(
        self, mu: float, temperature: float = 0., lead_in: int = 0, lead_out: int = 1,
        eta: float | None = None, n_points: int = 101,
    ) -> float:
        r'''
        Get the two-terminal linear conductance at a finite temperature, in
        units of :math:`e^2/h`,

        .. math::

            G = \int dE\,\left(-\frac{\partial f}{\partial E}\right)T(E)\, ,

        with the Fermi-Dirac :math:`f` at chemical potential :math:`\mu`. The
        integral runs over :math:`|E - \mu| \le 36k_BT` on *n_points* equally
        spaced energies (the trapezoidal rule, spectrally accurate for
        a smooth :math:`T(E)`). Resolving features of :math:`T(E)` narrower than
        :math:`k_BT` needs more points. At zero temperature it is :math:`T(\mu)`.

        Parameters
        ----------
        mu : Real number
            Chemical potential.
        temperature : Positive real or zero
            Default value 0 (:math:`k_B = 1`).
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real or None
            Default value None (see *transmission*).
        n_points : Positive integer, default 101

        Returns
        -------
        G : Real number
        '''
        error_handling.real_number(mu, 'mu')
        error_handling.positive_real_zero(temperature, 'temperature')
        error_handling.positive_int(n_points, 'n_points')
        if temperature == 0:
            return float(self.transmission([mu], lead_in, lead_out, eta)[0])
        return self._onsager(mu, temperature, lead_in, lead_out, eta, n_points)[0]

    def thermoelectric(
        self, mu: float, temperature: float, lead_in: int = 0, lead_out: int = 1,
        eta: float | None = None, n_points: int = 101,
    ) -> tuple[float, float, float]:
        r'''
        Get the two-terminal thermoelectric coefficients in linear response
        (Sivan and Imry 1986), from :math:`L_n = \int dE\,(E - \mu)^n\,T(E)
        (-\partial f/\partial E)`:

        .. math::

            G = L_0\, ,\qquad S = -\frac{L_1}{T L_0}\, ,\qquad
            \kappa = \frac{1}{T}\left(L_2 - \frac{L_1^2}{L_0}\right)\, ,

        the conductance (:math:`e^2/h`), the thermopower (:math:`k_B/e`, for
        electrons of charge :math:`-e`) and the electronic thermal conductance
        at zero current (:math:`k_B/h` times the energy unit). At low
        temperature they obey the Mott formula
        :math:`S = -\frac{\pi^2}{3}T\,\frac{d\ln T(E)}{dE}` and the
        Wiedemann-Franz law :math:`\kappa = \frac{\pi^2}{3}TG`. The integrals
        are those of *conductance*.

        Parameters
        ----------
        mu : Real number
            Chemical potential.
        temperature : Positive real (:math:`k_B = 1`)
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real or None
            Default value None (see *transmission*).
        n_points : Positive integer, default 101

        Returns
        -------
        G : Real number
        S : Real number (NaN when nothing is transmitted)
        kappa : Real number
        '''
        error_handling.real_number(mu, 'mu')
        error_handling.positive_real(temperature, 'temperature')
        error_handling.positive_int(n_points, 'n_points')
        l0, l1, l2 = self._onsager(mu, temperature, lead_in, lead_out, eta, n_points)
        if l0 < 1e-14:
            return l0, np.nan, l2 / temperature
        return l0, -l1 / (temperature * l0), (l2 - l1**2 / l0) / temperature

    # ------------------------------------------------------------------
    # Multi-terminal conductance, currents and noise
    # ------------------------------------------------------------------

    def transmission_matrix(self, energy: float, eta: float | None = None) -> NDArray[np.float64]:
        r'''
        Get the transmissions :math:`T_{pq}` between every pair of leads at
        one energy, from lead :math:`q` to lead :math:`p` (the diagonal, a
        reflection, is set to 0). By default (*eta* None) they come from one
        scattering matrix (*smatrix*), :math:`T_{pq} = \sum_{ab}|S_{ab}|^2`
        over its block from :math:`q` to :math:`p`; with a broadening *eta*,
        from the Caroli formula :math:`\mathrm{Tr}[\Gamma_pG^r\Gamma_qG^a]`
        (see *transmission*).

        Parameters
        ----------
        energy : Real number
        eta : Positive real or None, default None

        Returns
        -------
        T : Real ndarray, shape (n_leads, n_leads)
        '''
        n = len(self.leads)
        if self._exact(eta):
            s = self.smatrix(energy)
            return np.array([[s.transmission(p, q) if p != q else 0. for q in range(n)] for p in range(n)])
        eta = 1e-9 if eta is None else eta
        lead_sites = np.unique(np.concatenate([np.asarray(sites, dtype=int).ravel()
                                               for _, _, _, sites in self.leads]))
        g, gam = self._green_columns(energy, eta, lead_sites, lead_sites)
        at = [np.searchsorted(lead_sites, sites) for _, _, _, sites in self.leads]
        out = np.zeros((n, n))
        for p in range(n):
            for q in range(n):
                if p != q:
                    gpq = g[np.ix_(at[p], at[q])]
                    out[p, q] = np.trace(gam[p] @ gpq @ gam[q] @ gpq.conj().T).real
        return out

    def conductance_matrix(
        self, energy: float, eta: float | None = None, temperature: float = 0., n_points: int = 101,
    ) -> NDArray[np.float64]:
        r'''
        Get the Landauer-Buttiker conductance matrix (Buttiker 1986), in units
        of :math:`e^2/h`: the linear-response currents flowing *into* the
        device from each lead, :math:`I_p = \sum_q G_{pq}V_q`, with

        .. math::

            G_{pq} = -T_{pq}\ (p\neq q)\, ,\qquad G_{pp} = \sum_{q\neq p}T_{qp}\, .

        Its rows and columns add up to zero (current conservation, and no
        current at equal voltages). At a finite *temperature* it is averaged
        over the Fermi window, :math:`\int dE\,(-\partial f/\partial E)\,G(E)`
        (see *conductance*). The transmissions come from *transmission_matrix*.

        Parameters
        ----------
        energy : Real number
            Fermi energy (chemical potential).
        eta : Positive real number, default None
            None: the exact modes of the leads. A number: Green's functions of
            leads broadened by *eta*. See *transmission*.
        temperature : Positive real or zero
            Default value 0 (:math:`k_B = 1`).
        n_points : Positive integer, default 101
            Energies in the
            Fermi window, at a finite temperature.

        Returns
        -------
        G : Real ndarray, shape (n_leads, n_leads)
        '''
        error_handling.positive_real_zero(temperature, 'temperature')
        error_handling.positive_int(n_points, 'n_points')
        if temperature > 0:
            energies, weights = _fermi_window(energy, temperature, n_points)
            return np.asarray(sum(w * g for g, w in zip(
                self._map(lambda e: self.conductance_matrix(e, eta), energies), weights)))
        t = self.transmission_matrix(energy, eta)
        return np.diag(t.sum(axis=0)) - t

    def four_terminal_resistance(
        self, energy: float, current: tuple[int, int], voltage: tuple[int, int], eta: float | None = None,
        temperature: float = 0., n_points: int = 101,
    ) -> float:
        r'''
        Get a four-terminal (or two-terminal) resistance from the
        Landauer-Buttiker equations: a current :math:`I` enters through lead
        ``current[0]`` and leaves through ``current[1]``, every other lead is
        an ideal voltage probe (no net current), and the result is
        :math:`R = (V_a - V_b)/I` with ``voltage = (a, b)``, in units of
        :math:`h/e^2`. On a Hall bar, a longitudinal pair gives
        :math:`R_{xx}` and a transverse pair :math:`R_{xy}`; in the quantum
        Hall regime with :math:`\nu` edge channels, :math:`|R_{xy}| = 1/\nu`
        and :math:`R_{xx} = 0` (Buttiker 1988).

        Parameters
        ----------
        energy : Real number
            Fermi energy.
        current : Tuple of two distinct lead indices (source, drain)
        voltage : Tuple of two lead indices (a, b)
        eta : Positive real number, default None
            None: the exact modes of the leads. A number: Green's functions of
            leads broadened by *eta*. See *transmission*.
        temperature : Positive real or zero
            Default value 0 (see *conductance_matrix*).
        n_points : Positive integer, default 101

        Returns
        -------
        R : Real number
        '''
        error_handling.lead_pair(current, len(self.leads), 'current', True)
        error_handling.lead_pair(voltage, len(self.leads), 'voltage', False)
        g = self.conductance_matrix(energy, eta, temperature, n_points)
        source, drain = current
        keep = [p for p in range(len(self.leads)) if p != drain]  # the drain is grounded
        currents = np.zeros(len(keep))
        currents[keep.index(source)] = 1.
        volts = np.zeros(len(self.leads))
        volts[keep] = LA.solve(g[np.ix_(keep, keep)], currents)
        return float(volts[voltage[0]] - volts[voltage[1]])

    def _bond_list(
        self, energy: float, lead: int, eta: float | None,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        r'''
        Private method. The bond currents of *bond_currents* on the bonds
        :math:`i \neq j` of the device (the nonzero :math:`H_{ij}`): rows,
        columns and currents. By default :math:`A^{(q)}_{ji}` comes from the
        scattering states, otherwise from the Green's function columns of
        the lead (*_green_columns*).
        '''
        error_handling.lead_index(lead, len(self.leads))
        h = self._ham.tocoo()
        bond = h.row != h.col
        rows, cols, hij = h.row[bond], h.col[bond], h.data[bond]
        if self._exact(eta):
            psi = self.wave_function(energy, lead)
            a_ji = np.sum(psi[:, cols] * psi[:, rows].conj(), axis=0)
        else:
            eta = 1e-9 if eta is None else eta
            g, gam = self._green_columns(energy, eta, self.leads[lead][3])
            a_ji = np.sum((g[cols] @ gam[lead]) * g[rows].conj(), axis=1)
        return rows, cols, -2 * np.imag(hij * a_ji)

    def bond_currents(self, energy: float, lead: int, eta: float | None = None) -> NDArray[np.float64]:
        r'''
        Get the bond currents carried, per unit energy, by the electrons
        injected from one lead (the non-equilibrium current when that lead's
        electrochemical potential is raised),

        .. math::

            J_{i\to j} = -2\,\mathrm{Im}\left[H_{ij}\,A^{(q)}_{ji}\right]\, ,\qquad
            A^{(q)} = G^r\Gamma_qG^a = \sum_a\psi_a\psi_a^\dagger\, ,

        in units of :math:`e/h` per unit energy: summed over a cross-section
        of a two-terminal device, it is the transmission :math:`T(E)`. The
        matrix is antisymmetric, and the currents are conserved at every
        site not touched by a lead. By default (*eta* None) :math:`A^{(q)}`
        comes from the scattering states :math:`\psi_a` of the lead
        (*wave_function*, unit current), on the bonds of the sparse device
        only; with a broadening *eta*, from the columns of :math:`G^r` on the
        lead's sites (one sparse factorization).

        Parameters
        ----------
        energy : Real number
        lead : Integer
            Injecting lead.
        eta : Positive real or None, default None

        Returns
        -------
        J
            Real ndarray, shape of *ham*: J[i, j] is the current
            from site i to site j.
        '''
        rows, cols, j = self._bond_list(energy, lead, eta)
        n = self._ham.shape[0]
        return sp.csr_matrix((j, (rows, cols)), shape=(n, n)).toarray()

    def local_currents(
        self, energy: float, lead: int, positions: ArrayLike, eta: float | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the current density vector on every site from the bond currents
        (*bond_currents*): half of the currents of the bonds leaving the
        site, along their bond vectors,
        :math:`\mathbf{j}_i = \frac12\sum_jJ_{i\to j}(\mathbf{r}_j - \mathbf{r}_i)`.
        It never builds a dense matrix of the device.

        Parameters
        ----------
        energy : Real number
        lead : Integer
            Injecting lead.
        positions : Real array, shape (n_sites, d)
            Site positions
            (e.g. ``np.column_stack([lat.coor['x'], lat.coor['y']])``).
        eta : Positive real or None, default None

        Returns
        -------
        j : Real ndarray, shape (n_sites, d)
        '''
        positions = np.asarray(positions, dtype='f8')
        error_handling.site_positions(positions, self._ham.shape[0])
        rows, cols, bonds = self._bond_list(energy, lead, eta)
        out = np.zeros_like(positions)
        np.add.at(out, rows, 0.5 * bonds[:, None] * (positions[cols] - positions[rows]))
        return out

    # ------------------------------------------------------------------
    # Densities, currents and torques of an operator
    # ------------------------------------------------------------------

    def _operator(
        self, energy: float, lead: int | None, op: ArrayLike,
    ) -> tuple[NDArray[np.complex128], sp.csr_matrix, int]:
        r'''
        Private method. The scattering states of a lead (of every lead for
        None) as columns, the block-diagonal matrix of the site operator
        *op* on the device, and the number of orbitals of a site.
        '''
        n = self._ham.shape[0]
        mat = np.asarray(op, dtype='c16')
        error_handling.site_operator(mat, n)
        m = mat.shape[-1]
        blocks = np.broadcast_to(mat, (n // m, m, m))
        if lead is not None:
            error_handling.lead_index(lead, len(self.leads))
        _, sol = self._scattering(energy, list(range(len(self.leads))) if lead is None else [lead])
        k = np.arange(n // m)
        return sol[:n], sp.bsr_matrix((blocks, k, np.arange(n // m + 1)), shape=(n, n)).tocsr(), m

    def density(self, energy: float, lead: int | None, op: ArrayLike) -> NDArray[np.float64]:
        r'''
        Get the density of a site operator :math:`M` (a spin component, an
        orbital moment) that the scattering states of a lead carry per unit
        energy, :math:`\rho_i(E) = \frac{1}{2\pi}\sum_a
        \psi_{a,i}^\dagger M\psi_{a,i}`, with :math:`\psi_{a,i}` the
        orbitals of site :math:`i`. The identity gives the local density of
        states (*ldos*). A difference of chemical potentials
        :math:`\delta\mu` between the leads accumulates :math:`\delta\mu`
        times the density of the raised lead.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.
        lead : Integer or None
            Injecting lead, None for the sum over every lead (equilibrium).
        op : Hermitian array, shape (m, m) or (n_sites, m, m)
            Operator on the *m* orbitals of a site, the same on every site or
            one per site. Orbitals :math:`m i, \dots, m i + m - 1` of the
            device belong to site *i* (up and down for *m* = 2, e.g.
            ``kspace.PAULI['z']``).

        Returns
        -------
        rho : Real ndarray, shape (n_sites,)

        Examples
        --------
        Example usage::

            sz = tr.density(0.5, 0, np.diag([1, -1]))
        '''
        psi, mat, m = self._operator(energy, lead, op)
        local = np.sum(psi.conj() * (mat @ psi), axis=1).real / (2 * np.pi)
        return local.reshape(-1, m).sum(1)

    def current(
        self, energy: float, lead: int | None, op: ArrayLike, positions: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the bond currents of a site operator :math:`M` carried, per unit
        energy, by the scattering states of a lead,

        .. math::

            J_{i\to j} = -\mathrm{Im}\sum_a\psi_{a,i}^\dagger
            (M_iH_{ij} + H_{ij}M_j)\psi_{a,j}\, ,

        the symmetrized current :math:`\frac12\{M, v\}`. The identity gives
        *bond_currents* and its units. :math:`J` is antisymmetric, but it is
        not conserved when :math:`M` does not commute with the Hamiltonian:
        :math:`\sum_jJ_{i\to j}` is then the torque *source*.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.
        lead : Integer or None
            Injecting lead, None for the sum over every lead (the equilibrium
            currents, e.g. the spin currents of Rashba coupling).
        op : Hermitian array, shape (m, m) or (n_sites, m, m)
            Operator on the *m* orbitals of a site (see *density*).
        positions : Real array, shape (n_sites, d), or None, default None
            Site positions, to get the current vector of every site,
            :math:`\frac12\sum_jJ_{i\to j}(\mathbf{r}_j - \mathbf{r}_i)`,
            without building a dense matrix.

        Returns
        -------
        J
            Real ndarray, shape (n_sites, n_sites): J[i, j] is the current
            from site i to site j. With *positions*, shape (n_sites, d).
        '''
        psi, mat, m = self._operator(energy, lead, op)
        n = self._ham.shape[0] // m
        pair = (mat @ self._ham + self._ham @ mat).tocoo()
        i, j = pair.row // m, pair.col // m
        bond = i != j
        values = -np.imag(pair.data * np.sum(psi[pair.row].conj() * psi[pair.col], axis=1))[bond]
        out = sp.csr_matrix((values, (i[bond], j[bond])), shape=(n, n))
        if positions is None:
            return out.toarray()
        r = np.asarray(positions, dtype='f8')
        error_handling.site_positions(r, n)
        return 0.5 * (out @ r - np.asarray(out.sum(1)) * r)

    def source(self, energy: float, lead: int | None, op: ArrayLike) -> NDArray[np.float64]:
        r'''
        Get the rate at which the Hamiltonian creates a site operator
        :math:`M`, per unit energy, in the scattering states of a lead (the
        torque when :math:`M` is a spin): the expectation value of
        :math:`i[H, M]`,

        .. math::

            \tau_i = \mathrm{Im}\sum_a\sum_j\psi_{a,i}^\dagger
            (M_iH_{ij} - H_{ij}M_j)\psi_{a,j}\, ,

        the part of a bond being shared between its two sites. The states are
        stationary, so that :math:`\sum_jJ_{i\to j} = \tau_i` with the
        bond currents of *current*, on every site that no lead touches. The
        reaction, the torque *on* a magnetization that is held fixed, is
        :math:`-\tau`.

        Parameters
        ----------
        energy : Real number
            Energy, not at a band edge of a lead.
        lead : Integer or None
            Injecting lead, None for the sum over every lead.
        op : Hermitian array, shape (m, m) or (n_sites, m, m)
            Operator on the *m* orbitals of a site (see *density*).

        Returns
        -------
        tau : Real ndarray, shape (n_sites,), in the units of *current*
        '''
        psi, mat, m = self._operator(energy, lead, op)
        rate = np.sum(psi.conj() * ((mat @ self._ham - self._ham @ mat) @ psi), axis=1).imag
        return rate.reshape(-1, m).sum(1)

    def transmission_eigenvalues(
        self, energy: float, lead_in: int = 0, lead_out: int = 1, eta: float | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the transmission eigenvalues :math:`T_n`, eigenvalues of
        :math:`t^\dagger t`: their sum is the transmission. By default (*eta*
        None) :math:`t` is the block of the scattering matrix from
        *lead_in* to *lead_out* (*smatrix*), and the list is padded with the
        zeros of the closed channels; with a broadening *eta* it is
        :math:`t = \Gamma_{out}^{1/2}G^r\Gamma_{in}^{1/2}` (and, as a
        fallback, with *eta* = 1e-9 for *lead_in* = *lead_out*).

        Parameters
        ----------
        energy : Real number
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real or None, default None

        Returns
        -------
        T_n
            Real ndarray, in decreasing order, of length
            min(len(sites_in), len(sites_out)).
        '''
        error_handling.lead_index(lead_in, len(self.leads))
        error_handling.lead_index(lead_out, len(self.leads))
        s_in, s_out = self.leads[lead_in][3], self.leads[lead_out][3]
        if self._exact(eta) and lead_in != lead_out:
            t = self._amplitudes(energy, lead_in, lead_out)
            vals = np.linalg.svd(t, compute_uv=False) ** 2 if t.size else np.zeros(0)
            # at most min(len(s_in), len(s_out)) channels transmit: the others are zeros
            out = np.zeros(min(len(s_in), len(s_out)))
            out[:min(len(out), len(vals))] = vals[:len(out)]
            return out
        eta = 1e-9 if eta is None else eta
        g, gam = self._green_columns(energy, eta, s_in, s_out)
        return _eigen_transmissions(gam[lead_out], g, gam[lead_in])

    def shot_noise(
        self, energies: ArrayLike, lead_in: int = 0, lead_out: int = 1, eta: float | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the zero-temperature shot-noise factor :math:`\sum_nT_n(1-T_n)`
        (Lesovik 1989; Buttiker 1990): the noise power at bias :math:`V` is
        :math:`S = 2\frac{e^3|V|}{h}\sum_nT_n(1-T_n)` (per spin).

        Parameters
        ----------
        energies : Real array
            Energies.
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real number, default None
            None: the exact modes of the leads. A number: Green's functions of
            leads broadened by *eta*. See *transmission*.

        Returns
        -------
        noise : Real ndarray, same length as *energies*
        '''
        error_handling.frequencies(energies, 'energies')
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        return np.array(self._map(lambda e: _noise(self.transmission_eigenvalues(e, lead_in, lead_out, eta)),
                                  energies), dtype='f8')

    def fano_factor(
        self, energies: ArrayLike, lead_in: int = 0, lead_out: int = 1, eta: float | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the Fano factor of the zero-temperature shot noise,

        .. math::

            F = \frac{\sum_nT_n(1-T_n)}{\sum_nT_n}\, ,

        the noise in units of the Poisson value :math:`2e|I|`: 0 for a
        ballistic conductor (every :math:`T_n` is 0 or 1), close to 1 for a
        tunnel barrier, 1/3 for a diffusive wire (Beenakker and Buttiker 1992).

        Parameters
        ----------
        energies : Real array
            Energies.
        lead_in : Integer, default 0
        lead_out : Integer, default 1
        eta : Positive real number, default None
            None: the exact modes of the leads. A number: Green's functions of
            leads broadened by *eta*. See *transmission*.

        Returns
        -------
        F
            Real ndarray, same length as *energies* (NaN where
            nothing is transmitted).
        '''
        error_handling.frequencies(energies, 'energies')
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        return np.array(self._map(lambda e: _fano(self.transmission_eigenvalues(e, lead_in, lead_out, eta)),
                                  energies), dtype='f8')


def _fermi_window(
    mu: float, temperature: float, n_points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. Energies and weights of the trapezoidal rule for
    :math:`\int dE\,(-\partial f/\partial E)\,F(E)`, on *n_points* equally
    spaced energies with :math:`|E - \mu| \le 36T` (the weight is below
    1e-15 beyond). The weights add up to 1.
    '''
    x = np.linspace(-36., 36., n_points) if n_points > 1 else np.zeros(1)
    w = 1 / (4 * np.cosh(x / 2) ** 2)
    return mu + temperature * x, w / w.sum()


def _sqrt_psd(mat: NDArray[np.complex128]) -> NDArray[np.complex128]:
    '''
    Private function. Square root of a positive semi-definite Hermitian matrix.
    '''
    w, u = np.linalg.eigh(0.5 * (mat + mat.conj().T))
    return (u * np.sqrt(np.clip(w, 0., None))) @ u.conj().T


def _eigen_transmissions(
    gam_out: NDArray[np.complex128], g: NDArray[np.complex128], gam_in: NDArray[np.complex128],
) -> NDArray[np.float64]:
    r'''
    Private function. Transmission eigenvalues: the squared singular values
    of :math:`\Gamma_{out}^{1/2}G\,\Gamma_{in}^{1/2}` (*g* the block of the
    Green's function from the input to the output sites).
    '''
    t = _sqrt_psd(gam_out) @ g @ _sqrt_psd(gam_in)
    return np.linalg.svd(t, compute_uv=False) ** 2


def _noise(t: NDArray[np.float64]) -> float:
    '''
    Private function. Shot-noise factor sum T_n (1 - T_n).
    '''
    return float(np.sum(t * (1 - t)))


def _fano(t: NDArray[np.float64]) -> float:
    '''
    Private function. Fano factor from transmission eigenvalues (NaN if none transmit).
    '''
    total = t.sum()
    return _noise(t) / float(total) if total > 1e-12 else np.nan


def slices_from_positions(x: ArrayLike, tol: float = 1e-6) -> list[list[int]]:
    r'''
    Group the sites of a device into slices of equal coordinate *x* (e.g.
    the columns of a strip along :math:`x`), ordered by increasing *x*, for
    *RecursiveTransport*.

    Parameters
    ----------
    x : Real array
        One coordinate per site (e.g. ``lat.coor['x']``).
    tol : Positive real, default 1e-6
        Coordinates closer than
        *tol* belong to the same slice.

    Returns
    -------
    slices : List of lists of site indices
    '''
    x = np.asarray(x, dtype='f8').ravel()
    error_handling.ndarray_empty(x, 'x')
    error_handling.positive_real(tol, 'tol')
    order = np.argsort(x, kind='stable')
    breaks = np.flatnonzero(np.diff(x[order]) > tol) + 1
    return [sorted(s.tolist()) for s in np.split(order, breaks)]


class RecursiveTransport(_EnergyWorkers):
    r'''
    Two-terminal transport through a long quasi-1D device by the recursive
    Green's function method (Thouless and Kirkpatrick 1981; Lee and Fisher
    1981; MacKinnon 1985). The device is cut into slices :math:`1\dots N`,
    each coupled only to its neighbours, with the left lead on slice 1 and
    the right lead on slice :math:`N`. The left-connected Green's functions

    .. math::

        g_1 = [z - H_{11} - \Sigma_L]^{-1}\, ,\qquad
        g_{i} = [z - H_{ii} - H_{i,i-1}\,g_{i-1}H_{i-1,i}]^{-1}\, ,

    (:math:`\Sigma_R` added in the last one, :math:`z = E + i\eta`) and the
    propagator :math:`G_{i1} = g_iH_{i,i-1}G_{i-1,1}` give
    :math:`T = \mathrm{Tr}[\Gamma_RG_{N1}\Gamma_LG_{N1}^\dagger]`. The cost
    grows linearly with the length, and only slice-sized matrices are
    inverted, never the whole device (compare *Transport*, which inverts
    the dense device matrix).

    Parameters
    ----------
    ham : Square matrix, sparse (preferred for long devices) or dense
        Device Hamiltonian.
    slices : List of lists of site indices
        A partition of the device into slices, ordered from the left lead to
        the right one, with hoppings between neighbouring slices only (see
        *slices_from_positions*).
    left : Tuple (h0, v, coupling)
        The left lead (see *Transport.add_lead*), with a coupling of shape
        (len(slices[0]), len(h0)), its rows in the order of ``slices[0]``.
    right : Tuple (h0, v, coupling): the right lead, coupled to ``slices[-1]``

    Examples
    --------
    Example usage::

        slices = slices_from_positions(lat.coor['x'])
        rgf = RecursiveTransport(sys.ham, slices, (h0, v_left, tau), (h0, v_right, tau))
        T = rgf.transmission(energies)
    '''

    def __init__(self, ham, slices: list[list[int]], left: tuple, right: tuple) -> None:
        ham = sp.csr_matrix(ham, dtype='c16')
        error_handling.square_matrix(ham, 'ham')
        error_handling.slices(slices, ham.shape[0])
        label = np.empty(ham.shape[0], dtype=int)
        pos = np.empty(ham.shape[0], dtype=int)
        for n, s in enumerate(slices):
            label[s] = n
            pos[s] = np.arange(len(s))
        coo = ham.tocoo()
        coo.sum_duplicates()
        lr, lc = label[coo.row], label[coo.col]
        error_handling.block_tridiagonal(int(np.abs(lr - lc).max(initial=0)))
        self.slices = [list(s) for s in slices]
        sizes = [len(s) for s in self.slices]
        self.blocks = [np.zeros((m, m), 'c16') for m in sizes]
        self.couplings = [np.zeros((m, k), 'c16') for m, k in zip(sizes[:-1], sizes[1:])]
        # scatter every nonzero entry into its block (lc == lr) or coupling
        # (lc == lr + 1), grouped by slice; the lower couplings are their adjoints
        for target, keep in ((self.blocks, lr == lc), (self.couplings, lc == lr + 1)):
            order = np.argsort(lr[keep], kind='stable')
            rows, cols = pos[coo.row[keep]][order], pos[coo.col[keep]][order]
            vals, owner = coo.data[keep][order], lr[keep][order]
            bounds = np.searchsorted(owner, np.arange(len(target) + 1))
            for n, mat in enumerate(target):
                a, b = bounds[n], bounds[n + 1]
                mat[rows[a:b], cols[a:b]] = vals[a:b]
        self.leads = []
        for lead, s in ((left, self.slices[0]), (right, self.slices[-1])):
            error_handling.lead_tuple(lead)
            h0 = np.atleast_2d(np.asarray(lead[0], dtype='c16'))
            v = np.atleast_2d(np.asarray(lead[1], dtype='c16'))
            error_handling.lead(h0, v)
            tau = np.atleast_2d(np.asarray(lead[2], dtype='c16'))
            error_handling.lead_coupling(tau, list(range(len(s))), len(h0), len(s))
            self.leads.append((h0, v, tau))

    def _propagator(self, energy: float, eta: float) -> tuple:
        r'''
        Private method. :math:`G_{N1}` and the broadenings of the two leads.
        '''
        sig = [tau @ surface_green(h0, v, energy, eta) @ tau.conj().T for h0, v, tau in self.leads]
        gam = [1j * (s - s.conj().T) for s in sig]
        z = energy + 1j * eta
        last = len(self.blocks) - 1
        g: Any = None
        g_n1: Any = None
        for i, h in enumerate(self.blocks):
            a = z * np.eye(len(h)) - h
            if i == 0:
                a = a - sig[0]
            else:
                v = self.couplings[i - 1]
                a = a - v.conj().T @ g @ v
            if i == last:
                a = a - sig[1]
            g = LA.inv(a)
            g_n1 = g if i == 0 else g @ self.couplings[i - 1].conj().T @ g_n1
        return g_n1, gam

    def transmission(self, energies: ArrayLike, eta: float = 1e-9) -> NDArray[np.float64]:
        r'''
        Get the transmission from the left lead to the right one: the same
        as *Transport.transmission* for the same device and leads.

        Parameters
        ----------
        energies : Real array
            Energies.
        eta : Positive real, default 1e-9

        Returns
        -------
        T : Real ndarray, same length as *energies*
        '''
        error_handling.frequencies(energies, 'energies')
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        error_handling.positive_real(eta, 'eta')

        def caroli(e):
            g, (gam_l, gam_r) = self._propagator(e, eta)
            return np.trace(gam_r @ g @ gam_l @ g.conj().T).real
        return np.array(self._map(caroli, energies), dtype='f8')

    def transmission_eigenvalues(self, energy: float, eta: float = 1e-9) -> NDArray[np.float64]:
        r'''
        Get the transmission eigenvalues (see *Transport.transmission_eigenvalues*).

        Parameters
        ----------
        energy : Real number
        eta : Positive real, default 1e-9

        Returns
        -------
        T_n : Real ndarray, in decreasing order
        '''
        error_handling.real_number(energy, 'energy')
        error_handling.positive_real(eta, 'eta')
        g, (gam_l, gam_r) = self._propagator(energy, eta)
        return _eigen_transmissions(gam_r, g, gam_l)

    def fano_factor(self, energies: ArrayLike, eta: float = 1e-9) -> NDArray[np.float64]:
        r'''
        Get the Fano factor of the shot noise (see *Transport.fano_factor*).

        Parameters
        ----------
        energies : Real array
            Energies.
        eta : Positive real, default 1e-9

        Returns
        -------
        F : Real ndarray, same length as *energies*
        '''
        error_handling.frequencies(energies, 'energies')
        energies = np.atleast_1d(np.asarray(energies, dtype='f8'))
        return np.array(self._map(lambda e: _fano(self.transmission_eigenvalues(e, eta)), energies), dtype='f8')
