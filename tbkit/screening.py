r"""
Response of Bloch models (:class:`~tbkit.kspace.KSpace`, 1D to 3D) at a
finite wave vector, and to a point impurity.

* :func:`lindhard` -- the Lindhard function :math:`\chi_0(\mathbf{q}, \omega)`,
  summed over the orbitals or as a matrix in them.
* :func:`rpa` -- the random-phase approximation for a multi-orbital
  interaction; :func:`stoner_interaction` -- the Hubbard :math:`U` at which
  the paramagnet becomes unstable at :math:`\mathbf{q}`.
* :func:`spin_susceptibility` -- the coupled charge and spin response of a
  spinful model, with a Hubbard interaction.
* :func:`dielectric_function`, :func:`loss_function` and
  :func:`plasmon_energies` -- screening by the Coulomb interaction.
* :func:`impurity_ldos` and :func:`quasiparticle_interference` -- the
  Friedel oscillations of the local density of states around a point
  impurity (T-matrix), and their Fourier transform.

Units: :math:`\hbar = 1`, energies in the units of the hoppings, lengths in
those of *prim_vec*. Wave vectors are Cartesian, in the units and axes of
*KSpace.rec_vec_k*. The responses are per unit cell and count each orbital
once: a spinless model gives the response *per spin*.

:math:`\chi_0` is the change of the density of the independent electrons
per unit of potential energy, :math:`\delta n = \chi_0\,\delta V`: it is
negative in the static limit. Much of the literature on magnetism uses
:math:`-\chi_0`.

The density operator :math:`e^{-i\mathbf{q}\cdot\mathbf{r}}` takes the
orbital positions with ``positions=True`` (the default). Position matrix
elements between different orbitals (a Wannier90 ``_tb.dat`` model) are
refused: pass ``positions=False``, or read the model with
``elements=False``. So are overlap matrices.

Examples
--------
Example usage::

    from tbkit.screening import lindhard, stoner_interaction
    chi0 = lindhard(square, (np.pi, np.pi), temperature=0.05, nk=64)
    u_c = stoner_interaction(square, (np.pi, np.pi), temperature=0.05, nk=64)
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

import tbkit.error_handling as error_handling
import tbkit.occupation as occupation
from tbkit.kspace import PAULI, KSpace


# energies closer than this are degenerate, or at the Fermi level
_DEGENERATE = 1e-9
# largest number of elements of the temporary arrays
_CHUNK = 2 ** 20
# the densities of a site: charge, and spin along x, y and z
_SPINS = np.array([PAULI[axis] for axis in ('0', 'x', 'y', 'z')])


def _model(ks: KSpace, positions: bool, method: str) -> None:
    '''
    Private function. Validate the model: a static, Hermitian KSpace in an
    orthogonal basis, without position elements between the orbitals.
    '''
    error_handling.kspace(ks, KSpace)
    ks._check_static()
    error_handling.hermitian_model(ks.is_hermitian())
    error_handling.boolean(positions, 'positions')
    error_handling.no_overlap(ks._overlap_hop)
    error_handling.no_position_elements(positions and bool(ks._position_hop), method)


def _sizes(ks: KSpace, nk: int | tuple[int, ...]) -> tuple[int, ...]:
    '''
    Private function. The numbers of k-points of *mesh_grid* as a tuple.
    '''
    return nk if isinstance(nk, tuple) else (nk,) * ks.dim


def _mesh_steps(
    ks: KSpace, q: NDArray[np.float64], sizes: tuple[int, ...],
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    '''
    Private function. The wave vectors *q* (nq, dim) in steps of the mesh,
    rounded to integers, and whether each is on the mesh.
    '''
    steps = q @ np.linalg.inv(ks.rec_vec_k) * np.array(sizes)
    whole = np.rint(steps)
    return whole.astype(np.int64), np.all(np.abs(steps - whole) < 1e-7, axis=1)


def _phases(ks: KSpace, q: NDArray[np.float64], positions: bool) -> NDArray[np.complex128]:
    r'''
    Private function. :math:`e^{-i\mathbf{q}\cdot\boldsymbol\tau_a}`, shape
    (nq, norb); ones without *positions*.
    '''
    if not positions:
        return np.ones((len(q), ks.norb), dtype='c16')
    return np.exp(-1j * q @ (ks.orbital_positions() @ ks.k_basis).T)


def _occupations(
    en: NDArray[np.float64], e_fermi: float, temperature: float,
) -> NDArray[np.float64]:
    '''
    Private function. Fermi-Dirac occupations, with the levels at the Fermi
    level up to rounding errors half filled at T = 0.
    '''
    x = en - e_fermi
    return occupation.fermi_dirac(np.where(np.abs(x) < _DEGENERATE, 0., x), 0., temperature)


def _pair_sum(
    states: tuple[NDArray, NDArray, NDArray], shifted: tuple[NDArray, NDArray, NDArray],
    phase: NDArray[np.complex128], omega: NDArray[np.float64] | None,
    temperature: float, eta: float, orbitals: bool, spins: bool = False,
) -> NDArray[np.complex128]:
    '''
    Private function. The Lindhard sum over the pairs of the *states*
    (energies, eigenvectors, occupations) at k and the *shifted* ones at
    k + q, shape (nw, 1) or, with *orbitals*, (nw, norb^2), in the charge
    and three spin densities of each site with *spins*. The static limit,
    without broadening, for *omega* None (nw = 1).
    '''
    en, vec, f = states
    en_q, vec_q, f_q = shifted
    nk, norb = en.shape
    width_1 = 2 * norb if spins else norb
    width = width_1 ** 2 if orbitals else 1
    total = np.zeros((1 if omega is None else len(omega), width), dtype='c16')
    chunk = max(1, _CHUNK // norb ** 4)
    for k0 in range(0, nk, chunk):
        cut = slice(k0, k0 + chunk)
        de = en_q[cut, None, :] - en[cut, :, None]
        diff = f[cut, :, None] - f_q[cut, None, :]
        if omega is None:
            close = np.abs(de) < _DEGENERATE
            weight = -diff / np.where(close, 1., de)
            weight[close] = 0.
            if temperature > 0:
                slope = -f[cut] * (1 - f[cut]) / temperature
                weight[close] = np.broadcast_to(slope[:, :, None], de.shape)[close]
        else:
            weight = diff
        k, n, m = np.nonzero(weight)
        w, c = weight[k, n, m], de[k, n, m]
        # matrix elements of the density of each orbital, (pairs, norb)
        bra, ket = vec[cut][k, :, n].conj(), vec_q[cut][k, :, m] * phase
        if spins:
            elem = np.einsum('pas,mst,pat->pam', bra.reshape(len(k), norb // 2, 2), _SPINS,
                             ket.reshape(len(k), norb // 2, 2), optimize=True).reshape(len(k), width_1)
        else:
            elem = bra * ket
        if orbitals:
            dens = (elem[:, :, None] * elem.conj()[:, None, :]).reshape(len(k), width)
        else:
            dens = (np.abs(elem.sum(axis=1)) ** 2 + 0j)[:, None]
        dens *= w[:, None]
        if omega is None:
            total[0] += dens.sum(axis=0)
            continue
        block = max(1, _CHUNK // len(omega))
        for p0 in range(0, len(c), block):
            kernel = 1. / (omega[:, None] - c[None, p0:p0 + block] + 1j * eta)
            total += np.einsum('wp,pc->wc', kernel, dens[p0:p0 + block])
    return total / nk


def lindhard(
    ks: KSpace, q: ArrayLike, omega: ArrayLike | None = None, e_fermi: float = 0.,
    temperature: float = 0., eta: float = 0.01, nk: int | tuple[int, ...] = 100,
    positions: bool = True, orbitals: bool = False,
) -> Any:
    r'''
    Get the Lindhard function, the density response of independent electrons

    .. math::

        \chi_0^{ab}(\mathbf{q}, \omega) = \frac{1}{N_k}\sum_{\mathbf{k}nm}
        \frac{f_{n\mathbf{k}} - f_{m\mathbf{k}+\mathbf{q}}}
        {\omega + E_{n\mathbf{k}} - E_{m\mathbf{k}+\mathbf{q}} + i\eta}\,
        M^a_{nm} M^{b*}_{nm}, \qquad
        M^a_{nm} = c^*_{an}(\mathbf{k})\,c_{am}(\mathbf{k}+\mathbf{q})\,
        e^{-i\mathbf{q}\cdot\boldsymbol\tau_a},

    or, by default, its sum over the orbitals :math:`a, b`, the response of
    the total density to a potential :math:`e^{i\mathbf{q}\cdot\mathbf{r}}`.
    For *q* on the mesh the states at :math:`\mathbf{k}+\mathbf{q}` are those
    of the mesh, and the result is exactly the response of the periodic
    system of *nk* cells; for other *q* they are computed again.

    Parameters
    ----------
    ks : **KSpace** instance
        1D to 3D, Hermitian.
    q : List of *dim* real numbers, or real ndarray, shape (nq, dim)
        Cartesian wave vector(s).
    omega : Real number or array, default None
        Frequencies. None is the static limit, taken without broadening:
        degenerate pairs contribute :math:`\partial f/\partial E` at finite
        temperature, and nothing at zero temperature.
    e_fermi : Real number, default 0
    temperature : Nonnegative real number, default 0
        :math:`k_B T`. At zero temperature a mesh describes a metal only for
        wave vectors of several mesh steps.
    eta : Positive real number, default 0.01
        Broadening, for a given *omega* only. It should exceed the level
        spacing of the mesh.
    nk : Positive integer, or tuple of *dim* positive integers, default 100
    positions : Boolean, default True
        Include the orbital positions in the density operator.
    orbitals : Boolean, default False
        Return the matrix in the orbitals.

    Returns
    -------
    chi0 : Complex number or ndarray
        Shape (nq,) (no axis for a single *q*), followed by the shape of
        *omega*, and by (norb, norb) with *orbitals*. Per unit cell, each
        orbital counted once. The static sum over the orbitals is real.
    '''
    _model(ks, positions, 'lindhard')
    error_handling.k_points(q, 'q', ks.dim)
    if omega is not None:
        error_handling.frequencies(omega, 'omega')
    error_handling.real_number(e_fermi, 'e_fermi')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_real(eta, 'eta')
    error_handling.boolean(orbitals, 'orbitals')
    chi0 = _response(ks, q, omega, e_fermi, temperature, eta, nk, positions, orbitals)
    if omega is None and not orbitals:
        chi0 = chi0.real
    shape = (() if np.ndim(q) == 1 else (len(chi0),)) + np.shape(omega if omega is not None else 0.)
    return chi0.reshape(shape + ((ks.norb, ks.norb) if orbitals else ()))[()]


def _response(ks, q, omega, e_fermi, temperature, eta, nk, positions, orbitals, spins=False) -> NDArray:
    '''
    Private function. The sum of *_pair_sum* over the mesh for every *q*,
    shape (nq, nw, width).
    '''
    kpts = ks.mesh_grid(nk)[1]
    sizes = _sizes(ks, nk)
    qs = np.atleast_2d(np.asarray(q, dtype='f8'))
    w = None if omega is None else np.atleast_1d(np.asarray(omega, dtype='f8')).ravel()

    en, vec = ks._eigs(kpts, True)
    f = _occupations(en, e_fermi, temperature)
    steps, on_mesh = _mesh_steps(ks, qs, sizes)
    phases = _phases(ks, qs, positions)
    index = np.arange(len(kpts)).reshape(sizes)
    out = []
    for i, q_i in enumerate(qs):
        if on_mesh[i]:
            to = np.roll(index, tuple(-steps[i]), axis=tuple(range(ks.dim))).ravel()
            shifted = en[to], vec[to], f[to]
        else:
            en_q, vec_q = ks._eigs(kpts + q_i, True)
            shifted = en_q, vec_q, _occupations(en_q, e_fermi, temperature)
        out.append(_pair_sum((en, vec, f), shifted, phases[i], w, temperature, eta, orbitals, spins))
    return np.array(out)


def spin_susceptibility(
    ks: KSpace, q: ArrayLike, omega: ArrayLike | None = None, U: ArrayLike = 0., e_fermi: float = 0.,
    temperature: float = 0., eta: float = 0.01, nk: int | tuple[int, ...] = 100,
    positions: bool = True,
) -> NDArray[np.complex128]:
    r'''
    Get the coupled charge and spin response of a spinful model, with
    spin-orbit coupling, a Zeeman field or magnetic order. On every site
    :math:`a` it takes the four densities

    .. math::

        s^\mu_a = c^\dagger_a\sigma_\mu c_a, \qquad \mu = 0, x, y, z,

    and their Lindhard function :math:`\chi_0^{a\mu, b\nu}` (see
    :func:`lindhard`): the change of :math:`\langle s^\mu_a\rangle` per
    potential :math:`\delta V` in :math:`H + \delta V s^\nu_b`.
    A Hubbard interaction :math:`U n_\uparrow n_\downarrow` adds the field
    :math:`\frac U2\delta\langle s^0_a\rangle` to the charge and
    :math:`-\frac U2\delta\langle s^i_a\rangle` to the spin. The response is
    then :math:`\chi = (1 - \chi_0 V)^{-1}\chi_0` with
    :math:`V = \frac U2\mathrm{diag}(1, -1, -1, -1)`, the linear response of
    time-dependent mean field theory.

    The bands are those of the mean field: around a magnetic order, *ks* must
    contain its fields at that *U* (*meanfield.hartree_fock*). The spin waves
    are then the poles of the transverse part, with a gapless one at
    :math:`\mathbf{q} = 0` without spin-orbit coupling.

    Parameters
    ----------
    ks : **KSpace** instance
        With ``spin=True``, Hermitian.
    q : List of *dim* real numbers, or real ndarray, shape (nq, dim)
        Wave vector, or several, in Cartesian coordinates.
    omega : Real number or array, default None
        Frequencies. None: the static limit.
    e_fermi : Real number, default 0
        Fermi energy.
    temperature : Positive real number or zero, default 0
        In units of energy (:math:`k_B T`).
    eta : Positive real number, default 0.01
        Broadening, used only when *omega* is given.
    nk : Positive integer, or tuple of *dim* positive integers, default 100
        k-mesh.
    positions : Boolean, default True
        Include the orbital positions in the density operator. See
        :func:`lindhard`.
    U : Real number or array, shape (n_sites,), default 0
        Hubbard interaction (positive: repulsion).

    Returns
    -------
    chi : Complex ndarray
        Shape (nq,) (no axis for a single *q*), that of *omega*, and
        (4 n_sites, 4 n_sites): the index :math:`4a + \mu`. The transverse
        response :math:`\langle s^+; s^-\rangle`, with
        :math:`s^\pm = s^x \pm i s^y`, is
        ``chi[1, 1] + chi[2, 2] + 1j * (chi[2, 1] - chi[1, 2])``.
    '''
    _model(ks, positions, 'spin_susceptibility')
    error_handling.spinful(ks.spin)
    error_handling.k_points(q, 'q', ks.dim)
    if omega is not None:
        error_handling.frequencies(omega, 'omega')
    U = np.asarray(U)
    error_handling.site_interactions(U, ks.n_sites)
    error_handling.real_number(e_fermi, 'e_fermi')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_real(eta, 'eta')
    n = 4 * ks.n_sites
    chi0 = _response(ks, q, omega, e_fermi, temperature, eta, nk, positions, True, True)
    pot = np.kron(np.diag(np.broadcast_to(U, (ks.n_sites,))), np.diag([0.5, -0.5, -0.5, -0.5]))
    shape = (() if np.ndim(q) == 1 else (len(chi0),)) + np.shape(omega if omega is not None else 0.)
    return rpa(chi0.reshape(shape + (n, n)), pot)


def rpa(chi0: ArrayLike, interaction: ArrayLike) -> NDArray[np.complex128]:
    r'''
    Get the response of the interacting electrons in the random-phase
    approximation,
    :math:`\chi = (1 - \chi_0 V)^{-1}\chi_0`, as matrices in the orbitals.

    For a Hubbard interaction :math:`U n_\uparrow n_\downarrow` on every
    orbital and :math:`\chi_0` per spin, the electrons of one spin feel the
    density of the other: the spin susceptibility is ``rpa(chi0, -U)`` and
    the charge susceptibility ``rpa(chi0, U)``, both per spin. The former
    diverges at the *U* of :func:`stoner_interaction`; above it the
    paramagnet is unstable, and the RPA around it meaningless.

    Parameters
    ----------
    chi0 : Complex ndarray, shape (..., norb, norb)
        From :func:`lindhard` with ``orbitals=True``.
    interaction : Real number, or ndarray that broadcasts to the shape of *chi0*
        A number is the same interaction within every orbital.

    Returns
    -------
    chi : Complex ndarray, same shape as *chi0*
    '''
    error_handling.rpa_arrays(chi0, interaction)
    chi0 = np.asarray(chi0, dtype='c16')
    one = np.eye(chi0.shape[-1])
    pot = np.asarray(interaction)
    pot = pot * one if pot.ndim == 0 else pot
    return np.linalg.solve(one - chi0 @ pot, chi0)


def stoner_interaction(
    ks: KSpace, q: ArrayLike, e_fermi: float = 0., temperature: float = 0.,
    nk: int | tuple[int, ...] = 100,
) -> Any:
    r'''
    Get the Hubbard interaction :math:`U_c(\mathbf{q})` at which the
    paramagnet becomes unstable towards a spin density wave of wave vector
    :math:`\mathbf{q}` (Stoner criterion):
    :math:`U_c = 1/\lambda`, with :math:`\lambda` the largest eigenvalue of
    :math:`-\chi_0^{ab}(\mathbf{q}, 0)`. The order that appears first is at
    the *q* of the smallest :math:`U_c`.

    For a spinful model it is the *U* at which :func:`spin_susceptibility`
    diverges, with the spin and charge of all sites coupled. The bands are
    taken as given: with a Zeeman field or a magnetic order they already
    contain the mean field.

    Parameters
    ----------
    ks : **KSpace** instance
        Without spin, the electrons of one spin of the paramagnet; or a
        spinful model.
    q : List of *dim* real numbers, or real ndarray, shape (nq, dim)
        Wave vector, or several, in Cartesian coordinates.
    e_fermi : Real number, default 0
        Fermi energy.
    temperature : Positive real number or zero, default 0
        In units of energy (:math:`k_B T`).
    nk : Positive integer, or tuple of *dim* positive integers, default 100
        k-mesh. See :func:`lindhard`.

    Returns
    -------
    u_c : Positive real number, or real ndarray, shape (nq,)
        Infinite if nothing responds (an empty band).
    '''
    error_handling.kspace(ks, KSpace)
    if ks.spin:
        chi0 = spin_susceptibility(ks, q, None, 0., e_fermi, temperature, nk=nk)
        # -chi0 = L L^dagger: the eigenvalues of chi0 V / U are those of -L^dagger (V / U) L
        en, vec = np.linalg.eigh(-chi0)
        root = vec * np.sqrt(np.maximum(en, 0.))[..., None, :]
        sign = np.tile([-0.5, 0.5, 0.5, 0.5], ks.n_sites)
        largest = np.linalg.eigvalsh((root.conj() * sign[:, None]).swapaxes(-1, -2) @ root)[..., -1]
    else:
        chi0 = lindhard(ks, q, None, e_fermi, temperature, nk=nk, orbitals=True)
        largest = np.linalg.eigvalsh(-chi0)[..., -1]
    responds = largest > 1e-14
    return np.where(responds, 1. / np.where(responds, largest, 1.), np.inf)[()]


def _coulomb(
    q: NDArray[np.float64], charge2: float | Callable[[NDArray[np.float64]], ArrayLike], dim: int,
) -> NDArray[np.float64]:
    r'''
    Private function. The interaction at the moduli *q*: *charge2* itself if
    callable, else :math:`2\pi e^2/q` in 2D and :math:`4\pi e^2/q^2` in 3D.
    '''
    if callable(charge2):
        return np.broadcast_to(np.asarray(charge2(q), dtype='f8'), q.shape)
    return 2 * np.pi * charge2 / q if dim == 2 else 4 * np.pi * charge2 / q ** 2


def dielectric_function(
    ks: KSpace, q: ArrayLike, omega: ArrayLike | None = None,
    interaction: float | Callable[[NDArray[np.float64]], ArrayLike] = 1.,
    degeneracy: int = 2, e_fermi: float = 0., temperature: float = 0., eta: float = 0.01,
    nk: int | tuple[int, ...] = 100, positions: bool = True,
) -> Any:
    r'''
    Get the dielectric function in the random-phase approximation,

    .. math::

        \varepsilon(\mathbf{q}, \omega) = 1 - g\,V(q)\,
        \chi_0(\mathbf{q}, \omega)/\Omega,

    with :math:`\Omega` the length, area or volume of the unit cell and
    :math:`g` the spin degeneracy. The interaction is diagonal in
    :math:`\mathbf{q}`: local fields, the components at
    :math:`\mathbf{q}+\mathbf{G}`, are neglected, which holds for wavelengths
    much longer than the cell.

    Parameters
    ----------
    ks : **KSpace** instance
        1D to 3D, Hermitian.
    omega : Real number or array, default None
        Frequencies. None: the static limit.
    e_fermi : Real number, default 0
        Fermi energy.
    temperature : Positive real number or zero, default 0
        In units of energy (:math:`k_B T`).
    eta : Positive real number, default 0.01
        Broadening, used only when *omega* is given.
    nk : Positive integer, or tuple of *dim* positive integers, default 100
        k-mesh.
    positions : Boolean, default True
        Include the orbital positions in the density operator. See
        :func:`lindhard`.
    q : List of *dim* real numbers, or real ndarray, shape (nq, dim)
        Nonzero wave vector(s).
    interaction : Positive real number, or function, default 1
        The strength :math:`e^2/\kappa` of the Coulomb interaction (energy
        times length; :math:`e^2` = 14.40 eV Å in vacuum), with
        :math:`V = 2\pi e^2/\kappa q` for a 2D model and
        :math:`4\pi e^2/\kappa q^2` for a 3D one. Or a function
        :math:`V(|\mathbf{q}|)`, required in 1D, where the interaction
        depends on the thickness of the wire.
    degeneracy : Positive integer, default 2
        Copies of the model: 2 for a spinless model, 1 for one with spin.

    Returns
    -------
    epsilon : Number or ndarray
        Shape (nq,) (no axis for a single *q*), followed by that of *omega*.
    '''
    error_handling.kspace(ks, KSpace)
    error_handling.k_points(q, 'q', ks.dim)
    error_handling.screened_interaction(interaction, ks.dim)
    error_handling.positive_int(degeneracy, 'degeneracy')
    modulus = np.linalg.norm(np.asarray(q, dtype='f8'), axis=-1)
    error_handling.nonzero_wave_vectors(modulus)
    pot = _coulomb(np.atleast_1d(modulus), interaction, ks.dim).reshape(np.shape(modulus))
    chi0 = lindhard(ks, q, omega, e_fermi, temperature, eta, nk, positions)
    prim = np.array(ks.lat.prim_vec, dtype='f8')
    cell = np.sqrt(np.linalg.det(prim @ prim.T))
    pot = pot.reshape(pot.shape + (1,) * (np.ndim(chi0) - pot.ndim))
    return (1. - degeneracy * pot * chi0 / cell)[()]


def loss_function(epsilon: ArrayLike) -> Any:
    r'''
    Get the loss function :math:`-\mathrm{Im}\,1/\varepsilon`, which electron
    energy loss measures: peaked at the plasmons, and nonzero over the
    continuum of electron-hole pairs.

    Parameters
    ----------
    epsilon : Complex number or ndarray
        From :func:`dielectric_function`.

    Returns
    -------
    loss : Real number or ndarray, same shape
    '''
    return -(1. / np.asarray(epsilon)).imag[()]


def plasmon_energies(omega: ArrayLike, epsilon: ArrayLike) -> Any:
    r'''
    Get the plasmon energies, the zeros of
    :math:`\mathrm{Re}\,\varepsilon(\mathbf{q}, \omega)`: for each *q*, the
    highest frequency at which it goes from negative to positive, linearly
    interpolated. (The zeros where it goes from positive to negative lie
    inside the electron-hole continuum, and are damped.)

    Parameters
    ----------
    omega : Real ndarray, shape (nw,)
        Increasing frequencies.
    epsilon : Complex ndarray, shape (nw,) or (nq, nw)
        From :func:`dielectric_function`.

    Returns
    -------
    energies : Real number, or real ndarray, shape (nq,)
        NaN where there is no such zero in the range of *omega*.
    '''
    error_handling.plasmon_arrays(omega, epsilon)
    w = np.asarray(omega, dtype='f8')
    re = np.atleast_2d(np.asarray(epsilon)).real
    energies = np.full(len(re), np.nan)
    for i, row in enumerate(re):
        up = np.flatnonzero((row[:-1] < 0) & (row[1:] >= 0))
        if len(up):
            j = up[-1]
            energies[i] = w[j] - row[j] * (w[j + 1] - w[j]) / (row[j + 1] - row[j])
    return energies[0] if np.ndim(epsilon) == 1 else energies


def impurity_ldos(
    ks: KSpace, energies: ArrayLike, site: int = 0, strength: float = np.inf,
    eta: float = 0.05, nk: int | tuple[int, ...] = 100, surface: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    r'''
    Get the change of the local density of states around a point impurity, an
    onsite energy :math:`U` added to one site of one cell of the crystal.
    From the Green's function :math:`G_0` of the clean crystal and the
    T-matrix :math:`T = (U^{-1} - G_0(0)_{oo})^{-1}`,

    .. math::

        \delta\rho_a(\mathbf{R}) = -\frac{1}{\pi}\,\mathrm{Im}\left[
        G_0(\mathbf{R})_{ao}\,T\,G_0(-\mathbf{R})_{oa}\right],

    exact at any strength for the periodic system of *nk* cells with one
    impurity, broadened by *eta* (as *System.get_ldos*). For the oscillations
    not to feel the images of the impurity, the mean free path
    :math:`v/2\eta` must be shorter than the mesh.

    Parameters
    ----------
    ks : **KSpace** instance
        1D to 3D, Hermitian.
    energies : Real number or array
    site : Integer, default 0
        Site of the unit cell which carries the impurity (both spin
        components with ``spin=True``).
    strength : Nonzero real number, default infinity
        The onsite energy *U*; *np.inf* removes the site (a vacancy).
    eta : Positive real number, default 0.05
        Lorentzian broadening.
    nk : Positive integer, or tuple of *dim* positive integers, default 100
        Number of cells of the periodic system in each direction.
    surface : Tuple (direction, side) or None, default None
        If given, the crystal is semi-infinite and the impurity is in its
        outermost layer of cells: *direction* and *side* are those of
        *KSpace.surface_spectral_function*, and :math:`G_0` its surface
        Green's function. The map is that of the outermost layer, with a
        single cell along *direction* (whose *nk* is not used). This is what
        tunnelling microscopy sees of surface states.

    Returns
    -------
    delta : Real ndarray
        The shape of *energies*, followed by (n1, ..., norb): the orbital
        *a* of the cell :math:`\mathbf{R} = r_1\mathbf{a}_1 + \dots`, with the
        impurity in the cell 0. The cells are periodic: *np.fft.fftshift* over
        their axes puts it at the center.
    '''
    _model(ks, False, 'impurity_ldos')
    error_handling.frequencies(energies, 'energies')
    error_handling.site_index(site, len(ks.lat.unit_cell))
    error_handling.impurity_strength(strength)
    error_handling.positive_real(eta, 'eta')
    error_handling.nk(nk, ks.dim)
    sizes = _sizes(ks, nk)
    if surface is not None:
        error_handling.surface_impurity(surface, ks.dim)
        sizes = tuple(1 if d == surface[0] else n for d, n in enumerate(sizes))
    kpts = ks.mesh_grid(sizes)[1]
    axes = tuple(range(ks.dim))
    spin = 2 if ks.spin else 1
    orb = np.arange(spin * site, spin * (site + 1))

    levels = np.atleast_1d(np.asarray(energies, dtype='f8')).ravel()
    delta = np.empty((len(levels),) + sizes + (ks.norb,))
    if surface is None:
        en, vec = ks._eigs(kpts, True)
        bra = vec[:, orb].conj()
    else:
        # the columns and the rows of the impurity
        green = ks._surface_green(
            kpts, levels, surface[0], surface[1], eta, False, 10000, 'impurity_ldos',
            lambda g: np.stack([g[:, :, orb], g[:, orb].swapaxes(1, 2)], axis=1))
    for i, energy in enumerate(levels):
        if surface is None:
            prop = 1. / (energy + 1j * eta - en)
            out = np.einsum('kan,kn,kon->kao', vec, prop, bra)
            back = np.einsum('kon,kn,kan->koa', vec[:, orb], prop, vec.conj())
        else:
            out, back = green[:, i, 0], green[:, i, 1].swapaxes(1, 2)
        out = out.reshape(sizes + (ks.norb, spin))
        back = back.reshape(sizes + (spin, ks.norb))
        out = np.fft.ifftn(out, axes=axes)
        back = np.fft.fftn(back, axes=axes) / len(kpts)  # at -R
        local = out[(0,) * ks.dim][orb]
        t_mat = np.linalg.inv(np.eye(spin) / strength - local)
        delta[i] = -np.einsum('...ao,op,...pa->...a', out, t_mat, back).imag / np.pi
    return delta.reshape(np.shape(energies) + delta.shape[1:])


def quasiparticle_interference(
    ks: KSpace, delta: ArrayLike, q: ArrayLike | None = None, positions: bool = True,
) -> NDArray[np.complex128]:
    r'''
    Get the quasiparticle interference map, the Fourier transform of the
    change of the local density of states around an impurity,

    .. math::

        \delta\rho(\mathbf{q}) = \sum_{\mathbf{R}a}
        e^{-i\mathbf{q}\cdot(\mathbf{R}+\boldsymbol\tau_a)}\,\delta\rho_a(\mathbf{R}),

    large at the wave vectors that join points of the constant-energy
    contour. Scanning tunnelling microscopy measures its modulus.

    Parameters
    ----------
    ks : **KSpace** instance
    delta : Real ndarray, shape (..., n1, ..., norb)
        From :func:`impurity_ldos`.
    q : Real ndarray, shape (nq, dim), default None
        Cartesian wave vectors on the mesh of the (n1, ...) cells, in any
        Brillouin zone: the phases of the orbital positions differ between
        zones. None is the whole mesh of *KSpace.mesh_grid*.
    positions : Boolean, default True
        Include the orbital positions.

    Returns
    -------
    qpi : Complex ndarray
        Shape (..., nq), or (..., n1, ...) for *q* None.
    '''
    error_handling.kspace(ks, KSpace)
    error_handling.boolean(positions, 'positions')
    delta = np.asarray(delta)
    error_handling.ldos_map(delta, ks.dim, ks.norb)
    sizes = delta.shape[-ks.dim - 1:-1]
    lead = delta.shape[:-ks.dim - 1]
    if q is None:
        qs = ks.mesh_grid(tuple(int(n) for n in sizes))[1]
    else:
        error_handling.k_points(q, 'q', ks.dim)
        qs = np.atleast_2d(np.asarray(q, dtype='f8'))
    steps, on_mesh = _mesh_steps(ks, qs, sizes)
    error_handling.on_mesh(bool(np.all(on_mesh)))
    ft = np.fft.fftn(delta, axes=tuple(range(-ks.dim - 1, -1)))
    at = tuple(steps[:, d] % sizes[d] for d in range(ks.dim))
    qpi = np.sum(ft[(...,) + at + (slice(None),)] * _phases(ks, qs, positions), axis=-1)
    return qpi.reshape(lead + sizes) if q is None else qpi
