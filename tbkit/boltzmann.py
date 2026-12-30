r"""
Semiclassical (Boltzmann) transport of 2D and 3D Bloch models
(:class:`~tbkit.kspace.KSpace`), at a relaxation time :math:`\tau` that is
constant, a function of the state, or that of point impurities.

* :func:`transport_distribution` -- the transport distribution
  :math:`\Sigma_{ab}(E)`, the sum of :math:`v_av_b` over the surface of
  constant energy.
* :func:`thermoelectric` -- the conductivity, the thermopower and the
  electronic thermal conductivity, from the moments of :math:`\Sigma_{ab}(E)`.
* :func:`hall_coefficient` -- the Hall coefficient in a weak magnetic field.
* :func:`magnetoconductivity` -- the conductivity at any magnetic field, from
  the orbits on the Fermi surface (Chambers 1952).
* :func:`edelstein_susceptibility` -- the spin density that a current
  creates in a spin-orbit coupled metal (Edelstein 1990).
* :func:`impurity_scattering` -- the relaxation time (and the vertex
  corrections) of dilute point impurities, within and between the bands.

The integrals over a surface of constant energy use the linear tetrahedron
method of *dos.tetrahedron_dos* (triangles in 2D): a sharp Fermi surface
needs no broadening.

The argument *tau* of these functions is a positive number, or a function
``tau(kpts, energies, velocities)`` of the states: arrays of shapes (nk, dim),
(nk, n_bands) and (nk, n_bands, dim), in Cartesian coordinates. It returns
the relaxation times, shape (nk, n_bands), or the vector mean free paths
:math:`\boldsymbol{\Lambda}_n(\mathbf{k})`, shape (nk, n_bands, dim), which
replace :math:`\tau\mathbf{v}` when scattering does not randomize the
velocity.

Every function works in units :math:`\hbar = e = k_B = 1`, energies in the
units of the hoppings, :math:`\tau` in :math:`\hbar` over that unit, lengths
in those of *prim_vec*, and counts each orbital once: a spinless model gives
the response *per spin*. Conductivities are in units of :math:`e^2/h`
(divided by the unit of length in 3D), and magnetic fields in flux quanta
:math:`h/e` per unit area, as in *System.set_magnetic_field*. The carriers are
electrons, of charge :math:`-e`. The tensors are given along the axes of
*KSpace.k_basis* (:math:`x, y, z` for the usual lattices).

Only the band velocities enter: neither the anomalous velocity of the Berry
curvature (see *KSpace.hall_conductivity*) nor the interband transitions
(see *optics.optical_conductivity*).

Examples
--------
Example usage::

    from tbkit import boltzmann
    sigma, seebeck, kappa = boltzmann.thermoelectric(ks, mu=-1., temperature=0.02)
    r_h = boltzmann.hall_coefficient(ks, mu=-1.)
"""
from __future__ import annotations

from typing import Callable, Iterator, Union

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray

import tbkit.dos as dos
import tbkit.error_handling as error_handling
from tbkit.kspace import PAULI, KSpace
from tbkit.transport import _fermi_window


PI = np.pi
# a relaxation time: a number, or a function of (kpts, energies, velocities)
Tau = Union[float, Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]]
# reach of an orbit in units of the relaxation time: exp(-REACH) is dropped
_REACH = 14.
# k-points of one task of the threads
_CHUNK = 4096
# mesh cells, and orbits, of one task
_CELLS = 8192
_ORBITS = 4096
# Gauss-Legendre nodes and weights on (0, 1)
_NODES, _WEIGHTS = (np.polynomial.legendre.leggauss(10) + np.array([[1.], [0.]])) / 2


def _check(ks: KSpace, nk: int | tuple[int, ...]) -> tuple[int, ...]:
    '''
    Private function. Validate the model (static, Hermitian, 2D or 3D) and
    return the numbers of k-points along the reciprocal vectors.
    '''
    error_handling.kspace(ks, KSpace)
    ks._check_static()
    error_handling.dim_min(ks.dim, 2)
    error_handling.hermitian_model(ks.is_hermitian())
    error_handling.nk(nk, ks.dim)
    return (nk,) * ks.dim if isinstance(nk, int) else nk


def _bands(
    ks: KSpace, kpts: NDArray[np.float64], ops: NDArray[np.complex128] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    '''
    Private function. Energies (nk, n), band velocities (nk, n, dim) and
    expectation values of the matrices *ops* (nk, n, n_ops) at *kpts*.
    '''
    directions = list(ks.k_basis.T)

    def job(kc):
        ham, dham = ks._bloch_derivatives(kc, directions, False)
        if ks.norb == 1 and ops is None:
            return ham[:, 0].real, dham[:, :, 0, 0].real.T[:, None], np.empty((len(kc), 1, 0))
        en, vec = np.linalg.eigh(ham)
        mats = dham if ops is None else np.concatenate(
            [dham, np.broadcast_to(ops[:, None], (len(ops),) + ham.shape)])
        diag = np.einsum('kin,akij,kjn->kna', vec.conj(), mats, vec, optimize=True).real
        return en, diag[..., :ks.dim], diag[..., ks.dim:]
    en, vel, expect = zip(*ks._chunks(job, kpts, _CHUNK))
    return np.concatenate(en), np.concatenate(vel), np.concatenate(expect)


def _free_path(
    tau: Tau, kpts: NDArray[np.float64], en: NDArray[np.float64], vel: NDArray[np.float64], vector: bool = True,
) -> NDArray[np.float64]:
    '''
    Private function. The mean free paths (nk, n, dim) of the states at *kpts*
    of energies *en* and velocities *vel*: *tau* times the velocities, or the
    vectors that the function *tau* returns.
    '''
    if not callable(tau):
        return tau * vel
    values = np.asarray(tau(kpts, en, vel))
    error_handling.relaxation_values(values, vel.shape, vector)
    return values if values.ndim == 3 else values[..., None] * vel


class _Slab:
    '''
    Private class. The simplices (*dos._mesh_simplices*) of the mesh cells
    *start* to *stop* along the first axis that one band crosses at an
    energy of *levels* (increasing). *vertices*, shape (dim+1, n): their
    mesh points (flat index), by increasing energy *energies*; *path*, the
    same points in the order of the simplex; *cell* and *simplex*: where
    they are.
    '''

    def __init__(self, band: NDArray[np.float64], start: int, stop: int, levels: NDArray[np.float64]) -> None:
        dim = band.ndim
        # the 2**dim corners of every cell; bit a of the corner is its offset along axis a
        axes = [np.arange(start, stop)] + [np.arange(n) for n in band.shape[1:]]
        sides = [[(ax + o) % n for o in (0, 1)] for ax, n in zip(axes, band.shape)]
        flat = band.ravel()

        def corner(code: int) -> NDArray[np.int64]:
            index = sides[0][code & 1]
            for a in range(1, dim):
                index = index[..., None] * band.shape[a] + sides[a][code >> a & 1]
            return index.ravel()
        index = np.array([corner(code) for code in range(2 ** dim)])
        values = flat[index]
        self.cell = np.flatnonzero((values.min(axis=0) <= levels[-1]) & (values.max(axis=0) > levels[0]))
        codes = dos._mesh_simplices(dim) @ (1 << np.arange(dim))
        path = index[:, self.cell][codes].transpose(1, 0, 2).reshape(dim + 1, -1)
        energies = flat[path]
        self.simplex = np.repeat(np.arange(len(codes)), len(self.cell))
        self.cell = np.tile(self.cell, len(codes)) + start * (flat.size // band.shape[0])
        # a simplex that is flat to rounding (at a van Hove point of the mesh)
        # has no surface: its velocity is zero
        low, high = energies.min(axis=0), energies.max(axis=0)
        cross = np.flatnonzero((low <= levels[-1]) & (high > levels[0])
                               & (high - low > 1e-10 * np.abs(flat).max()))
        self.path, self.cell, self.simplex = path[:, cross], self.cell[cross], self.simplex[cross]
        self.order = np.argsort(energies[:, cross], axis=0, kind='stable')
        self.vertices = np.take_along_axis(self.path, self.order, 0)
        self.energies = flat[self.vertices]
        self.levels, self.size = levels, flat.size

    def pieces(self) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]]:
        r'''
        Private method. The segments (triangles) in which the simplices cut
        the surfaces of constant energy, in groups: the index of the simplex
        and of the level, the weight (they add up to the average over the
        Brillouin zone of :math:`\delta(E - E_n)`), and the barycentric
        coordinates (dim+1, n) of the centroid, in the order of *vertices*.
        '''
        en, dim = self.energies, len(self.energies) - 1
        # the levels with en[m] <= level < en[m + 1]
        bounds = np.searchsorted(self.levels, en)
        for below in range(dim):
            counts = bounds[below + 1] - bounds[below]
            simplex = np.repeat(np.arange(len(counts)), counts)
            if not len(simplex):
                continue
            first = np.cumsum(counts) - counts
            level = np.arange(len(simplex)) + np.repeat(bounds[below] - first, counts)
            e, v = self.levels[level], en[:, simplex]
            if below in (0, dim - 1):
                # one vertex on its side of the surface
                apex = 0 if below == 0 else dim
                others = [m for m in range(dim + 1) if m != apex]
                rise = np.abs(e - v[apex])
                inverse = 1 / np.abs(v[others] - v[apex])
                weight = rise ** (dim - 1) * np.prod(inverse, axis=0) / (dim - 1)
                bary = np.empty_like(v)
                bary[others] = rise * inverse / dim
                bary[apex] = 1 - bary[others].sum(axis=0)
                yield simplex, level, weight / self.size, bary
                continue
            # two vertices on each side of a tetrahedron: the quadrilateral
            # with corners on the edges 02, 03, 13, 12 is cut along 02-13
            x02, x03, x13, x12 = ((e - v[a]) / (v[b] - v[a]) for a, b in ((0, 2), (0, 3), (1, 3), (1, 2)))
            zero = np.zeros_like(e)
            w = (1 - x13) / (v[2] - v[0]) / 2
            bary = np.array([2 - x02 - x03, 1 - x13, x02, x03 + x13]) / 3
            yield simplex, level, w * x03 / self.size, bary
            bary = np.array([1 - x02, 2 - x13 - x12, x02 + x12, zero + x13]) / 3
            yield simplex, level, x13 * (1 - x12) / (v[2] - v[0]) / 2 / self.size, bary


def _slabs(
    ks: KSpace, energies: NDArray[np.float64], levels: NDArray[np.float64],
    func: Callable[[int, _Slab], NDArray[np.float64]],
) -> NDArray[np.float64]:
    '''
    Private function. Sum of *func* over the *_Slab* s of every band (first
    argument) of *energies* (mesh, n) that crosses one of the *levels*, on the
    threads of *ks*.
    '''
    n1, count = energies.shape[0], energies[..., 0].size
    crossing = [n for n in range(energies.shape[-1])
                if energies[..., n].min() <= levels[-1] and energies[..., n].max() > levels[0]]

    def job(rows):
        return [func(n, _Slab(energies[..., n], rows[0], rows[-1] + 1, levels)) for n in crossing]
    # slabs that stay in the cache
    rows = -(-_CELLS * n1 // count)
    return np.asarray(sum(part for parts in ks._chunks(job, np.arange(n1), rows) for part in parts))


def _mesh_average(
    ks: KSpace, energies: NDArray[np.float64], values: NDArray[np.float64], levels: NDArray[np.float64],
) -> NDArray[np.float64]:
    r'''
    Private function. Averages over the Brillouin zone of
    :math:`\sum_n g_n\delta(E - E_n)` at the energies *levels*, *values*
    :math:`g_n` of shape (mesh, n, n_values), linear in each simplex: shape
    (len(levels), n_values).
    '''
    order = np.argsort(levels)
    values = values.reshape(energies[..., 0].size, energies.shape[-1], -1)

    def func(n, slab):
        total = np.zeros((len(levels), values.shape[-1]))
        for simplex, level, weight, bary in slab.pieces():
            part = _combine(slab.vertices[:, simplex], weight * bary, values[:, n])
            total += sp.csc_matrix((np.ones(len(level)), level, np.arange(len(level) + 1)),
                                   shape=(len(levels), len(level))) @ part
        return total
    out = np.zeros((len(levels), values.shape[-1]))
    out[order] = _slabs(ks, energies, np.asarray(levels)[order], func)
    return out


def _combine(
    points: NDArray[np.int64], weights: NDArray[np.float64], values: NDArray[np.float64],
) -> NDArray[np.float64]:
    '''
    Private function. The sums over m of *weights* [m, p] times *values*
    [*points* [m, p]], shape (n, n_values), by a sparse product.
    '''
    m, n = points.shape
    return sp.csr_matrix((weights.T.ravel(), points.T.ravel(), np.arange(0, m * n + 1, m)),
                         shape=(n, len(values))) @ values


def _cell(ks: KSpace) -> float:
    '''
    Private function. Area or volume of the unit cell.
    '''
    return (2 * PI) ** ks.dim / abs(float(np.linalg.det(ks.rec_vec_k)))


def _thermal_levels(
    mu: float, temperature: float, n_points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. Energies and weights of
    :math:`\int dE(-\partial f/\partial E)F(E)`: *mu* alone at zero temperature.
    '''
    if temperature == 0:
        return np.array([float(mu)]), np.ones(1)
    return _fermi_window(mu, temperature, n_points)


def transport_distribution(
    ks: KSpace, energies: float | ArrayLike, nk: int | tuple[int, ...] = 60, tau: Tau = 1.,
) -> NDArray[np.float64]:
    r'''
    Get the transport distribution (Mahan and Sofo, Proc. Natl. Acad. Sci.
    USA 93, 7436 (1996)) of a 2D or 3D model,

    .. math::

        \Sigma_{ab}(E) = 2\pi\sum_n\int\frac{d^dk}{(2\pi)^d}\,
        \tau_n v^a_n v^b_n\,\delta(E - E_n(\mathbf{k}))\, ,\qquad
        \mathbf{v}_n = \nabla_{\mathbf{k}}E_n\, ,

    by the linear tetrahedron method.
    :math:`\Sigma_{ab}(E_F)` is the zero-temperature conductivity in
    units of :math:`e^2/h`: :math:`2\pi n\tau/m^*` at the bottom of a band.

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    energies : Real number or array of real numbers
    nk : Positive integer, or tuple, default 60
        k-mesh. The error decreases as :math:`1/n_k^2`.
    tau : Positive real or function, default 1
        Relaxation time (see the module).

    Returns
    -------
    sigma : Real ndarray, shape of *energies* + (dim, dim)
    '''
    shape = _check(ks, nk)
    error_handling.frequencies(energies, 'energies')
    error_handling.relaxation_time(tau)
    kpts = ks.mesh_grid(shape)[1]
    en, vel, _ = _bands(ks, kpts)
    path = _free_path(tau, kpts, en, vel)
    en = en.reshape(shape + (-1,))
    # the tensor is symmetric (Onsager)
    row, col = np.triu_indices(ks.dim)
    e_arr = np.asarray(energies, dtype='f8')
    out = np.empty((e_arr.size, ks.dim, ks.dim))
    if e_arr.size:
        upper = _mesh_average(ks, en, (vel[..., row] * path[..., col] + vel[..., col] * path[..., row]) / 2,
                              e_arr.ravel())
        out[:, row, col] = out[:, col, row] = upper
    return 2 * PI / _cell(ks) * out.reshape(e_arr.shape + (ks.dim, ks.dim))


def thermoelectric(
    ks: KSpace, mu: float, temperature: float, tau: Tau = 1.,
    nk: int | tuple[int, ...] = 60, n_points: int = 101,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the conductivity, the thermopower and the electronic thermal
    conductivity of a 2D or 3D model, from
    the moments of the transport distribution (*transport_distribution*)
    :math:`L_n = \int dE\,(E-\mu)^n\,\Sigma(E)\,(-\partial f/\partial E)`:

    .. math::

        \sigma = L_0\, ,\qquad S = -\frac{1}{T}L_0^{-1}L_1\, ,\qquad
        \kappa = \frac{1}{T}\left(L_2 - L_1L_0^{-1}L_1\right)\, ,

    the same combinations as *Transport.thermoelectric* for a phase-coherent
    device. At low temperature they obey the Mott formula
    :math:`S = -\frac{\pi^2}{3}T\,\sigma^{-1}\frac{d\sigma}{dE}` and the
    Wiedemann-Franz law :math:`\kappa = \frac{\pi^2}{3}T\sigma`. :math:`S`
    does not depend on a constant *tau*.

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    mu : Real number
        Chemical potential.
    temperature : Positive real (:math:`k_B = 1`)
    tau : Positive real or function, default 1
        Relaxation time (see the module).
    nk : Positive integer, or tuple, default 60
        k-mesh.
    n_points : Positive integer, default 101
        Energies of the thermal average (see *Transport.conductance*).

    Returns
    -------
    sigma : Real ndarray, shape (dim, dim)
        In units of :math:`e^2/h`.
    seebeck : Real ndarray, shape (dim, dim)
        In units of :math:`k_B/e`, negative for electrons.
    kappa : Real ndarray, shape (dim, dim)
        In units of :math:`k_B/h` times the energy unit.
    '''
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real(temperature, 'temperature')
    error_handling.relaxation_time(tau)
    error_handling.positive_int(n_points, 'n_points')
    energies, weights = _fermi_window(mu, temperature, n_points)
    sigma_e = transport_distribution(ks, energies, nk, tau)
    l0, l1, l2 = (np.tensordot(weights * (energies - mu) ** n, sigma_e, 1) for n in range(3))
    error_handling.conducting(l0)
    ratio = np.linalg.solve(l0, l1)
    return l0, -ratio / temperature, (l2 - l1 @ ratio) / temperature


def _direction(ks: KSpace, field: ArrayLike) -> NDArray[np.float64]:
    '''
    Private function. Unit vector of the magnetic field, on 3 components.
    '''
    vec = np.asarray(field)
    error_handling.field_direction(vec)
    return np.array([0., 0., 1.]) if ks.dim == 2 else vec / np.linalg.norm(vec)


def _lorentz(unit: NDArray[np.float64], dim: int) -> NDArray[np.float64]:
    r'''
    Private function. The matrix L of :math:`\mathbf{v}\times\hat{\mathbf{B}}` =
    v @ L, the direction in which the momentum of an electron moves
    *backwards* in time.
    '''
    return np.cross(np.eye(3), unit)[:dim, :dim]


def hall_coefficient(
    ks: KSpace, mu: float, temperature: float = 0., nk: int | tuple[int, ...] = 60,
    field: ArrayLike = (0, 0, 1), n_points: int = 101, tau: Tau = 1.,
) -> float:
    r'''
    Get the Hall coefficient :math:`R_H` of a 2D or 3D model in a weak
    magnetic field, the transverse field :math:`\mathbf{E} =
    R_H\,\mathbf{B}\times\mathbf{j}`. The
    first order of the Boltzmann equation in :math:`B` is

    .. math::

        \sigma^{(1)}_{ab} = \sum_n\int\frac{d^dk}{(2\pi)^d}\,
        \tau v^a\,(\mathbf{v}\times\mathbf{B})\cdot\nabla_{\mathbf{k}}(\tau v^b)\;
        \delta(E_F - E_n)\, ,

    and :math:`\rho^{(1)} = -\rho\,\sigma^{(1)}\rho`. In 2D
    :math:`\sigma^{(1)}_{xy}` is the area swept by :math:`\mathbf{v}\tau`
    around the Fermi line (Ong, Phys. Rev. B 43, 193 (1991)), and the
    integral over the triangles of the mesh is exactly the area of a
    polygon. For electrons at the bottom of a band :math:`R_H = -1/ne`, for
    holes at its top :math:`+1/n_he`. A constant :math:`\tau` cancels.

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    mu : Real number
        Chemical potential.
    temperature : Positive real or zero, default 0 (:math:`k_B = 1`)
    nk : Positive integer, or tuple, default 60
        k-mesh.
    field : Three real numbers, default (0, 0, 1)
        Direction of the magnetic field, in 3D (in 2D it is normal to the plane).
    n_points : Positive integer, default 101
        Energies of the thermal average.
    tau : Positive real or function, default 1
        Relaxation time, not a vector mean free path (see the module).

    Returns
    -------
    r_h : Real number
        In units of the area (or volume) unit over :math:`e`.
    '''
    shape = _check(ks, nk)
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_int(n_points, 'n_points')
    error_handling.relaxation_time(tau)
    unit = _direction(ks, field)
    dim = ks.dim
    kpts = ks.mesh_grid(shape)[1]
    en, vel, _ = _bands(ks, kpts)
    path = _free_path(tau, kpts, en, vel, False)
    en = en.reshape(shape + (-1,))
    to_cart = np.linalg.inv(ks.rec_vec_k) * np.array(shape)  # d/dk_c in units of the mesh cells

    levels, thermal = _thermal_levels(mu, temperature, n_points)
    axes = np.argmax(np.diff(dos._mesh_simplices(dim), axis=1), axis=-1)  # the axis of each step of a simplex
    lorentz = _lorentz(unit, dim) @ to_cart  # v @ lorentz = (v x B).d/dk, along the mesh axes

    def func(n, slab):
        total = np.zeros((2, dim, dim))
        band, free = vel[:, n], path[:, n]
        for simplex, level, weight, bary in slab.pieces():
            v = _combine(slab.vertices[:, simplex], bary, band)
            tau_v = v if free is band else _combine(slab.vertices[:, simplex], bary, free)
            # (v x B).grad(tau v): the difference of tau v along each step of the
            # simplex, times the component along its axis
            along = np.take_along_axis((v @ lorentz).T, axes[slab.simplex[simplex]].T, 0)
            dv = _combine(slab.path[:, simplex], -np.diff(along, axis=0, prepend=0., append=0.), free)
            v_w = (tau_v * (weight * thermal[level])[:, None]).T
            total += v_w @ v, v_w @ dv
        return total
    sigma, first = _slabs(ks, en, levels, func) * np.ones((2, 1, 1)) / _cell(ks)
    error_handling.conducting(sigma)
    rho = np.linalg.inv(sigma)
    rho_1 = np.zeros((3, 3))
    rho_1[:dim, :dim] = -rho @ first @ rho
    # E = R B x j: rho_1[a, b] = -R eps_abc B_c
    axial = np.array([rho_1[1, 2] - rho_1[2, 1], rho_1[2, 0] - rho_1[0, 2], rho_1[0, 1] - rho_1[1, 0]])
    return float(-axial @ unit / 2)


def _exp_moments(x: NDArray[np.float64]) -> NDArray[np.float64]:
    r'''
    Private function. :math:`\int_0^1 x\,e^{-xu}u^q\,du` for q = 0 to 3: shape
    of *x* + (4,). By recurrence, or by quadrature where it loses digits.
    '''
    small = x[..., None] * (np.exp(-np.minimum(x, 1.)[..., None] * _NODES) * _WEIGHTS
                            @ _NODES[:, None] ** np.arange(4))
    y = np.maximum(x, 1.)
    large = [-np.expm1(-y)]
    for q in range(1, 4):
        large.append(q / y * large[-1] - np.exp(-y))
    return np.where(x[..., None] < 1, small, np.stack(large, axis=-1))


def _past_velocity(
    ks: KSpace, tau: Tau, kpts: NDArray[np.float64], band: NDArray[np.int64], v0: NDArray[np.float64],
    unit: NDArray[np.float64], reach: NDArray[np.float64], largest: float,
) -> NDArray[np.float64]:
    r'''
    Private function. The mean free paths :math:`\mathbf{v}` (*tau* times the
    velocities: with them as the speed of the orbit, the electron survives
    as at a constant relaxation time) averaged over the past,
    :math:`\int_0^\infty\frac{ds}{r}e^{-s/r}\mathbf{v}(s)` for every *r* of
    *reach*, along the orbits :math:`d\mathbf{k}/ds = \mathbf{v}\times` *unit*
    from *kpts* (mean free paths *v0*): shape (n_reach, nk, dim). *largest*: largest
    step of s. An orbit of period S ends when it closes, up to a reciprocal
    vector: the integral up to S is divided by :math:`1 - e^{-S/r}`.
    '''
    n_steps = max(3, int(np.ceil(_REACH * reach.max() / largest)))
    h = _REACH * reach.max() / n_steps
    x = h / reach
    # the velocity is a cubic of the position u in a step, through the nodes
    # first..first+3 around it: its integral with the exponential
    moments = _exp_moments(x)
    cubic = {first: np.linalg.inv(np.vander(np.arange(first, first + 4.), increasing=True))
             for first in (0, -1, -2)}
    shortest = np.linalg.norm(ks.rec_vec_k, axis=-1).min()
    to_cell, lorentz = np.linalg.inv(ks.rec_vec_k), _lorentz(unit, ks.dim)
    average = np.zeros((len(reach),) + kpts.shape)
    # orbits that do not move keep their velocity
    still = np.linalg.norm(v0 @ lorentz, axis=-1) < 1e-10 * np.linalg.norm(v0, axis=-1).max()
    average[:, still] = v0[still]
    rows = np.flatnonzero(~still)
    k, bands, v = kpts[rows], band[rows], v0[rows]
    start, rate = k, v @ lorentz
    tangent = rate / np.linalg.norm(rate, axis=-1, keepdims=True)
    along = np.zeros(len(rows))
    nodes = [v]

    def velocity(q):
        en, vel, _ = _bands(ks, q)
        return _free_path(tau, q, en, vel, False)[np.arange(len(q)), bands]

    def add(where, j, first):
        # the step j of the orbits, from the last four nodes
        part = (moments @ cubic[first]) @ np.reshape(nodes, (4, -1))
        average[:, where] += np.exp(-j * x)[:, None, None] * part.reshape((len(reach),) + v.shape)
    for j in range(n_steps):
        k2 = velocity(k + h / 2 * rate) @ lorentz
        k3 = velocity(k + h / 2 * k2) @ lorentz
        k4 = velocity(k + h * k3) @ lorentz
        k = k + h / 6 * (rate + 2 * k2 + 2 * k3 + k4)
        v = velocity(k)
        before, rate = rate, v @ lorentz
        nodes = nodes[-3:] + [v]
        if j == 2:
            add(rows, 0, 0)
        if j >= 2:
            add(rows, j - 1, -1)
        # displacement from the start, up to a reciprocal vector
        turns = (k - start) @ to_cell
        apart = (turns - np.round(turns)) @ ks.rec_vec_k
        last, along = along, np.einsum('ka,ka->k', apart, tangent)
        if j < 3:
            continue
        back = np.flatnonzero((last < 0) & (along >= 0) & (along - last < 2 * h * np.linalg.norm(before, axis=-1)))
        if not len(back):
            continue
        # where in the step: the root of the cubic with these ends and slopes
        d0, d1 = h * before[back], h * rate[back]
        end = apart[back]
        begin = end - h / 6 * (before + 2 * k2 + 2 * k3 + k4)[back]
        u = -last[back] / (along - last)[back]
        for _ in range(4):
            c2, c3 = 3 * (end - begin) - 2 * d0 - d1, 2 * (begin - end) + d0 + d1
            w = u[:, None]
            place = begin + w * (d0 + w * (c2 + w * c3))
            slope = d0 + w * (2 * c2 + 3 * w * c3)
            u = u - np.einsum('ka,ka->k', place, tangent[back]) / np.einsum('ka,ka->k', slope, tangent[back])
        closed = np.linalg.norm(place, axis=-1) < 1e-3 * shortest
        back, u = back[closed], u[closed]
        partial = _exp_moments(np.outer(x, u)) * u[:, None] ** np.arange(4) @ cubic[-2]
        ends = average[:, rows[back]] + np.exp(-j * x)[:, None, None] * np.einsum(
            'rkm,mka->rka', partial, np.array([node[back] for node in nodes]))
        average[:, rows[back]] = ends / -np.expm1(-np.outer(x, j + u))[..., None]
        keep = np.ones(len(rows), bool)
        keep[back] = False
        rows, bands, along = rows[keep], bands[keep], along[keep]
        k, start, tangent, rate, v = (q[keep] for q in (k, start, tangent, rate, v))
        nodes = [node[keep] for node in nodes]
        if not len(rows):
            return average
    add(rows, n_steps - 1, -2)
    return average


def magnetoconductivity(
    ks: KSpace, mu: float, b: float | ArrayLike, tau: Tau = 1.,
    nk: int | tuple[int, ...] = 40, field: ArrayLike = (0, 0, 1), step: float = 0.04,
) -> NDArray[np.float64]:
    r'''
    Get the conductivity tensor of a 2D or 3D model in a magnetic field of
    any strength, at zero temperature, by
    the solution of Chambers (Proc. Phys. Soc. A 65, 458 (1952)) of the
    Boltzmann equation

    .. math::

        \sigma_{ab} = \frac{e^2}{(2\pi)^d}\sum_n\int d^dk\;
        \delta(E_F-E_n)\,v^a(\mathbf{k})\,\Lambda^b(\mathbf{k})\, ,\qquad
        \boldsymbol{\Lambda}(\mathbf{k}) = \int_{-\infty}^0dt\,
        \mathbf{v}(\mathbf{k}(t))\,
        \exp\left(-\int_t^0\frac{dt'}{\tau(\mathbf{k}(t'))}\right)\, ,

    the path since the last collision of the electron, which moves on the
    Fermi surface along :math:`\hbar\dot{\mathbf{k}} =
    -e\,\mathbf{v}\times\mathbf{B}`. The resistivity is the inverse of the
    tensor: its magnetoresistance vanishes for a single isotropic band,
    grows as :math:`B^2` without saturation in a compensated metal, and
    depends on the direction of the field when it opens the orbits. The
    orbits are followed with the exact band velocities (fourth-order
    Runge-Kutta), once for all the strengths of the field, and only until
    they close, up to a reciprocal vector: the rest of the time integral is
    then a geometric series. Landau
    quantization and magnetic breakdown are left out (see
    *kspace.magnetic_supercell*).

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    mu : Real number
        Fermi energy.
    b : Real number or array of real numbers
        Magnetic field, in flux quanta :math:`h/e` per unit area.
    tau : Positive real or function, default 1
        Relaxation time, not a vector mean free path (see the module). The
        product :math:`b\tau` sets the regime.
    nk : Positive integer, or tuple, default 40
        k-mesh of the starting points, those of the triangles or tetrahedra
        that the Fermi surface crosses.
    field : Three real numbers, default (0, 0, 1)
        Direction of the magnetic field, in 3D (in 2D it is normal to the plane).
    step : Positive real, default 0.04
        Largest step of the orbits, as a fraction of the shortest
        reciprocal vector. Reduce it when *tau* varies fast along the orbit.

    Returns
    -------
    sigma : Real ndarray, shape of *b* + (dim, dim)
        In units of :math:`e^2/h`.
    '''
    shape = _check(ks, nk)
    error_handling.real_number(mu, 'mu')
    error_handling.frequencies(b, 'b')
    error_handling.relaxation_time(tau)
    error_handling.positive_real(step, 'step')
    unit = _direction(ks, field)
    mesh = ks.mesh_grid(shape)[1]
    en, vel, _ = _bands(ks, mesh)
    speed = np.linalg.norm(_free_path(tau, mesh, en, vel, False), axis=-1).max()
    en = en.reshape(shape + (-1,))
    corners = dos._mesh_simplices(ks.dim)
    starts, bands, weights = [], [], []
    for n in range(ks.norb):
        slab = _Slab(en[..., n], 0, shape[0], np.array([float(mu)]))
        for simplex, _, weight, bary in slab.pieces():
            offsets = corners[slab.simplex[simplex], slab.order[:, simplex]]
            lowest = np.stack(np.unravel_index(slab.cell[simplex], shape), axis=-1)
            starts.append((lowest + np.einsum('mp,mpa->pa', bary, offsets)) / shape @ ks.rec_vec_k)
            bands.append(np.full(len(simplex), n))
            weights.append(weight)
    b_arr = np.asarray(b, dtype='f8')
    # path length s = 2 pi b t / tau: one orbit gives every strength of one sign
    lam = 2 * PI * b_arr.ravel()
    sigma = np.zeros((lam.size, ks.dim, ks.dim))
    if starts:
        kpts, band, weight = np.concatenate(starts), np.concatenate(bands), np.concatenate(weights)
        largest = step * np.linalg.norm(ks.rec_vec_k, axis=-1).min() / speed

        def job(rows):
            e_all, v_all, _ = _bands(ks, kpts[rows])
            states = np.arange(len(rows)), band[rows]
            v0, path = v_all[states], _free_path(tau, kpts[rows], e_all, v_all, False)[states]
            average = np.repeat(path[None], lam.size, axis=0)
            for sign in (-1., 1.):
                sel = np.flatnonzero(lam * sign > 0)
                if len(sel):
                    average[sel] = _past_velocity(
                        ks, tau, kpts[rows], band[rows], path, sign * unit, np.abs(lam[sel]), largest)
            return np.einsum('ka,bkc->bac', weight[rows, None] * v0, average, optimize=True)
        sigma = np.sum(ks._chunks(job, np.arange(len(kpts)), _ORBITS), axis=0)
    return 2 * PI / _cell(ks) * sigma.reshape(b_arr.shape + (ks.dim, ks.dim))


def edelstein_susceptibility(
    ks: KSpace, mu: float, temperature: float = 0., tau: Tau = 1.,
    nk: int | tuple[int, ...] = 60, operators: ArrayLike | None = None, n_points: int = 101,
) -> NDArray[np.float64]:
    r'''
    Get the spin density created by an electric field in a metal without
    inversion symmetry (Edelstein, Solid State Commun. 73, 233 (1990)),
    :math:`\langle s_a\rangle = \chi_{ab}E_b`: the field shifts the Fermi
    surface, and when the spin is locked to the momentum the shifted
    surface has a net spin,

    .. math::

        \chi_{ab} = -e\sum_n\int\frac{d^dk}{(2\pi)^d}\,\tau_n\,
        \langle n|s_a|n\rangle\,v^b_n\,
        \left(-\frac{\partial f}{\partial E}\right)_{E_n}\, ,\qquad
        s_a = \sigma_a/2\, .

    For a Rashba electron gas :math:`\frac{k^2}{2m} + \alpha(\sigma_xk_y -
    \sigma_yk_x)` with both subbands occupied, :math:`\chi_{xy} = -\chi_{yx} =
    \frac{e\tau m\alpha}{4\pi}` at a constant :math:`\tau`, whatever the Fermi
    energy, and twice that with the vertex corrections of point impurities
    (*impurity_scattering*). Only the part proportional to :math:`\tau` is
    computed, not the interband one.

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    mu : Real number
        Chemical potential.
    temperature : Positive real or zero, default 0 (:math:`k_B = 1`)
    tau : Positive real or function, default 1
        Relaxation time (see the module).
    nk : Positive integer, or tuple, default 60
        k-mesh.
    operators : Array of Hermitian matrices (n_ops, norb, norb) or None, default None
        If None, the three spin components :math:`\sigma_a/2` of a model
        built with ``spin=True``. Otherwise other quantities, such as the
        orbital angular momentum or the spin of one sublattice.
    n_points : Positive integer, default 101
        Energies of the thermal average.

    Returns
    -------
    chi : Real ndarray, shape (3 or n_ops, dim)
        In units of :math:`\hbar` per unit area (volume) and unit field:
        *tau* in :math:`\hbar` over the energy unit, the field in the energy
        unit over :math:`e` and the unit of length.
    '''
    shape = _check(ks, nk)
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.relaxation_time(tau)
    error_handling.positive_int(n_points, 'n_points')
    ops = np.array([ks._spin_operator(op) for op in ('xyz' if operators is None else np.asarray(operators))])
    kpts = ks.mesh_grid(shape)[1]
    en, vel, expect = _bands(ks, kpts, ops)
    sv = expect[..., :, None] * _free_path(tau, kpts, en, vel)[..., None, :]
    en = en.reshape(shape + (-1,))
    levels, weights = _thermal_levels(mu, temperature, n_points)
    average = weights @ _mesh_average(ks, en, sv, levels)
    return -1 / _cell(ks) * average.reshape(len(ops), ks.dim)


def impurity_scattering(
    ks: KSpace, energies: float | ArrayLike, strength: float | ArrayLike = 1.,
    nk: int | tuple[int, ...] = 60, vertex: bool = True,
) -> Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]:
    r'''
    Get the scattering of dilute impurities that shift the energy of single
    sites, for the argument *tau* of the functions of this module. In the
    Born approximation, a density :math:`n_i` of impurities of potential
    :math:`u` on the site s, not magnetic, gives the collision rate

    .. math::

        \frac{1}{\tau_n(\mathbf{k})} = 2\pi\sum_s\gamma_s\sum_m
        \int_{BZ}\frac{d^dk'}{V_{BZ}}\,
        \mathrm{tr}[\rho^s_n(\mathbf{k})\rho^s_m(\mathbf{k}')]\,
        \delta(E - E_m(\mathbf{k}'))\, ,\qquad \gamma_s = n_iu^2\, ,

    with :math:`\rho^s_n` the 1x1 (with spin, 2x2) block of the projector
    :math:`|n\mathbf{k}\rangle\langle n\mathbf{k}|` on the site: the sum over
    m contains the scattering within and between the bands. The electrons
    that scatter into a state also bring their velocity. This correction to
    the relaxation time (the ladder of vertex corrections) is the solution of

    .. math::

        \boldsymbol{\Lambda}_n(\mathbf{k}) = \tau_n(\mathbf{k})\Big(\mathbf{v}_n
        + 2\pi\sum_s\gamma_s\sum_m\int_{BZ}\frac{d^dk'}{V_{BZ}}\,
        \mathrm{tr}[\rho^s_n(\mathbf{k})\rho^s_m(\mathbf{k}')]\,
        \delta(E - E_m)\,\boldsymbol{\Lambda}_m(\mathbf{k}')\Big)\, ,

    a small linear system, because the kernel is a sum of products. It
    vanishes for one orbital per cell, and doubles the current-induced spin
    of the Rashba model.

    Parameters
    ----------
    ks : **KSpace** instance, 2D or 3D, Hermitian
    energies : Real number or increasing array of real numbers
        Energies at which the scattering is computed. In between it is
        interpolated, and beyond the ends it keeps its last value: give the
        Fermi energy at zero temperature, and a grid over the thermal window
        otherwise.
    strength : Positive real or list, default 1
        :math:`\gamma_s`, the impurities per unit cell on the site times
        their squared potential (energy squared), for all the sites or one
        value per site.
    nk : Positive integer, or tuple, default 60
        k-mesh.
    vertex : Boolean, default True
        If False, the relaxation times alone. The functions of the magnetic
        field (*hall_coefficient*, *magnetoconductivity*) only take these.

    Returns
    -------
    tau : Function
        ``tau(kpts, energies, velocities)``: the vector mean free paths
        (nk, n_bands, dim), or the relaxation times (nk, n_bands) if *vertex*
        is False.

    Examples
    --------
    Example usage::

        tau = boltzmann.impurity_scattering(ks, -3.5, strength=0.01)
        chi = boltzmann.edelstein_susceptibility(ks, -3.5, tau=tau)
    '''
    shape = _check(ks, nk)
    error_handling.impurity_energies(energies)
    error_handling.scattering_strength(strength, ks.n_sites)
    error_handling.boolean(vertex, 'vertex')
    levels = np.atleast_1d(np.asarray(energies, dtype='f8'))
    gamma = np.broadcast_to(np.asarray(strength, dtype='f8'), ks.n_sites)
    # sum_c M_c M'_c = 2 pi sum_s gamma_s tr(rho^s rho'^s), M_c = <n|B_c|n>
    blocks = list(PAULI.values()) if ks.spin else [np.sqrt(2.) * np.eye(1)]
    ops = np.array([np.sqrt(PI * g) * np.kron(np.diag(np.eye(ks.n_sites)[s]), block)
                    for s, g in enumerate(gamma) if g for block in blocks], dtype='c16')
    n_ops, dim = len(ops), ks.dim
    en, vel, weights = _bands(ks, ks.mesh_grid(shape)[1], ops)
    mesh = en.reshape(shape + (-1,))

    def average(values, level):
        return _mesh_average(ks, mesh, values, np.array([level]))[0]
    # tr(rho) of the scattering sites is the number of electrons that they hold
    rates = np.array([average(weights, level) for level in levels])
    error_handling.scattering_states(rates[:, ::len(blocks)].sum(axis=1), levels)
    sources = np.zeros((len(levels), n_ops, dim))
    for p, level in enumerate(levels if vertex else []):
        tau = 1 / np.maximum(weights @ rates[p], 1e-300)
        both = np.concatenate([weights, vel], axis=-1) * tau[..., None]
        out = average(weights[..., :, None] * both[..., None, :], level).reshape(n_ops, -1)
        # the number of electrons is conserved: the kernel has the eigenvalue
        # 1, for a shift of all the mean free paths, fixed by a zero average
        found = np.linalg.lstsq(np.eye(n_ops) - out[:, :n_ops], out[:, n_ops:], rcond=1e-6)[0]
        shift = average(tau[..., None] * (vel + weights @ found), level) / average(np.ones(en.shape + (1,)), level)
        sources[p] = found - rates[p][:, None] * shift

    def scattering(kpts, en, vel):
        weights = _bands(ks, kpts, ops)[2]

        def at(values):
            # linear interpolation in energy
            if len(levels) == 1:
                return np.broadcast_to(values[0], en.shape + values.shape[1:])
            p = np.clip(np.searchsorted(levels, en) - 1, 0, len(levels) - 2)
            u = np.clip((en - levels[p]) / (levels[p + 1] - levels[p]), 0., 1.)
            u = u.reshape(u.shape + (1,) * (values.ndim - 1))
            return (1 - u) * values[p] + u * values[p + 1]
        tau = 1 / np.maximum(np.einsum('knc,knc->kn', weights, at(rates)), 1e-300)
        if not vertex:
            return tau
        return tau[..., None] * (vel + np.einsum('knc,knca->kna', weights, at(sources)))
    return scattering
