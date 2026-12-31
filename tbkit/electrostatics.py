r"""
Electrostatics of gated devices: the potential of the electrons themselves.

* :class:`Poisson` -- the Poisson equation on a rectangular grid (1D to 3D)
  with a dielectric constant and metallic gates: the potential that a gate
  puts on the device, and the interaction of two electrons of the device
  screened by the gates.
* :func:`equilibrium_density` -- the number of electrons on every site of a
  :class:`~tbkit.transport.Transport` device, bound states included.
* :func:`hartree_poisson` -- the density and the potential made consistent
  with each other, in equilibrium or under a bias.

Every potential is the potential *energy of an electron*: a gate at the
voltage :math:`V_g` (in volts) is at the potential energy :math:`-V_g` (in eV),
and a positive gate voltage attracts the electrons. Grounded gates and an
interaction :math:`U_{ij}` between the sites give

.. math::

    V_i = V^{ext}_i + \sum_jU_{ij}(n_j - n^0_j)\, ,

with :math:`n^0` the positive background, in electrons per site. The Hartree
potential keeps the interaction of an electron with itself, small in a
device much larger than the screening length, and has no exchange.

Units: the interaction is ``e2`` = :math:`e^2/\epsilon_0` over a length, so
that ``e2`` is ``units.E2_EPS0`` for energies in eV and lengths in angstrom.

Examples
--------
Example usage::

    # a wire in the middle of a dielectric, above a gate that covers the bottom
    bottom = np.zeros((41, 21), dtype=bool)
    bottom[:, 0] = True
    poisson = Poisson((41, 21), gates={'bottom': bottom}, epsilon=4., e2=2.)
    wire = np.column_stack([np.arange(41), np.full(41, 10)])
    res = hartree_poisson(tr, poisson.coulomb(wire), poisson.gate_potential(wire, {'bottom': -1.}),
                          background=0.5, temperature=0.05)
    res.transport.conductance([0.], 0., lead_in=0, lead_out=1)
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.linalg as LA
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import tbkit.error_handling as error_handling
from tbkit.occupation import fermi_dirac
from tbkit.transport import Transport, _each_lead, _lead_modes_many, _LayeredGreen, _merge_layers
from tbkit.wannier import ANDERSON_DEPTH, _anderson


_LAYER = 1500  # widest layer of grid nodes that _LayeredCholesky takes, SuperLU beyond


class _LayeredCholesky():
    r'''
    Private class. The Cholesky factorization :math:`A = LL^T` of a sparse
    positive definite matrix that couples only consecutive *layers* (lists of
    indices), with dense blocks: on a grid it is several times faster than a
    sparse factorization, whose factors fill up. It keeps the inverse of the
    diagonal blocks of :math:`L`, and its blocks below the diagonal.
    '''

    def __init__(self, mat: sp.csr_matrix, layers: list[NDArray[np.int64]]) -> None:
        self.layers = layers
        self.inv: list = []
        self.low: list = []
        for i, s in enumerate(layers):
            rows = mat[s]
            block = rows[:, s].toarray()
            if i:
                self.low.append(rows[:, layers[i - 1]] @ self.inv[-1].T)
                block -= self.low[-1] @ self.low[-1].T
            self.inv.append(LA.solve_triangular(LA.cholesky(block, lower=True), np.eye(len(s)), lower=True))

    def _forward(self, rhs) -> list[NDArray[np.float64]]:
        '''Private method. :math:`L^{-1}` *rhs* (dense or CSR), layer by layer.'''
        out: list = []
        for i, s in enumerate(self.layers):
            r = rhs[s].toarray() if sp.issparse(rhs) else rhs[s]
            if i and out[-1].any():
                r = r - self.low[i - 1] @ out[-1]
            out.append(self.inv[i] @ r if r.any() else r)
        return out

    def solve(self, rhs: NDArray[np.float64]) -> NDArray[np.float64]:
        '''Private method. :math:`A^{-1}` *rhs*.'''
        y = self._forward(rhs)
        out = np.empty_like(rhs)
        for i in reversed(range(len(y))):
            if i + 1 < len(y):
                y[i] = y[i] - self.low[i].T @ y[i + 1]
            y[i] = self.inv[i].T @ y[i]
            out[self.layers[i]] = y[i]
        return out

    def gram(self, rhs: sp.csr_matrix) -> NDArray[np.float64]:
        '''Private method. *rhs*:math:`^T A^{-1}` *rhs*, from half of the solution.'''
        out = np.zeros((rhs.shape[1], rhs.shape[1]))
        for y in self._forward(rhs):
            if y.any():
                out += y.T @ y
        return out


class _SparseLU():
    '''Private class. The methods of *_LayeredCholesky* on SuperLU, for grids too wide for dense layers.'''

    def __init__(self, mat: sp.csr_matrix) -> None:
        self.solve = spla.splu(mat.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                               options={'SymmetricMode': True}).solve

    def gram(self, rhs: sp.csr_matrix) -> NDArray[np.float64]:
        '''Private method. See *_LayeredCholesky.gram*.'''
        return rhs.T @ self.solve(rhs.toarray())


class Poisson():
    r'''
    The Poisson equation for the potential energy :math:`V` of an electron,
    :math:`-\nabla\cdot(\epsilon\nabla V) = e^2 n/\epsilon_0`, with
    :math:`n` the density of electrons, on a rectangular grid. Every node is
    the centre of a box, and the flux between two boxes takes their dielectric
    constants in series (finite volumes): the charge of the gates and the
    electrons is conserved to rounding. No field line crosses the sides of the
    grid, except along a *periodic* axis: put the gates, or
    enough vacuum, there.

    In 1D and 2D the electrons are lines and sheets of unit length along the
    missing axes.

    Parameters
    ----------
    shape : Tuple of 1 to 3 positive integers
        Number of grid nodes along each axis.
    gates : Dictionary {name: boolean array of shape *shape*}
        The nodes of each gate, a metal at a fixed potential. At least one.
    spacing : Positive real or tuple of them, default 1.
        Grid spacing along each axis.
    epsilon : Positive real, or real array of shape *shape*, default 1.
        Relative dielectric constant of the box of every node.
    e2 : Positive real, default 1.
        :math:`e^2/\epsilon_0` in the units of energy times length of the
        device (``units.E2_EPS0`` in eV and angstrom).
    periodic : Boolean or tuple of booleans, default False
        Periodic axes.
    '''

    def __init__(
        self, shape: tuple[int, ...], gates: dict[str, NDArray[np.bool_]], spacing: float | tuple[float, ...] = 1.,
        epsilon: ArrayLike = 1., e2: float = 1., periodic: bool | tuple[bool, ...] = False,
    ) -> None:
        error_handling.poisson_grid(shape, spacing)
        self.shape = tuple(shape)
        dim = len(self.shape)
        error_handling.poisson_gates(gates, self.shape)
        error_handling.positive_real(e2, 'e2')
        error_handling.periodic(periodic, dim)
        eps = np.asarray(epsilon, dtype='f8')
        eps = np.full(self.shape, eps) if eps.ndim == 0 else eps
        error_handling.grid_values(eps, 'epsilon', self.shape)
        error_handling.positive_array(eps, 'epsilon')
        self.spacing = np.broadcast_to(np.asarray(spacing, dtype='f8'), (dim,)).copy()
        self.periodic = np.broadcast_to(periodic, (dim,)).copy()
        self.e2 = e2
        size = int(np.prod(self.shape))
        nodes = np.arange(size).reshape(self.shape)
        volume = np.prod(self.spacing)
        rows, cols, vals = [], [], []
        for axis in range(dim):
            n = self.shape[axis]
            first = np.arange(n if self.periodic[axis] and n > 1 else n - 1)
            a, b = (np.take(nodes, x, axis=axis).ravel() for x in (first, (first + 1) % n))
            ea, eb = eps.ravel()[a], eps.ravel()[b]
            rows.append(a)
            cols.append(b)
            vals.append(2 * ea * eb / (ea + eb) * volume / self.spacing[axis] ** 2)
        c = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size))
        c = (c + c.T).tocsr()
        self._laplacian = (sp.diags(np.asarray(c.sum(1)).ravel()) - c).tocsr()
        self.gates = {name: np.asarray(mask).ravel() for name, mask in gates.items()}
        metal = np.any(list(self.gates.values()), axis=0)
        self._free, self._metal = np.nonzero(~metal)[0], np.nonzero(metal)[0]
        free = self._laplacian[self._free][:, self._free].tocsr()
        # layers across the axis that gives the narrowest ones (a periodic axis is folded in two)
        width = [size // n * (1 + int(p and n > 2)) for n, p in zip(self.shape, self.periodic)]
        axis = int(np.argmin(width))
        self._factor: _LayeredCholesky | _SparseLU
        if width[axis] > _LAYER:
            self._factor = _SparseLU(free)
        else:
            x = np.unravel_index(self._free, self.shape)[axis]
            if self.periodic[axis]:
                x = np.minimum(x, self.shape[axis] - x)
            self._factor = _LayeredCholesky(free, _merge_layers(x, 32))

    def _weights(self, positions: ArrayLike) -> sp.csr_matrix:
        '''
        Private method. The multilinear interpolation from the nodes to
        points, given in units of length from the first node, as a sparse
        matrix (n_points, n_nodes).
        '''
        pos = np.asarray(positions, dtype='f8')
        error_handling.grid_positions(pos, self.shape, self.spacing, self.periodic)
        n_pts, dim = pos.shape
        x = pos / self.spacing
        low = np.floor(x + 1e-9).astype(int)
        frac = np.clip(x - low, 0., 1.)
        rows, cols, vals = [], [], []
        for corner in np.ndindex(*(2,) * dim):
            weight = np.prod(np.where(corner, frac, 1. - frac), axis=1)
            node = low + np.array(corner)
            keep = weight > 0
            node = np.where(self.periodic, node % self.shape, np.minimum(node, np.array(self.shape) - 1))
            rows.append(np.nonzero(keep)[0])
            cols.append(np.ravel_multi_index(tuple(node[keep].T), self.shape))
            vals.append(weight[keep])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n_pts, int(np.prod(self.shape))))

    def _solve(self, charge: NDArray, metal: NDArray) -> NDArray[np.float64]:
        '''
        Private method. The potential on every node for *charge* electrons per
        node and the potentials *metal* of the gate nodes (one column per
        problem).
        '''
        out = np.zeros_like(charge)
        out[self._metal] = metal
        out[self._free] = self._factor.solve(self.e2 * charge[self._free] - self._laplacian[self._free] @ out)
        return out

    def _gate_values(self, voltages: dict[str, float]) -> NDArray[np.float64]:
        '''
        Private method. The potential of the gate nodes for the potential
        energies *voltages* of the gates (0 for those left out).
        '''
        error_handling.gate_values(voltages, self.gates)
        values = np.zeros(int(np.prod(self.shape)))
        for name, v in voltages.items():
            values[self.gates[name]] = v
        return values[self._metal]

    def potential(
        self, gates: dict[str, float] | None = None,
        positions: ArrayLike | None = None, density: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        r'''
        Get the potential energy of an electron on the whole grid.

        Parameters
        ----------
        gates : Dictionary {name: energy} or None, default None
            Potential energy of an electron on each gate
            (:math:`-eV_g`). The gates left out are grounded.
        positions : Real array, shape (n, dim), or None, default None
            Positions of point charges, from the first node.
        density : Real array, shape (n,), or None, default None
            Number of electrons (negative for a positive charge) at each
            position.

        Returns
        -------
        V : Real ndarray, shape *shape*
        '''
        charge = np.zeros(int(np.prod(self.shape)))
        if positions is not None:
            weights = self._weights(positions)
            dens = np.asarray(density, dtype='f8')
            error_handling.site_values(dens, 'density', weights.shape[0])
            charge = weights.T @ dens
        return self._solve(charge, self._gate_values(gates or {})).reshape(self.shape)

    def gate_potential(self, positions: ArrayLike, gates: dict[str, float]) -> NDArray[np.float64]:
        r'''
        Get the potential energy that the gates alone put on some positions
        (the *external* potential of *hartree_poisson*). With one gate at 1
        and the others grounded, it is the lever arm of that gate.

        Parameters
        ----------
        positions : Real array, shape (n, dim)
            From the first node of the grid.
        gates : Dictionary {name: energy}
            Potential energy of an electron on each gate (:math:`-eV_g`). The
            gates left out are grounded.

        Returns
        -------
        V : Real ndarray, shape (n,)
        '''
        return self._weights(positions) @ self.potential(gates).ravel()

    def coulomb(self, positions: ArrayLike) -> NDArray[np.float64]:
        r'''
        Get the interaction :math:`U_{ij}` of two electrons at two positions,
        screened by the grounded gates: the potential at :math:`i` of one
        electron at :math:`j`. The charge of an electron is spread over the
        nodes around it, so that :math:`U_{ii}` is finite and depends on the
        spacing.

        Parameters
        ----------
        positions : Real array, shape (n, dim)
            From the first node of the grid.

        Returns
        -------
        U : Real symmetric ndarray, shape (n, n)
        '''
        u = self.e2 * self._factor.gram(self._weights(positions)[:, self._free].T.tocsr())
        return (u + u.T) / 2

    def gate_charge(self, potential: ArrayLike) -> dict[str, float]:
        r'''
        Get the charge on every gate, in electrons, from the flux of the field
        that leaves it (Gauss's law). With the density inside, their sum is
        zero.

        Parameters
        ----------
        potential : Real array, shape *shape*
            As given by *potential*.

        Returns
        -------
        charge : Dictionary {name: number of electrons}
        '''
        pot = np.asarray(potential, dtype='f8')
        error_handling.grid_values(pot, 'potential', self.shape)
        flux = self._laplacian @ pot.ravel() / self.e2
        return {name: float(flux[mask].sum()) for name, mask in self.gates.items()}


@lru_cache(maxsize=8)
def _ozaki(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    '''Private function. The *n* poles and residues of *_fermi_poles*.'''
    k = np.arange(1, 2 * n)
    b, vec = LA.eigh_tridiagonal(np.zeros(2 * n), 0.5 / np.sqrt((2. * k - 1) * (2. * k + 1)))
    keep = b > 0
    return 1. / b[keep], np.abs(vec[0, keep]) ** 2 / (4 * b[keep] ** 2)


def _fermi_poles(x_max: float, tol: float = 1e-11) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. The poles :math:`z_p` and residues :math:`R_p` of the
    continued fraction of the Fermi function (Ozaki, Phys. Rev. B 75, 035123
    (2007)),

    .. math::

        \frac{1}{1 + e^x} \simeq \frac12 - \sum_{p>0}\frac{2R_px}{x^2 + z_p^2}\, ,

    with enough of them for the accuracy *tol* on :math:`|x| \le` *x_max*.
    '''
    x = np.linspace(0., x_max, 201)
    exact = fermi_dirac(x, 0., 1.)
    n = 16
    while True:
        z, r = _ozaki(n)
        if np.abs(0.5 - np.sum(2 * r * x[:, None] / (x[:, None] ** 2 + z ** 2), axis=1) - exact).max() < tol:
            return z, r
        n *= 2


def _spectral_bounds(tr: Transport) -> tuple[float, float]:
    '''
    Private function. Energies below and above every state of the device and
    of its leads (Gershgorin circles).
    '''
    diag = tr._ham.diagonal().real
    radius = np.asarray(abs(tr._ham).sum(1)).ravel() - np.abs(tr._ham.diagonal())
    lows, highs = [], []
    for h0, v, tau, sites in tr.leads:
        radius = radius + np.bincount(sites, np.abs(tau).sum(1), minlength=len(diag))
        d = np.diag(h0).real
        r = np.abs(h0).sum(1) - np.abs(np.diag(h0)) + np.abs(v).sum(0) + np.abs(v).sum(1) + np.abs(tau).sum(0)
        lows.append((d - r).min())
        highs.append((d + r).max())
    return min([(diag - radius).min()] + lows), max([(diag + radius).max()] + highs)


def equilibrium_density(
    tr: Transport, mu: float = 0., temperature: float = 0., n_points: int = 40,
) -> NDArray[np.float64]:
    r'''
    Get the number of electrons on every site of a device in equilibrium with
    its leads,

    .. math::

        n_i = -\frac1\pi\int dE\,f(E)\,\mathrm{Im}\,G^r_{ii}(E)\, .

    The integral runs in the complex plane, where :math:`G^r` is smooth: over
    the poles of the Fermi function (Ozaki 2007) at a finite temperature, on a
    half-circle that ends at :math:`\mu` at zero temperature. Unlike the sum
    over the scattering states, it counts the bound states, and it works
    without any lead.

    Parameters
    ----------
    tr : **Transport**
        The device with its leads.
    mu : Real number, default 0.
        Chemical potential.
    temperature : Non-negative real, default 0.
        :math:`k_BT`. At zero temperature :math:`\mu` must not be at a level
        of the device that no lead broadens.
    n_points : Positive integer, default 40
        Number of points of the half-circle (zero temperature only).

    Returns
    -------
    n : Real ndarray, shape (n_sites,), between 0 and 1
    '''
    error_handling.transport_device(tr, Transport)
    error_handling.real_number(mu, 'mu')
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_int(n_points, 'n_points')
    return _Filling(tr, mu, temperature, n_points).density(np.zeros(tr._ham.shape[0]))[0]


class _Filling():
    '''
    Private class. The density of *equilibrium_density* in any potential
    added to the device: the leads do not depend on it, and their
    self-energies are kept from one potential to the next.
    '''

    def __init__(self, tr: Transport, mu: float, temperature: float, n_points: int) -> None:
        self.green = _LayeredGreen(tr)
        self.mu, self.temperature, self.n_points = mu, temperature, n_points
        self.bounds = _spectral_bounds(tr)
        self.low, self.high = np.inf, -np.inf  # the window of the contour in use
        self.z: NDArray
        self.w: NDArray

    def _contour(self, pot: NDArray[np.float64]) -> None:
        '''
        Private method. The energies *z* and weights *w* of the density,
        :math:`n = n_0 + \\mathrm{Im}\\sum_z w_zG_{ii}(z)`, and the lead
        self-energies there. They change only when the potential moves states
        out of the window.
        '''
        mu, temp = self.mu, self.temperature
        low, high = self.bounds[0] + min(pot.min(), 0.), self.bounds[1] + max(pot.max(), 0.)
        if self.low <= low and high <= self.high:
            return
        margin = 0.05 * (high - low + 1.)
        self.low, self.high = low - margin, high + margin
        if temp > 0:
            zp, r = _fermi_poles(max(self.high - mu, mu - self.low, temp) / temp)
            self.z, self.w, self.start = mu + 1j * temp * zp, 2j * temp * r, 0.5
            self.first = int(np.argmin(zp))  # the smeared density of states at mu
        else:
            bottom = min(low, mu) - 2 * margin
            centre, radius = (bottom + mu) / 2, (mu - bottom) / 2
            x, w = np.polynomial.legendre.leggauss(self.n_points)
            # from the bottom (angle pi) to mu (0): dz = i arc dt, and dt = -pi/2 dx; the last point is for
            # the density of states
            arc = radius * np.exp(1j * np.pi * np.append((1. - x) / 2, 0.))
            self.z = centre + arc
            self.z[-1] = mu + 1j * radius * np.pi / self.n_points
            self.w, self.start, self.first = 0.5j * arc * np.append(w, 0.), 0., self.n_points
        self.sigma = self.green.self_energies(self.z)

    def density(self, pot: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        '''
        Private method. The density in the potential *pot*, and the local
        density of states at *mu*, smeared, with which *hartree_poisson*
        preconditions its iteration.
        '''
        self._contour(pot)
        green = self.green.diagonal(self.z, self.sigma, pot)
        return self.start + (self.w @ green).imag, -green[self.first].imag / np.pi


class HartreePoissonResult(NamedTuple):
    '''
    The self-consistent device of *hartree_poisson*.

    Attributes
    ----------
    transport : **Transport**
        The device in its self-consistent potential, with the same leads.
    potential : Real ndarray, shape (n_sites,)
        Potential energy of an electron (external and Hartree).
    density : Real ndarray, shape (n_sites,)
        Number of electrons, the *degeneracy* included.
    iterations : Integer
    '''
    transport: Transport
    potential: NDArray[np.float64]
    density: NDArray[np.float64]
    iterations: int


def hartree_poisson(
    tr: Transport, coulomb: ArrayLike, external: ArrayLike | float = 0., background: ArrayLike | float = 0.,
    mu: float | ArrayLike = 0., temperature: float = 0., degeneracy: float = 1.,
    potential: ArrayLike | None = None, mixing: float = 1., tol: float = 1e-8, max_iter: int = 100,
    n_points: int = 40, n_bias: int = 20,
) -> HartreePoissonResult:
    r'''
    Solve the Hartree and Poisson equations of a gated device together:

    .. math::

        V_i = V^{ext}_i + \sum_jU_{ij}(n_j - n^0_j)\, ,\qquad
        n_i = -\frac{g}{\pi}\int dE\,f(E)\,\mathrm{Im}\,G^r_{ii}[V](E)\, ,

    with *equilibrium_density*. Under a bias, the leads have different
    chemical potentials :math:`\mu_l`: the density in equilibrium at the lowest
    one, and the scattering states that every lead fills above it,
    :math:`\sum_l\int\frac{dE}{2\pi}[f_l(E) - f_0(E)]\sum_a|\psi_{la,i}(E)|^2`.

    The leads are not changed. To raise the band of a biased lead with its
    chemical potential, as a voltage does, shift its onsite energies when adding
    it to *tr*.

    The iteration mixes the last potentials (Anderson), preconditioned by the
    response of independent sites, :math:`[1 + gU D]^{-1}` with :math:`D` the
    local density of states: it does not slosh when the Coulomb energy
    exceeds the level spacing.

    Parameters
    ----------
    tr : **Transport**
        The device without the potential, with its leads.
    coulomb : Real symmetric array, shape (n_sites, n_sites)
        Interaction of two electrons, from *Poisson.coulomb*.
    external : Real number or array, shape (n_sites,), default 0.
        External potential energy, from *Poisson.gate_potential*.
    background : Real number or array, shape (n_sites,), default 0.
        Positive charge :math:`n^0` of every site.
    mu : Real number, or one per lead, default 0.
        Chemical potential.
    temperature : Non-negative real, default 0.
        :math:`k_BT`. A finite one helps the convergence of a device with
        sharp levels.
    degeneracy : Positive real, default 1.
        Electrons per state, 2 for the spin of a spinless device.
    potential : Real array, shape (n_sites,), or None, default None
        Starting potential, *external* for None. Follow a gate sweep with
        the potential of the last point.
    mixing : Real number in (0, 1], default 1.
        Fraction of the preconditioned step.
    tol : Positive real, default 1e-8
        Largest change of the potential at convergence.
    max_iter : Positive integer, default 100
    n_points, n_bias : Positive integers, default 40 and 20
        Points of the zero-temperature contour, and of the bias window.

    Returns
    -------
    result : **HartreePoissonResult**

    Raises
    ------
    RuntimeError
        If it does not converge.
    '''
    error_handling.transport_device(tr, Transport)
    n = tr._ham.shape[0]
    u = np.asarray(coulomb, dtype='f8')
    error_handling.coulomb_matrix(u, n)
    ext, n0 = (np.full(n, x, dtype='f8') if np.ndim(x) == 0 else np.asarray(x, dtype='f8')
               for x in (external, background))
    v = np.array(ext if potential is None else potential, dtype='f8')
    for values, name in ((ext, 'external'), (n0, 'background'), (v, 'potential')):
        error_handling.site_values(values, name, n)
    mus = np.asarray(mu, dtype='f8')
    error_handling.lead_potentials(mus, len(tr.leads))
    error_handling.positive_real_zero(temperature, 'temperature')
    error_handling.positive_real(degeneracy, 'degeneracy')
    error_handling.mixing(mixing)
    error_handling.positive_real(tol, 'tol')
    for value, name in ((max_iter, 'max_iter'), (n_points, 'n_points'), (n_bias, 'n_bias')):
        error_handling.positive_int(value, name)
    mu0 = float(mus.min())

    def device(pot):
        out = Transport(tr._ham + sp.diags(pot.astype('c16')))
        out.leads, out._laws, out.solver = tr.leads, tr._laws, tr.solver
        return out

    filling = _Filling(tr, mu0, temperature, n_points)
    bias = _BiasFilling(filling.green, tr, mus, mu0, temperature, n_bias)
    memory: list = []
    done = False
    for it in range(1, max_iter + 1):
        dens, dos = filling.density(v)
        dens = dens + bias.density(v)
        residual = ext + degeneracy * (u @ dens) - u @ n0 - v
        done = np.abs(residual).max() < tol
        if done:
            break
        step = np.linalg.solve(np.eye(n) + degeneracy * u * np.maximum(dos, 0.), residual)
        memory = (memory + [(v, step)])[-ANDERSON_DEPTH - 1:]
        v = _anderson(memory, mixing)
    error_handling.converged(done, 'hartree_poisson')
    return HartreePoissonResult(device(v), v, degeneracy * dens, it)


class _BiasFilling():
    '''
    Private class. The electrons of the scattering states that the leads fill
    above the equilibrium at *mu0* (*hartree_poisson*), in any potential added
    to the device: the energies and the modes of the leads do not depend on it.
    '''

    def __init__(
        self, green: _LayeredGreen, tr: Transport, mus: NDArray, mu0: float, temperature: float, n_bias: int,
    ) -> None:
        self.green, self.tr = green, tr
        self.parts: list = []  # (lead, energies, weights, modes, self-energies, sources, regular)
        pad = 30 * temperature
        lo, hi = mu0 - pad, float(mus.max()) + pad
        x, w = np.polynomial.legendre.leggauss(n_bias)
        for l, mu in enumerate(np.broadcast_to(mus, (len(tr.leads),)) if mus.max() > mu0 else ()):
            if mu == mu0:
                continue
            a, b = (lo, hi) if temperature > 0 else (mu0, mu)
            en = (a + b) / 2 + (b - a) / 2 * x
            filled = (fermi_dirac(en, mu, temperature) - fermi_dirac(en, mu0, temperature)) * (b - a) / 2 * w
            modes = _each_lead(tr.leads, tr._laws, lambda h0, v, law: _lead_modes_many(h0, v, en, law))
            found = [[lead[i] for lead in modes] for i in range(n_bias)]
            self.parts.append((l, en, filled / (2 * np.pi), found, *green.injection(en, found, l)))

    def density(self, pot: NDArray[np.float64]) -> NDArray[np.float64]:
        '''Private method. The electrons added by the bias, in the potential *pot*.'''
        out = np.zeros(len(pot))
        for l, en, weights, found, sigma, source, regular in self.parts:
            ok = np.flatnonzero(regular)
            psi = self.green.solve(en[ok], [s[ok] for s in sigma], pot, l, source[ok])
            out += np.einsum('z,zia,zia->i', weights[ok], psi.real, psi.real, optimize=True)
            out += np.einsum('z,zia,zia->i', weights[ok], psi.imag, psi.imag, optimize=True)
            for i in np.flatnonzero(~regular):
                dev = Transport(self.tr._ham + sp.diags(pot.astype('c16')))
                dev.leads, dev._laws, dev.solver = self.tr.leads, self.tr._laws, self.tr.solver
                psi = dev._scattering(float(en[i]), [l], found=found[i])[1][:len(pot)]
                out += weights[i] * np.sum(np.abs(psi) ** 2, axis=1)
        return out
