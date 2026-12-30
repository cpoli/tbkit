'''
**transient** computes time-dependent transport: the currents and densities
of a **transport.Transport** device after its leads are driven by voltage
pulses, or its own Hamiltonian by a time-dependent term.

* *transient* evolves the scattering states of the device in time, by an
  integral equation on the driven sites or by the steps of the source-sink
  method (Gaury et al. 2014; Weston and Waintal 2016).
* *pulse_excitations* counts the electrons and holes that a periodic
  voltage pulse creates in a Fermi sea (Keeling, Klich and Levitov 2006).

Units: :math:`\\hbar = 1` and energies in the units of the Hamiltonian, so
that times are in :math:`\\hbar` over that energy. Currents are numbers of
particles per unit time, and a voltage is the shift it gives to the energy
of an electron of the lead.
'''

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

from tbkit import error_handling
from tbkit.transport import Transport, _each_lead, _lead_modes_many

#: Largest system (device and lead cells) whose scattering states are solved with dense matrices.
_DENSE = 160
#: Gauss-Legendre nodes of a panel of the evolution, and the largest product of its half-length and bandwidth.
_NODES, _SPAN = 24, 9.
#: Largest table of the evolution kernel (complex entries) before *transient* turns to Runge-Kutta steps.
_KERNEL = 2**25
#: Largest linear system of a panel, for the same choice.
_SOLVE = 6000


@dataclass
class Transient():
    r'''
    Currents and densities of a driven device, returned by *transient*.

    Attributes
    ----------
    times : Real ndarray, shape (n_t,)
    currents : Real ndarray, shape (n_t, n_leads)
        Particles per unit time entering the device from each lead.
    charge : Real ndarray, shape (n_t, n_leads)
        Particles that entered from each lead since :math:`t = 0`: the time
        integral of *currents*. Its sum over the leads is the change of the
        number of particles in the device.
    density : Real ndarray, shape (n_t, n_sites)
        Occupation of the sites of the device by the scattering states.
    '''
    times: NDArray[np.float64]
    currents: NDArray[np.float64]
    charge: NDArray[np.float64]
    density: NDArray[np.float64]


@lru_cache(maxsize=64)
def _gauss(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    '''
    Private function. The *n* Gauss-Legendre nodes and weights on [-1, 1].
    '''
    return np.polynomial.legendre.leggauss(n)


def _vander(x: NDArray[np.float64], n: int = _NODES) -> NDArray[np.float64]:
    '''
    Private function. The first *n* Legendre polynomials at the points *x*,
    one per column.
    '''
    out = np.empty((n, len(x)))
    out[0], out[1] = 1, x
    for k in range(2, n):
        out[k] = ((2 * k - 1) * x * out[k - 1] - (k - 1) * out[k - 2]) / k
    return out.T


@lru_cache(maxsize=8)
def _to_poly(n: int = _NODES) -> NDArray[np.float64]:
    '''
    Private function. The matrix from the values at the *n* Gauss-Legendre
    nodes to the coefficients of the Legendre polynomials.
    '''
    x, w = _gauss(n)
    return (np.arange(n) + 0.5)[:, None] * _vander(x, n).T * w


def _band_edges(h0: NDArray[np.complex128], v: NDArray[np.complex128], n_k: int = 65) -> list[float]:
    r'''
    Private function. Energies of the extrema of the subbands of
    :math:`h_0 + ve^{ik} + v^\dagger e^{-ik}`: the thresholds of the lead's
    modes, located on a grid of *n_k* momenta and refined.
    '''
    def bands(k):
        hop = v * np.exp(1j * k)
        return np.linalg.eigvalsh(h0 + hop + hop.conj().T)

    ks = np.linspace(0, 2 * np.pi, n_k)
    grid = np.array([bands(k) for k in ks[:-1]])
    edges = []
    for b in range(len(h0)):
        for sign in (1, -1):
            e = sign * grid[:, b]
            for i in np.flatnonzero((e <= np.roll(e, 1)) & (e <= np.roll(e, -1))):
                found = opt.minimize_scalar(lambda k: sign * bands(k)[b], method='bounded',
                                            bounds=(ks[i] - ks[1], ks[i] + ks[1]),
                                            options={'xatol': 1e-9})
                edges.append(sign * min(found.fun, e[i]))
    return edges


def _energies(
    leads: list, mu: NDArray[np.float64], temperature: float, t_max: float, n_energies: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. Nodes and weights of the integral over the energies of
    the occupied states. The range is cut at the thresholds of the modes and
    at the chemical potentials, and on every piece
    :math:`E = E_0 + \Delta\cos\theta` with Gauss-Legendre nodes in
    :math:`\theta`, which absorbs the inverse square roots of the density
    of states at a threshold.
    '''
    edges = np.concatenate([_band_edges(h0, v) for h0, v, _, _ in leads])
    top = min(np.max(mu) + 40 * temperature, np.max(edges))
    cuts = np.concatenate([edges, mu, mu - 8 * temperature, mu + 8 * temperature, [top]])
    cuts = np.sort(cuts[(cuts >= np.min(edges)) & (cuts <= top)])
    nodes, weights = [np.zeros(0)], [np.zeros(0)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 1e-9:
            continue
        # the states at E and E' interfere over the time t_max
        n = n_energies or 16 + int(np.ceil(0.6 * (b - a) * t_max))
        x, w = _gauss(n)
        theta = np.pi * (x + 1) / 2
        nodes.append((a + b) / 2 - (b - a) / 2 * np.cos(theta))
        weights.append(w * np.pi / 2 * (b - a) / 2 * np.sin(theta))
    return np.concatenate(nodes), np.concatenate(weights)


def _samples(voltage: Callable, t: NDArray[np.float64]) -> NDArray[np.float64]:
    r'''
    Private function. *voltage* at the times *t* (one dimension): in one
    call if the function takes arrays, which its values at three of the
    times confirm, otherwise time by time.
    '''
    try:
        values = np.asarray(voltage(t))
        probe = [0, len(t) // 2, -1]
        if values.shape == t.shape and values.dtype.kind in 'fi' and np.all(np.isfinite(values)) \
                and np.array_equal(values[probe], [voltage(s) for s in t[probe]]):
            return values.astype('f8')
    except (TypeError, ValueError):
        pass
    return np.array([error_handling.drive_value(voltage(s)) for s in t], 'f8')


def _phases(voltages: dict, knots: NDArray[np.float64]) -> dict:
    r'''
    Private function. :math:`\int_0^tV_l(t')\,dt'` of every driven lead at the
    increasing times *knots* (the first one is 0), with four Gauss-Legendre
    nodes per interval.
    '''
    x, w = _gauss(4)
    half = np.diff(knots) / 2
    out = {}
    for lead, volt in voltages.items():
        t = (knots[:-1] + half)[:, None] + half[:, None] * x
        values = _samples(volt, t.ravel()).reshape(t.shape)
        out[lead] = np.concatenate([[0.], np.cumsum(half * (values @ w))])
    return out


class _Evolution():
    r'''
    Private class. The equation of motion of the scattering states of a
    device with finite, absorbing leads. The device comes first, then
    *n_cells* cells of every lead.
    '''
    def __init__(self, tr: Transport, n_cells: int, absorption: float) -> None:
        self.n = tr._ham.shape[0]
        blocks: list = [tr._ham]
        self.cells, self.taus, self.sites = [], [], []
        size = self.n
        # imaginary potential rising as the sixth power of the depth in the
        # lead (Weston and Waintal 2016), of integral *absorption* velocities
        depth = (np.arange(n_cells) + 1) / n_cells
        eta = 7 * absorption / n_cells * depth ** 6
        for h0, v, tau, sites in tr.leads:
            m = len(h0)
            speed = 2 * np.linalg.norm(v, 2)
            blocks.append(sp.kron(sp.eye(n_cells), h0) + sp.kron(sp.eye(n_cells, k=1), v)
                          + sp.kron(sp.eye(n_cells, k=-1), v.conj().T)
                          - 1j * speed * sp.kron(sp.diags(eta), sp.eye(m)))
            self.cells.append(np.arange(size, size + m))
            self.taus.append(np.asarray(tau, 'c16'))
            self.sites.append(np.asarray(sites))
            size += m * n_cells
        ham = sp.lil_matrix(sp.block_diag(blocks), dtype='c16')
        for tau, sites, cell in zip(self.taus, self.sites, self.cells):
            ham[np.ix_(sites, cell)] = tau
            ham[np.ix_(cell, sites)] = tau.conj().T
        self.ham = ham.tocsr()

    def force(self, psi, stat, phases, extra):
        r'''
        Private method. :math:`-i[H(t)\bar\psi + (H(t) - H(0))\psi^{st}]`, and
        the current amplitudes of every lead, for the correction *psi* and
        the stationary state *stat* on the device, then on the first cell of
        every lead.
        '''
        out = self.ham @ psi
        currents = np.empty((len(self.cells), psi.shape[1]))
        shift = self.n
        for l, (tau, sites, cell) in enumerate(zip(self.taus, self.sites, self.cells)):
            m = len(cell)
            lead = psi[cell] + stat[shift:shift + m]
            device = psi[sites] + stat[sites]
            shift += m
            hop = tau * np.exp(-1j * phases[l])
            if phases[l]:
                out[sites] += (hop - tau) @ lead
                out[cell] += (hop - tau).conj().T @ device
            currents[l] = 2 * np.sum((device.conj() * (hop @ lead)).imag, axis=0)
        if extra is not None:
            out[:self.n] += extra @ (psi[:self.n] + stat[:self.n])
        out *= -1j
        return out, currents


def _stationary(
    tr: Transport, energies: NDArray[np.float64], occupied: NDArray[np.bool_],
) -> tuple[NDArray[np.complex128], NDArray[np.int64], NDArray[np.int64]]:
    r'''
    Private function. The scattering states of unit current injected at
    *energies* by the leads *occupied* there (energies x leads), one per
    column, on the device and then on the first cell of every lead; the
    index of the energy and the lead of each column. The equations are those
    of *Transport._scattering*, solved for all the energies at once when the
    device is small (*_DENSE*).
    '''
    n, sizes = tr._ham.shape[0], [len(h0) for h0, _, _, _ in tr.leads]
    ends = n + np.cumsum([0] + sizes)
    found = _each_lead(tr.leads, tr._laws, lambda h0, v, law: _lead_modes_many(h0, v, energies, law))
    counts = np.array([[f[1] for f in modes] for modes in found], int).reshape(len(sizes), len(energies))
    states: list = [np.zeros((ends[-1], 0), 'c16')]
    where: list = [np.zeros(0, int)]
    source: list = [np.zeros(0, int)]
    dense = ends[-1] <= _DENSE
    ham = tr._ham.toarray() if dense else tr._ham
    # energies with the same number of modes in every lead go together
    _, group = np.unique(counts, axis=1, return_inverse=True)
    group = np.ravel(group)
    for g in range(np.max(group, initial=-1) + 1):
        idx = np.flatnonzero(group == g)
        for part in np.array_split(idx, 1 + len(idx) * ends[-1] ** 2 // 2**21) if dense else idx[:, None]:
            n_in = counts[:, part[0]]
            starts = np.cumsum([0, *n_in])
            en = energies[part][:, None, None]
            rhs = np.zeros((len(part), ends[-1], starts[-1]), 'c16')
            cells = np.zeros((len(part), ends[-1] - n, starts[-1]), 'c16')
            blocks: list = []
            for l, (h0, v, tau, sites) in enumerate(tr.leads):
                u0, u1 = (np.array([found[l][e][i] for e in part]) for i in (2, 3))
                phi, lam = (np.array([x[..., :n_in[l]] for x in y]) for y in zip(
                    *[(found[l][e][0].wave_functions, np.exp(1j * found[l][e][0].momenta)) for e in part]))
                lead, cols = slice(ends[l], ends[l + 1]), slice(starts[l], starts[l + 1])
                blocks.append((lead, sites, tau, u0, en * u0 - h0 @ u0 - v @ u1))
                rhs[:, sites, cols] += tau @ phi
                rhs[:, lead, cols] = -(en * phi - h0 @ phi - v @ (phi * lam[:, None]))
                cells[:, ends[l] - n:ends[l + 1] - n, cols] = phi
            if dense:
                mat = np.zeros((len(part), ends[-1], ends[-1]), 'c16')
                mat[:, :n, :n] = -ham
                mat[:, np.arange(n), np.arange(n)] += en[:, 0]
                for lead, sites, tau, u0, surface in blocks:
                    mat[:, sites, lead] -= tau @ u0
                    mat[:, lead, sites] -= tau.conj().T
                    mat[:, lead, lead] = surface
                sol = np.linalg.solve(mat, rhs)
            else:
                sol = tr._scattering(energies[part[0]], list(range(len(sizes))),
                                     found=[f[part[0]] for f in found])[1][None]
            for lead, _, _, u0, _ in blocks:
                sol[:, lead] = u0 @ sol[:, lead]
            sol[:, n:] += cells
            keep = np.repeat(occupied[part], n_in, axis=1)
            states.append(np.moveaxis(sol, 1, 0)[:, keep])
            e_of, col = np.nonzero(keep)
            where.append(part[e_of])
            source.append(np.repeat(np.arange(len(sizes)), n_in)[col])
    return np.hstack(states), np.concatenate(where), np.concatenate(source)


def _device_term(value, n: int):
    '''
    Private function. The time-dependent term as a sparse matrix, from
    onsite energies or a matrix.
    '''
    mat = sp.csr_matrix(sp.diags(value) if np.ndim(value) == 1 else value)
    error_handling.device_term(mat, n)
    return mat


def _device_terms(device: Callable, t: NDArray[np.float64], n: int) -> tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.complex128]]:
    r'''
    Private function. The term of the device at the times *t*: rows and
    columns of its entries, and their values (one row per time).
    '''
    values = [device(s) for s in t]
    if all(not sp.issparse(v) and np.shape(v) == (n,) for v in values):
        diag = np.array(values)
        # Hermitian: real and finite
        if not np.all(np.isfinite(diag)) or np.max(np.abs(diag.imag)) > 5e-11:
            error_handling.device_term(sp.diags(diag[np.argmax(np.sum(np.abs(diag.imag) + ~np.isfinite(diag), 1))]), n)
        i = np.flatnonzero(np.any(diag, axis=0))
        return i, i, diag[:, i].astype('c16')
    rows = sp.vstack([_device_term(v, n).reshape(1, -1) for v in values], format='csr')
    entries = np.unique(rows.indices[rows.data != 0])
    return entries // n, entries % n, rows[:, entries].toarray().astype('c16')


def _legendre(x: NDArray[np.float64]) -> NDArray[np.float64]:
    r'''
    Private function. The matrix from the values at the *_NODES* nodes of a
    panel [-1, 1] to those at *x* of the interpolating polynomial.
    '''
    return _vander(x) @ _to_poly()


class _Drive():
    r'''
    Private class. The drive on panels of *_NODES* Gauss-Legendre nodes
    that cover [0, *t_max*]. A panel is halved until its length times the
    bandwidth of the evolution is within *_SPAN* (*radius* is the half-width
    of the undriven spectrum) and the polynomial through the drive at its
    nodes gives the drive in its two halves too, down to a panel over which
    any jump is harmless.

    Attributes: *edges*, the ends of the panels; *phases*, of shape
    (n_panels, _NODES, n_leads), the integrals of the voltages; *extras*, the
    terms of the device on every panel (*_device_terms*, or None).
    '''
    def __init__(self, voltages: dict, device: Callable | None, t_max: float, radius: float,
                 n: int, n_leads: int) -> None:
        x, w = _gauss(_NODES)
        halves = _legendre(np.concatenate([(x - 1) / 2, (x + 1) / 2]))
        # integrals of the interpolating polynomial from the start of the panel to the nodes
        partial = np.array([(1 + a) / 2 * (w @ _legendre((1 + a) * (1 + x) / 2 - 1)) for a in x])

        def sample(a, b):
            t = (a + b) / 2 + (b - a) / 2 * x
            volts = np.zeros((_NODES, n_leads))
            for lead, volt in voltages.items():
                volts[:, lead] = _samples(volt, t)
            return volts, None if device is None else _device_terms(device, t, n)

        def norm(terms):
            return np.max([np.bincount(terms[0], row, 1).max() for row in np.abs(terms[2])]) if len(terms[0]) else 0.

        def dense(*terms):
            # one row per time, one column per entry of any of the terms
            keys = [i * n + j for i, j, _ in terms]
            every = np.unique(np.concatenate(keys))
            out = np.zeros((len(terms) * _NODES, len(every)), 'c16')
            for m, (key, (_, _, values)) in enumerate(zip(keys, terms)):
                out[m * _NODES:(m + 1) * _NODES, np.searchsorted(every, key)] = values
            return out

        count = max(1, int(np.ceil(t_max * radius / (2 * _SPAN))))
        ends = np.linspace(0, t_max, count + 1)
        todo = [(a, b, *sample(a, b)) for a, b in zip(ends[:-1], ends[1:])][::-1]
        edges, phases, start = [0.], [], np.zeros(n_leads)
        self.extras: list = []
        while todo:
            a, b, volts, terms = todo.pop()
            half, mid = (b - a) / 2, (a + b) / 2
            size = np.max(np.abs(volts), initial=0) + (0 if terms is None else norm(terms))
            if size * half > 1e-6:
                first, second = sample(a, mid), sample(mid, b)
                error = np.max(np.abs(halves @ volts - np.vstack([first[0], second[0]])), initial=0)
                if terms is not None:
                    rows = dense(terms, first[1], second[1])
                    error += np.max(np.abs(halves @ rows[:_NODES] - rows[_NODES:]), initial=0)
                if error * half > 1e-7 or (radius + size) * half > 1.2 * _SPAN:
                    todo += [(mid, b, *second), (a, mid, *first)]
                    continue
            edges.append(b)
            phases.append(start + half * (partial @ volts))
            start = start + half * (w @ volts)
            self.extras.append(terms)
        self.edges, self.phases = np.array(edges), np.array(phases)


class _Kernel():
    r'''
    Private class. The propagator :math:`g(t) = \langle i|e^{-i(H - c)t}|j\rangle`
    of the undriven device with its semi-infinite leads, from the orbitals
    *cols* to every orbital of the device and of the first cell of the
    leads. Its Chebyshev expansion

    .. math::

        g(t) = \sum_k(2 - \delta_{k0})(-i)^kJ_k(Rt)\,\langle i|T_k((H - c)/R)|j\rangle

    stops at :math:`k\approx Rt`, and as :math:`T_k` only connects orbitals
    *k* hoppings apart, leads of half as many cells are exact: nothing comes
    back from their ends. The propagator is tabulated as polynomials on
    panels of [0, *t_max*].
    '''
    def __init__(self, tr: Transport, t_max: float) -> None:
        n = tr._ham.shape[0]
        # Gershgorin bounds of the spectrum
        diag, off = [tr._ham.diagonal().real], [np.asarray(abs(tr._ham).sum(axis=1)).ravel()]
        off[0] = off[0] - np.abs(tr._ham.diagonal())
        for h0, v, tau, sites in tr.leads:
            diag.append(np.diag(h0).real)
            hop = np.sum(np.abs(v), axis=1) + np.sum(np.abs(v), axis=0)
            off.append(np.sum(np.abs(h0), axis=1) - np.abs(np.diag(h0)) + np.maximum(hop, np.sum(np.abs(tau), axis=0)
                                                                                     + np.sum(np.abs(v), axis=1)))
            off[0][sites] += np.sum(np.abs(tau), axis=1)
        d, o = np.concatenate(diag), np.concatenate(off)
        low, high = np.min(d - o), np.max(d + o)
        self.center, self.radius = (low + high) / 2, max((high - low) / 2, 1e-12)
        self.t_max, self.tr, self.size = t_max, tr, n + sum(len(h0) for h0, _, _, _ in tr.leads)
        reach = self.radius * t_max
        self.order = int(reach + 9 * np.cbrt(reach) + 14)
        self.pieces = max(1, int(np.ceil(reach / (2 * _SPAN))))

    def tabulate(self, cols: NDArray[np.int64]) -> None:
        r'''
        Private method. Compute the propagator from the orbitals *cols*.
        '''
        tr, cells = self.tr, self.order // 2 + 2
        n, sizes = tr._ham.shape[0], [len(h0) for h0, _, _, _ in tr.leads]
        # the device, then the first cell of every lead, the second cell of every lead...
        h0, v, tau = (sp.block_diag([sp.csr_matrix(lead[i]) for lead in tr.leads], format='csr') for i in range(3))
        put = np.concatenate([np.asarray(l[3]) for l in tr.leads])
        tau = sp.csr_matrix((np.ones(len(put)), (put, np.arange(len(put)))), shape=(n, len(put))) @ tau
        chain = sp.kron(sp.eye(cells), h0) + sp.kron(sp.eye(cells, k=1), v) + sp.kron(sp.eye(cells, k=-1), v.conj().T)
        side = sp.hstack([tau, sp.csr_matrix((n, sum(sizes) * (cells - 1)))])
        ham = sp.bmat([[tr._ham, side], [side.conj().T, chain]], format='csr')
        ham = (ham - self.center * sp.eye(ham.shape[0])) / self.radius
        ham = sp.csr_matrix(ham if np.any(ham.data.imag) else ham.real)
        ham.eliminate_zeros()
        last = np.zeros((ham.shape[0], len(cols)), ham.dtype)
        last[cols, np.arange(len(cols))] = 1
        new = ham @ last
        ham = 2 * ham
        moments = np.empty((self.order, self.size, len(cols)), ham.dtype)
        moments[0], moments[1] = last[:self.size], new[:self.size]
        for k in range(2, self.order):
            last, new = new, ham @ new - last
            moments[k] = new[:self.size]
        # polynomials in the time on every piece
        x, w = _gauss(_NODES)
        t = self.t_max / self.pieces * (np.arange(self.pieces)[:, None] + (x + 1) / 2)
        # (2 - d_k0) (-i)^k J_k are the cosine coefficients of exp(-i R t cos(theta)): the even orders
        # are real, the odd ones imaginary
        n_theta = 2 * self.order
        wave = np.exp(-1j * np.multiply.outer(self.radius * t.ravel(), np.cos(np.pi * np.arange(self.order + 1)
                                                                              / self.order)))
        wave = np.concatenate([wave, wave[:, -2:0:-1]], axis=1)
        bessel = np.fft.fft(wave, axis=1)[:, :self.order] * (2 / n_theta)
        bessel[:, 0] /= 2
        moments = moments.reshape(self.order, -1)
        table = bessel[:, ::2].real @ moments[::2] + 1j * (bessel[:, 1::2].imag @ moments[1::2])
        self.table = _to_poly() @ table.reshape(self.pieces, _NODES, -1)
        self.shape = (self.size, len(cols))

    def __call__(self, t: NDArray[np.float64], rows: NDArray[np.int64]) -> NDArray[np.complex128]:
        r'''
        Private method. The propagator at the times *t*, shape
        (n_t, n_rows, n_cols).
        '''
        scaled = t / self.t_max * self.pieces
        piece = np.clip(scaled.astype(int), 0, self.pieces - 1)
        poly = _vander(2 * (scaled - piece) - 1)
        out = np.empty((len(t), len(rows) * self.shape[1]), 'c16')
        for p in np.unique(piece):
            here = piece == p
            coefs = np.ascontiguousarray(self.table[p].reshape(_NODES, *self.shape)[:, rows]).reshape(_NODES, -1)
            out[here] = (poly[here] @ coefs.view('f8')).view('c16')
        return out.reshape(len(t), len(rows), self.shape[1])


def _driven(tr: Transport, drive: _Drive) -> NDArray[np.int64]:
    r'''
    Private function. The orbitals that the drive acts on: the ends of the
    coupling to the driven leads (device sites, and first cell of the lead)
    and the non-zero rows and columns of the terms of the device.
    '''
    found = [np.zeros(0, int)]
    start = tr._ham.shape[0]
    for l, (h0, _, _, sites) in enumerate(tr.leads):
        if np.any(drive.phases[:, :, l]):
            found += [np.asarray(sites), np.arange(start, start + len(h0))]
        start += len(h0)
    for terms in drive.extras:
        if terms is not None:
            found += [terms[0], terms[1]]
    return np.unique(np.concatenate(found))


def _by_kernel(
    tr: Transport, kernel: _Kernel, drive: _Drive, cols: NDArray[np.int64], times: NDArray[np.float64],
    stat: NDArray[np.complex128], energy: NDArray[np.float64], fill: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. Currents, charges and densities of *transient* from
    the integral equation of the driven orbitals *cols*,

    .. math::

        \psi(t) = e^{-iEt}\psi^{st} - i\int_0^tg(t - s)W(s)\psi(s)\,ds\, ,

    solved panel by panel (*_Drive*): inside a panel :math:`W\psi` is the
    polynomial through its values at the nodes, and the past panels are
    integrated by Gauss-Legendre quadrature. The energies are measured from
    the center of the spectrum.
    '''
    n, n_leads, n_c, n_s = tr._ham.shape[0], len(tr.leads), len(cols), len(fill)
    x, w = _gauss(_NODES)
    ends = n + np.cumsum([0] + [len(h0) for h0, _, _, _ in tr.leads])
    # the orbitals of the currents and of the drive
    rows = np.unique(np.concatenate([cols, np.arange(n, ends[-1]), *[sites for _, _, _, sites in tr.leads]]))
    couplings = [(np.asarray(sites), np.arange(a, b), tau)
                 for (_, _, tau, sites), a, b in zip(tr.leads, ends[:-1], ends[1:])]
    # the currents are quadratic in the states: finer nodes, and their integral from the start of the panel
    fine, fine_w = _gauss(2 * _NODES)
    to_fine = _legendre(fine)
    n_p = len(drive.edges) - 1
    starts, half = drive.edges[:-1], np.diff(drive.edges) / 2
    nodes = (starts + half)[:, None] + half[:, None] * x
    panel = np.clip(np.searchsorted(drive.edges, times) - 1, 0, n_p - 1)
    source = np.zeros((n_p * _NODES * n_c, n_s), 'c16')
    currents, charge = np.zeros((2, len(times), n_leads))
    density = np.zeros((len(times), n))
    passed = np.zeros(n_leads)
    every, every_row = list(nodes), np.arange(ends[-1])
    own: dict = {}

    def free(t, which):
        phase = np.exp(-1j * np.multiply.outer(t, energy - kernel.center))
        return (phase[:, None] * stat[which]).reshape(-1, n_s)

    def flows(states, which, phase):
        # the currents of the states of the orbitals *which*, one row per time
        states = states.reshape(len(phase), len(which), n_s)
        out = np.empty((len(phase), n_leads))
        for l, (sites, cell, tau) in enumerate(couplings):
            a = states[:, np.searchsorted(which, sites)]
            b = phase[:, l, None, None] * (tau @ states[:, np.searchsorted(which, cell)])
            out[:, l] = 2 * np.sum(a.real * b.imag - a.imag * b.real, axis=1) @ fill
        return out

    def propagate(p, t, which):
        # from the sources of the panels before p, then of p, to the orbitals *which* at the times t of p
        past, weights = nodes[:p].ravel(), (half[:p, None] * w).ravel()
        g = kernel((t[:, None] - past).ravel(), which).reshape(len(t), len(past), len(which), n_c)
        before = np.swapaxes(g * weights[:, None, None], 1, 2).reshape(len(t) * len(which), -1)
        # panels of the same length share their own part at the nodes
        key = round(half[p], 12) if t is every[p] else None
        if key not in own:
            tau = (t - starts[p])[:, None]
            # the source at a time s acts for the time t - s
            g = kernel((tau * (1 - x) / 2).ravel(), which).reshape(len(t), _NODES, -1)
            lagrange = _legendre((tau * (x + 1) / 2 / half[p] - 1).ravel()).reshape(len(t), _NODES, _NODES)
            inside = np.swapaxes(lagrange * (tau * w / 2)[:, :, None], 1, 2) @ g
            inside = np.swapaxes(inside.reshape(len(t), _NODES, len(which), n_c), 1, 2)
            inside = inside.reshape(len(t) * len(which), -1)
            if key is None:
                return before, inside
            own[key] = inside
        return before, own[key]

    for p in range(n_p):
        done, size = p * _NODES * n_c, _NODES * n_c
        # the drive between the orbitals *cols* at the nodes
        phase = np.exp(-1j * drive.phases[p])
        pert = np.zeros((_NODES, n_c, n_c), 'c16')
        for l, (sites, cell, tau) in enumerate(couplings):
            if np.any(drive.phases[:, :, l]):
                i, j = np.searchsorted(cols, sites), np.searchsorted(cols, cell)
                hop = (phase[:, l] - 1)[:, None, None] * tau
                pert[:, i[:, None], j] += hop
                pert[:, j[:, None], i] += np.conj(np.swapaxes(hop, 1, 2))
        extras = drive.extras[p]
        if extras is not None:
            pert[:, np.searchsorted(cols, extras[0]), np.searchsorted(cols, extras[1])] += extras[2]
        psi = free(nodes[p], rows)
        before, inside = propagate(p, every[p], rows)
        psi += before @ source[:done]
        # psi = known + inside @ (-i W psi): solved at the orbitals *cols*, then used everywhere
        kick = (np.swapaxes(inside.reshape(-1, _NODES, n_c), 0, 1) @ (-1j * pert)).swapaxes(0, 1).reshape(-1, size)
        pick = (np.arange(_NODES)[:, None] * len(rows) + np.searchsorted(rows, cols)).ravel()
        driven = np.linalg.solve(np.eye(size) - kick[pick], psi[pick])
        psi += kick @ driven
        source[done:done + size] = (-1j * pert @ driven.reshape(_NODES, n_c, n_s)).reshape(-1, n_s)

        flow = flows(to_fine @ psi.reshape(_NODES, -1), rows, np.exp(-1j * to_fine @ drive.phases[p]))
        out = np.flatnonzero(panel == p)
        if len(out):
            # at the outputs, or at the finer nodes when they are fewer
            few = len(out) <= len(fine)
            t = times[out] if few else starts[p] + half[p] * (1 + fine)
            before, inside = propagate(p, t, every_row)
            psi = free(t, every_row) + before @ source[:done] + inside @ source[done:done + size]
            at = (times[out] - starts[p]) / half[p] - 1
            if not few:
                psi = _vander(at, len(fine)) @ (_to_poly(len(fine)) @ psi.reshape(len(fine), -1))
            currents[out] = flows(psi, every_row, np.exp(-1j * _legendre(at) @ drive.phases[p]))
            density[out] = np.abs(psi.reshape(len(out), -1, n_s)[:, :n]) ** 2 @ fill
            integral = np.polynomial.legendre.legint(_to_poly(len(fine)) @ flow, lbnd=-1)
            charge[out] = passed + half[p] * np.polynomial.legendre.legval(at, integral).T
        passed = passed + half[p] * (fine_w @ flow)
    return currents, charge, density


def _by_steps(
    tr: Transport, times: NDArray[np.float64], voltages: dict[int, Callable], device: Callable | None,
    dt: float | None, n_cells: int, absorption: float,
    stat: NDArray[np.complex128], energy_of: NDArray[np.float64], fill: NDArray[np.float64], batch: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Private function. Currents, charges and densities of *transient* by
    fourth-order Runge-Kutta steps, with the leads cut after *n_cells* cells
    and a sink.
    '''
    n, n_leads = tr._ham.shape[0], len(tr.leads)
    evo = _Evolution(tr, n_cells, absorption)
    if dt is None:
        dt = 0.25 / float(abs(evo.ham).sum(axis=1).max())
    # the steps: *times* are among them, and the phases are needed at their middles
    stops = np.concatenate([[0.], times])
    counts = np.ceil(np.diff(stops) / dt - 1e-9).astype(int)
    steps = np.concatenate([np.linspace(a, b, c, endpoint=False)
                            for a, b, c in zip(stops[:-1], stops[1:], counts)] + [stops[-1:]])
    knots = np.zeros(2 * len(steps) - 1)
    knots[::2] = steps
    knots[1::2] = (steps[:-1] + steps[1:]) / 2
    phases = np.zeros((len(knots), n_leads))
    for lead, phase in _phases(voltages, knots).items():
        phases[:, lead] = phase
    extras = [None if device is None else _device_term(device(t), n) for t in knots]

    records = np.cumsum(counts)
    currents = np.zeros((len(times), n_leads))
    charge = np.zeros((len(times), n_leads))
    density = np.zeros((len(times), n))
    for a in range(0, len(fill), batch):
        part = slice(a, a + batch)
        st, en, w = stat[:, part], energy_of[part], fill[part]
        psi = np.zeros((evo.ham.shape[0], len(w)), 'c16')
        passed = np.zeros(n_leads)
        i_out = 0
        for s in range(len(steps)):
            now = st * np.exp(-1j * en * steps[s])
            k1, c1 = evo.force(psi, now, phases[2 * s], extras[2 * s])
            while i_out < len(times) and records[i_out] == s:
                currents[i_out] += c1 @ w
                charge[i_out] += passed
                density[i_out] += np.abs(psi[:n] + now[:n]) ** 2 @ w
                i_out += 1
            if s == len(steps) - 1:
                break
            h = steps[s + 1] - steps[s]
            mid = st * np.exp(-1j * en * knots[2 * s + 1])
            end = st * np.exp(-1j * en * steps[s + 1])
            k2, c2 = evo.force(psi + h / 2 * k1, mid, phases[2 * s + 1], extras[2 * s + 1])
            k3, c3 = evo.force(psi + h / 2 * k2, mid, phases[2 * s + 1], extras[2 * s + 1])
            k4, c4 = evo.force(psi + h * k3, end, phases[2 * s + 2], extras[2 * s + 2])
            psi += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            passed += h / 6 * ((c1 + 2 * c2 + 2 * c3 + c4) @ w)
    return currents, charge, density


def transient(
    tr: Transport, times: ArrayLike, voltages: dict[int, Callable] | None = None,
    device: Callable | None = None, mu: float | ArrayLike = 0., temperature: float = 0.,
    dt: float | None = None, n_energies: int | None = None, n_cells: int = 100,
    absorption: float = 4., batch: int = 512,
) -> Transient:
    r'''
    Get the currents and the densities of a device driven from
    :math:`t = 0` on by voltages on its leads or by a term of its own
    Hamiltonian. The electrons do not interact.

    Before :math:`t = 0` the scattering states :math:`\psi_{\alpha E}` of
    every lead *l* are filled with the Fermi function of its chemical
    potential. A voltage :math:`V_l(t)` shifts the energies of the lead,
    which a gauge transformation moves to its coupling,
    :math:`\tau_l\to\tau_le^{-i\phi_l(t)}` with
    :math:`\phi_l = \int_0^tV_l\,dt'`: the perturbation :math:`W(t)` stays at
    the device. Each state then follows the integral equation

    .. math::

        \psi(t) = e^{-iEt}\psi^{st} - i\int_0^tg(t - s)\,W(s)\,\psi(s)\,ds\, ,

    with :math:`g(t) = e^{-iHt}` the propagator of the undriven device and
    its semi-infinite leads. It is solved for all the energies together on
    the few sites where :math:`W` acts, by Gauss-Legendre panels that adapt
    to the drive. The current from lead *l* is

    .. math::

        I_l(t) = \sum_\alpha\int\frac{dE}{2\pi}\,f_\alpha(E)\,
        2\,\mathrm{Im}\,\psi^\dagger(t)\,\tau_le^{-i\phi_l(t)}\,\psi_l(t)\, ,

    and a full channel carries :math:`V/2\pi` (that is, :math:`e^2V/h`).

    Parameters
    ----------
    tr : **Transport**
        Hermitian device with its leads (*add_lead*).
    times : Array of real numbers
        Increasing times :math:`\ge 0` of the output.
    voltages : Dictionary {lead: function}. Default value None
        Function of the time returning the voltage of the lead.
    device : Function. Default value None
        Function of the time returning what is added to the Hamiltonian of
        the device from :math:`t = 0` on: its n_sites onsite energies, or a
        Hermitian matrix (sparse or dense).
    mu : Real number or one per lead. Default value 0.
        Chemical potentials before the drive.
    temperature : Real number. Default value 0.
        Temperature :math:`k_BT`.
    dt : Positive real number. Default value None
        None: the integral equation. A number: integrate the equation of
        motion instead by fourth-order Runge-Kutta steps of at most *dt*,
        which must resolve the drive, in leads of finite length (see the
        notes).
    n_energies : Positive integer. Default value None
        Energies per interval between two thresholds (or chemical
        potentials). None: 16 plus 0.6 times the width of the interval times
        the last time.
    n_cells : Positive integer. Default value 100
        Cells of each lead kept by the Runge-Kutta steps.
    absorption : Positive real number. Default value 4.
        Runge-Kutta steps only: integral of the sink over the lead, in
        units of its largest velocity. A wave of that velocity comes back reduced by
        :math:`e^{-2\times}` *absorption*.
    batch : Positive integer. Default value 512
        States evolved together.

    Returns
    -------
    res : **Transient**: *times*, *currents*, *charge*, *density*

    Notes
    -----
    Bound states of the device, outside the bands of all the leads, are not
    scattering states: they are left out, of the initial density and of the
    evolution.

    The drive is sampled at 24 points per panel: give *dt* for a pulse much
    narrower than the inverse bandwidth of the device, which could fall
    between them.

    The integral equation needs memory in proportion to the last time, to
    the number of sites and to the number of driven sites. When this exceeds
    512 MB, or 250 sites are driven, the Runge-Kutta steps take over, with a
    step of 0.25 over the norm of the Hamiltonian. They follow the
    correction to :math:`e^{-iEt}\psi^{st}` with a sink deep in the leads that
    absorbs the outgoing waves. The sink reflects part of the slow ones, the
    more so the steeper it is: raise *n_cells* (rather than *absorption*)
    for long times, or for a chemical potential close to a threshold, until
    the result is stable.

    References
    ----------
    B. Gaury, J. Weston, M. Santin, M. Houzet, C. Groth and X. Waintal,
    Phys. Rep. 534, 1 (2014); J. Weston and X. Waintal, Phys. Rev. B 93,
    134506 (2016).

    Examples
    --------
    Example usage::

        pulse = lambda t: 2 * w / ((t - t0) ** 2 + w ** 2)    # one flux quantum
        res = transient(tr, np.linspace(0, 100, 201), voltages={0: pulse})
        res.charge[-1]                                        # electrons through each lead
    '''
    error_handling.transport_device(tr, Transport)
    error_handling.driven_device(tr)
    times = np.asarray(times, 'f8')
    error_handling.drive_times(times)
    voltages = {} if voltages is None else voltages
    error_handling.lead_voltages(voltages, len(tr.leads))
    error_handling.callable_or_none(device, 'device')
    mu = np.asarray(error_handling.real_values(mu, 'mu'))
    error_handling.lead_potentials(mu, len(tr.leads))
    mu = np.broadcast_to(mu, (len(tr.leads),))
    error_handling.positive_real_zero(temperature, 'temperature')
    if dt is not None:
        error_handling.positive_real(dt, 'dt')
    if n_energies is not None:
        error_handling.positive_int(n_energies, 'n_energies')
    error_handling.positive_int(n_cells, 'n_cells')
    error_handling.positive_real(absorption, 'absorption')
    error_handling.positive_int(batch, 'batch')

    # the stationary states on the device and on the first cell of every lead
    nodes, weights = _energies(tr.leads, mu, temperature, times[-1], n_energies)
    fermi = np.where(nodes[:, None] < mu, 1., 0.) if temperature == 0 else expit((mu - nodes[:, None]) / temperature)
    stat, where, source = _stationary(tr, nodes, fermi > 1e-15)
    energy_of, fill = nodes[where], weights[where] * fermi[where, source] / (2 * np.pi)

    n, n_leads = tr._ham.shape[0], len(tr.leads)
    currents, charge, density = (np.zeros((len(times), m)) for m in (n_leads, n_leads, n))
    if dt is None and len(fill):
        kernel = _Kernel(tr, times[-1])
        drive = _Drive(voltages, device, times[-1], kernel.radius, n, n_leads)
        cols = _driven(tr, drive)
        entries = kernel.pieces * _NODES * kernel.size * len(cols)
        if entries <= _KERNEL and _NODES * len(cols) <= _SOLVE:
            kernel.tabulate(cols)
            for a in range(0, len(fill), batch):
                part = slice(a, a + batch)
                for total, new in zip((currents, charge, density), _by_kernel(
                        tr, kernel, drive, cols, times, stat[:, part], energy_of[part], fill[part])):
                    total += new
            return Transient(times, currents, charge, density)
    currents, charge, density = _by_steps(tr, times, voltages, device, dt, n_cells, absorption,
                                          stat, energy_of, fill, batch)
    return Transient(times, currents, charge, density)


def pulse_excitations(voltage: Callable, period: float, n_times: int = 4096) -> tuple[float, float]:
    r'''
    Get the numbers of electrons and holes that a periodic voltage creates
    per period in the Fermi sea of a lead at zero temperature.

    The voltage multiplies the states of the lead by :math:`e^{-i\phi(t)}`,
    :math:`\phi = \int V\,dt`, which adds :math:`(m + \bar n)\,2\pi/T` to
    their energy with the probability :math:`|p_m|^2`: :math:`\bar n = \int_0^T V\,dt/2\pi`
    is the charge of the pulse, and :math:`p_m` the Fourier coefficients of
    the phase of the voltage without its mean. Then

    .. math::

        N_e = \sum_{m + \bar n > 0}(m + \bar n)|p_m|^2\, ,\qquad
        N_h = \sum_{m + \bar n < 0}|m + \bar n|\,|p_m|^2\, ,

    whose difference is :math:`\bar n`. Lorentzian pulses of integer
    :math:`\bar n` create no hole at all (Levitov; Keeling, Klich and Levitov
    2006): these are the levitons of Dubois et al. (2013).

    Parameters
    ----------
    voltage : Function
        Voltage at a time in [0, *period*]. For pulses overlapping their
        neighbours it must be their sum over the periods.
    period : Positive real number
    n_times : Positive integer. Default value 4096
        Times of the Fourier transform.

    Returns
    -------
    electrons, holes : Real numbers

    Examples
    --------
    Example usage::

        electrons, holes = pulse_excitations(lambda t: 0.1 * (1 - np.cos(0.1 * t)), 20 * np.pi)
    '''
    error_handling.callable_or_none(voltage, 'voltage')
    error_handling.positive_real(period, 'period')
    error_handling.positive_int(n_times, 'n_times')
    knots = np.linspace(0, period, n_times + 1)
    phase = _phases({0: voltage}, knots)[0]
    flux = phase[-1] / (2 * np.pi)
    probs = np.abs(np.fft.ifft(np.exp(-1j * (phase - 2 * np.pi * flux * knots / period)[:-1]))) ** 2
    quanta = np.fft.fftfreq(n_times, 1 / n_times) + flux
    return float(np.sum(probs * np.maximum(quanta, 0))), float(np.sum(probs * np.maximum(-quanta, 0)))
