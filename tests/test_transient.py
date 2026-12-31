import sys

import numpy as np
import pytest
import scipy.linalg as LA
import scipy.sparse as sp

from tbkit.transient import _band_edges, pulse_excitations, transient
from tbkit.transport import Transport

H0, V = np.zeros((1, 1)), -np.ones((1, 1))


def chain(onsite, shift=0.):
    '''A chain with onsite energies, between two leads of hopping -1.'''
    n = len(onsite)
    tr = Transport(np.diag(onsite) - np.eye(n, k=1) - np.eye(n, k=-1))
    tr.add_lead(H0 + shift, V, V, [0])
    tr.add_lead(H0, V, V, [n - 1])
    return tr


def closed_chain(onsite, times, mu, temperature, volt, gate, length=70, dt=0.02):
    '''The same device in a long closed chain, by exact evolution (split steps).'''
    n = len(onsite) + 2 * length
    dev = np.arange(length, length + len(onsite))
    ham = -np.eye(n, k=1) - np.eye(n, k=-1)
    ham[dev, dev] = onsite
    en, psi = np.linalg.eigh(ham)
    fill = 1 / (np.exp((en - mu) / temperature) + 1)
    step, t, out = LA.expm(-1j * dt * ham), 0., []
    for stop in times:
        while t < stop - dt / 2:
            pot = np.zeros(n)
            pot[:length] = volt(t + dt / 2)
            pot[dev] = gate(t + dt / 2)
            half = np.exp(-1j * dt / 2 * pot)[:, None]
            psi = half * (step @ (half * psi))
            t += dt
        rho = (psi * fill) @ psi.conj().T
        a, b = length, length + len(onsite) - 1
        out.append([-2 * rho[a - 1, a].imag, -2 * rho[b + 1, b].imag, *np.diag(rho).real[dev]])
    return np.array(out)


def test_against_a_closed_chain():
    # a pulse on one lead and a gate on the device, before the reflections
    # from the ends of the closed chain
    onsite, times = [0., 0.7, 0.], np.array([0., 3., 6., 9., 15.])
    volt, gate = (lambda t: 0.8 * np.exp(-(t - 5) ** 2 / 4)), (lambda t: np.array([0., 0.3, 0.1]) * np.sin(t) ** 2)
    exact = closed_chain(onsite, times, -0.3, 0.1, volt, gate)
    for device in (gate, lambda t: sp.diags(gate(t))):
        res = transient(chain(onsite), times, {0: volt}, device, mu=-0.3, temperature=0.1)
        assert np.max(np.abs(exact[:, :2])) > 0.05
        assert np.allclose(res.currents, exact[:, :2], atol=1e-4)
        assert np.allclose(res.density, exact[:, 2:], atol=1e-4)
        # the charge that entered is in the device
        gained = np.sum(res.density - res.density[0], axis=1)
        assert np.allclose(np.sum(res.charge, axis=1), gained, atol=2e-4)


def test_integral_equation_against_steps(monkeypatch):
    # smooth and sudden drives, many output times: the integral equation
    # and the Runge-Kutta steps, chosen by dt or by the size of the kernel
    tr, times = chain([0., 0.7, 0.]), np.linspace(0, 12, 101)
    volts = {0: lambda t: 0.8 * np.exp(-(t - 5) ** 2 / 4), 1: lambda t: 0.3 if t > 4 else 0.}
    gate = lambda t: np.array([[0., 0.2j, 0.], [-0.2j, 0., 0.], [0., 0., 0.]]) * np.sin(t)  # noqa: E731
    exact = transient(tr, times, volts, gate, mu=-0.3, temperature=0.1)
    steps = transient(tr, times, volts, gate, mu=-0.3, temperature=0.1, dt=0.02)
    # few output times take another path than many
    few = transient(tr, times[::25], volts, gate, mu=-0.3, temperature=0.1)
    module = sys.modules['tbkit.transient']
    monkeypatch.setattr(module, '_KERNEL', 0)
    default = transient(tr, times, volts, gate, mu=-0.3, temperature=0.1)
    for name in ('currents', 'charge', 'density'):
        reference = getattr(exact, name)
        assert np.allclose(getattr(steps, name), reference, atol=2e-3)
        assert np.allclose(getattr(default, name), reference, atol=5e-3)
        assert np.allclose(getattr(few, name), reference[::25], atol=1e-6)


def test_long_device():
    # beyond _DENSE sites the stationary states come from the sparse solver:
    # a uniform chain, where only the pulse at its end moves the density
    res = transient(chain(np.zeros(170)), [2.], {0: lambda t: 0.3}, mu=-1.9, n_energies=8)
    short = transient(chain(np.zeros(12)), [2.], {0: lambda t: 0.3}, mu=-1.9, n_energies=8)
    assert np.allclose(res.currents[0, 0], short.currents[0, 0], atol=1e-8)
    assert np.allclose(res.density[0, :6], short.density[0, :6], atol=1e-6)


def test_steady_state():
    # a voltage switched on relaxes to the Landauer current of the biased device
    res = transient(chain([0., 0.7, 0.]), [100.], {0: lambda t: 0.5}, mu=-0.3, batch=50)
    energies = np.linspace(-0.3, 0.2, 201)
    trans = chain([0., 0.7, 0.], 0.5).transmission(energies, 0, 1)
    landauer = np.sum((trans[1:] + trans[:-1]) / 2) * (energies[1] - energies[0]) / (2 * np.pi)
    assert np.allclose(res.currents[0], [landauer, -landauer], atol=1e-5)


def test_nothing_happens_without_a_drive():
    # chemical potentials that differ: the steady current, from the start
    tr = chain([0., 0.7, 0.])
    res = transient(tr, [0., 5.], mu=[0.2, -0.3], dt=0.1, n_energies=30, n_cells=10)
    energies = np.linspace(-0.3, 0.2, 201)
    trans = tr.transmission(energies, 0, 1)
    landauer = np.sum((trans[1:] + trans[:-1]) / 2) * (energies[1] - energies[0]) / (2 * np.pi)
    assert np.allclose(res.currents, [[landauer, -landauer]] * 2, atol=1e-6)
    assert np.allclose(res.charge[1], 5 * res.currents[0])
    assert np.allclose(res.density[0], res.density[1])


def test_empty_leads():
    res = transient(chain([0.]), [1.], {0: lambda t: 1.}, mu=-3.)
    assert np.allclose(res.currents, 0) and np.allclose(res.density, 0)


def test_two_channel_lead():
    # two uncoupled chains in one lead: twice the current of one
    pulse = {0: lambda t: 0.4 * np.exp(-(t - 5) ** 2 / 4)}
    one = transient(chain([0., 0.7]), [4., 8.], pulse, mu=-0.3)
    ham = np.kron(np.diag([0., 0.7]) - np.eye(2, k=1) - np.eye(2, k=-1), np.eye(2))
    tr = Transport(ham)
    tr.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), [0, 1])
    tr.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), [2, 3])
    two = transient(tr, [4., 8.], pulse, mu=-0.3)
    assert np.allclose(two.currents, 2 * one.currents)
    assert np.allclose(two.density, np.repeat(one.density, 2, axis=1))


def test_band_edges():
    # a ladder: two subbands of half-width 2 around -0.5 and 0.5
    edges = _band_edges(np.array([[0., 0.5], [0.5, 0.]]), -np.eye(2))
    assert np.allclose(np.unique(np.round(edges, 8)), [-2.5, -1.5, 1.5, 2.5])


def test_pulse_excitations():
    period = 300.

    def lorentzian(flux, width=5.):
        g, w = 2 * np.pi * width / period, 2 * np.pi / period
        return lambda t: flux * w * np.sinh(g) / (np.cosh(g) - np.cos(w * t))

    # integer Lorentzians: electrons only (holes for the other sign)
    for flux in (1, 2):
        assert np.allclose(pulse_excitations(lorentzian(flux), period), (flux, 0))
    assert np.allclose(pulse_excitations(lorentzian(-1), period), (0, 1))
    electrons, holes = pulse_excitations(lorentzian(0.5), period)
    assert holes > 0.05 and np.isclose(electrons - holes, 0.5, rtol=1e-6)
    # a sine without mean: Bessel functions
    from scipy.special import jv
    w = 2 * np.pi / period
    electrons, holes = pulse_excitations(lambda t: 1.3 * w * np.cos(w * t), period)
    m = np.arange(1, 30)
    assert np.allclose([electrons, holes], np.sum(m * jv(m, 1.3) ** 2))


def test_errors():
    tr = chain([0., 0.])
    with pytest.raises(TypeError):
        transient('tr', [1.])
    with pytest.raises(ValueError, match='no lead'):
        transient(Transport(np.eye(2)), [1.])
    lossy = Transport(np.diag([0., -1j]))
    lossy.add_lead(H0, V, V, [0])
    with pytest.raises(ValueError, match='Hermitian'):
        transient(lossy, [1.])
    for times in ([], [-1.], [1., 1.], [[1.]], [np.inf]):
        with pytest.raises(ValueError, match='times'):
            transient(tr, times)
    for voltages in ([1], {0: 1.}):
        with pytest.raises(TypeError, match='voltages'):
            transient(tr, [1.], voltages)
    with pytest.raises(ValueError, match='No lead'):
        transient(tr, [1.], {2: np.sin})
    for value in (np.nan, 1j, [1.]):
        with pytest.raises(ValueError, match='voltage'):
            transient(tr, [1.], {0: lambda t, value=value: value})
    for value in (np.zeros(3), np.array([[0., 1.], [0., 0.]]), np.array([np.nan, 0.])):
        with pytest.raises(ValueError, match='onsite'):
            transient(tr, [1.], device=lambda t, value=value: value)
    with pytest.raises(ValueError, match='mu'):
        transient(tr, [1.], mu=[0., 0., 0.])
