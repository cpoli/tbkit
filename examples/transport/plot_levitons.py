r"""
Levitons: Voltage Pulses that Create One Electron and No Hole
=============================================================

A voltage pulse on a wire pushes the charge
:math:`\bar n = \frac{1}{2\pi}\int V\,dt` (in units :math:`\hbar = e = 1`)
through each channel. The charge says nothing about the state: in general a
pulse shakes the whole Fermi sea, and creates pairs of electrons and holes
besides the charge it carries. Levitov, with Keeling and Klich (2006),
showed that one shape creates no such pair, a Lorentzian

.. math::

    V(t) = \frac{2w}{(t - t_0)^2 + w^2}

or a sum of such pulses, each of flux :math:`2\pi`. Dubois et al. (2013)
produced these *levitons* in a quantum point contact.

:func:`tbkit.transient.pulse_excitations` counts the electrons and the holes,
and :func:`tbkit.transient.transient` sends a pulse through a device,
in real time.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

from tbkit.transient import pulse_excitations, transient
from tbkit.transport import Transport

# %%
# Counting electrons and holes
# ----------------------------
# Three periodic trains of pulses of the same charge: Lorentzians, a sine
# and Gaussians. Electrons minus holes is the charge :math:`\bar n` whatever
# the shape. Only the Lorentzians reach zero holes, at each integer.
period, width = 200., 10.
omega = 2 * np.pi / period


def lorentzian(flux):
    g = omega * width
    return lambda t: flux * omega * np.sinh(g) / (np.cosh(g) - np.cos(omega * t))


def sine(flux):
    return lambda t: flux * omega * (1 - np.cos(omega * t))


def gaussian(flux):
    return lambda t: flux * np.sqrt(2 * np.pi) / width * np.exp(-(t - period / 2) ** 2 / (2 * width ** 2))


fluxes = np.linspace(0, 3, 61)
shapes = {'Lorentzian': lorentzian, 'sine': sine, 'Gaussian': gaussian}
counts = {name: np.array([pulse_excitations(shape(q), period, 1024) for q in fluxes])
          for name, shape in shapes.items()}
for name, both in counts.items():
    print('{:10s} holes at n = 1, 2, 3:'.format(name), np.round(both[[20, 40, 60], 1], 5))
    assert np.allclose(both[:, 0] - both[:, 1], fluxes, atol=1e-8)
assert np.all(counts['Lorentzian'][[20, 40, 60], 1] < 1e-10)
assert np.all(counts['Lorentzian'][[10, 30, 50], 1] > 0.01)
assert np.all(counts['sine'][[20, 40, 60], 1] > 0.01)
assert np.all(counts['Gaussian'][[20, 40, 60], 1] > 0.01)

# %%
# One leviton through a barrier
# -----------------------------
# The same Lorentzian pulse, alone, on the left lead of a chain with a
# barrier on one site. Of the one electron that the pulse sends, a charge
# close to the transmission *T* at the Fermi level arrives in the right lead
# on average, and the rest goes back. The pulse is slow compared to the
# hopping time, so that the current should follow the Landauer current of the
# device under the voltage of each instant. That one includes the weak
# reflection at the contact, where the voltage drops.
t0, w = 70., 8.
times = np.linspace(0, 170, 171)


def leviton(t):
    return 2 * w / ((t - t0) ** 2 + w ** 2)


def chain(barrier, bias=0., n=11):
    tr = Transport(np.diag(np.where(np.arange(n) == n // 2, barrier, 0.))
                   - np.eye(n, k=1) - np.eye(n, k=-1))
    for site, onsite in ((0, bias), (n - 1, 0.)):
        tr.add_lead(np.array([[onsite]]), -np.ones((1, 1)), -np.ones((1, 1)), [site])
    return tr


def landauer(barrier, bias):
    energies = np.linspace(1e-6, bias, 21)
    return trapezoid(chain(barrier, bias).transmission(energies, 0, 1), energies) / (2 * np.pi)


runs = {}
sent = (np.arctan((times[-1] - t0) / w) + np.arctan(t0 / w)) / np.pi
grid = np.linspace(1e-3, 2 / w, 12)
for barrier in (0., 1., 2.):
    tr = chain(barrier)
    res = transient(tr, times, voltages={0: leviton})
    trans = tr.transmission(1e-6, 0, 1)[0]
    static = trapezoid(np.interp(leviton(times), grid, [landauer(barrier, bias) for bias in grid]), times)
    runs[barrier] = trans, res
    print('T = {:.3f}: charge transmitted {:.4f}, T x (charge sent) {:.4f}, '
          'quasi-static {:.4f}'.format(trans, -res.charge[-1, 1], trans * sent, static))
    assert np.isclose(-res.charge[-1, 1], static, rtol=1e-6, atol=0.005)
    assert np.isclose(-res.charge[-1, 1], trans * sent, rtol=1e-6, atol=0.03)
    # what entered the device and did not leave is in the device
    gained = np.sum(res.density - res.density[0], axis=1)
    assert np.allclose(np.sum(res.charge, axis=1), gained, atol=1e-3)

# %%
# Figure
# ------
# Left: holes per pulse. Middle: current arriving in the right lead. Right:
# its integral, the charge.
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
for (name, both), color in zip(counts.items(), ('#08519c', '#d95f02', '#1b9e77')):
    ax1.plot(fluxes, both[:, 1], color=color, label=name)
ax1.set(xlabel=r'charge of the pulse $\bar n$', ylabel='holes per pulse', title='Holes created')
ax1.set_ylim(top=0.21)
ax1.legend(frameon=False, ncol=3, fontsize=7, loc='upper center')
for (trans, res), color in zip(runs.values(), ('#08519c', '#4292c6', '#9ecae1')):
    ax2.plot(times, -res.currents[:, 1], color=color, label='T = {:.2f}'.format(trans))
    ax3.plot(times, -res.charge[:, 1], color=color)
    ax3.axhline(trans, color=color, lw=0.8, ls=':')
ax2.plot(times, leviton(times) / (2 * np.pi), 'k--', lw=0.8, label=r'$V(t)/2\pi$')
ax2.set(xlabel=r'time ($\hbar/t$)', ylabel='current', title='One leviton through a barrier')
ax2.legend(frameon=False)
ax3.set(xlabel=r'time ($\hbar/t$)', ylabel='transmitted charge', title='Transmitted charge')
plt.show()
