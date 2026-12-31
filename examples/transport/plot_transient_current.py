r"""
Transient Current: the Ringing of a Resonant Level
==================================================

A quantum dot with one level :math:`\epsilon_0` sits between two leads, and a
voltage is switched on at :math:`t = 0`. The Landauer formula gives the
current after a long time. Before that the current *rings*, as Wingreen, Jauho
and Meir predicted for a double barrier (Phys. Rev. B 48, 8487 (1993)): it
oscillates at the angular frequency :math:`|\mu + V - \epsilon_0|`, the
distance of the raised Fermi level from the resonance, and the oscillations
die out within the lifetime of the level.

:func:`tbkit.transient.transient` evolves the scattering states of the device
in time, with its semi-infinite leads.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

from tbkit.transient import transient
from tbkit.transport import Transport

# %%
# The device
# ----------
# One site at :math:`\epsilon_0 = 0`, coupled by a hopping :math:`t_c` to two
# chains of hopping -1. At the centre of the band the self-energy of each
# chain is :math:`-it_c^2`: the resonance has the full width
# :math:`\Gamma = 4t_c^2`, and an amplitude on the site decays as
# :math:`e^{-\Gamma t/2}`.
t_c = 0.3


def dot(shift=0.):
    tr = Transport(np.zeros((1, 1)))
    for onsite in (shift, 0.):
        tr.add_lead(np.array([[onsite]]), -np.ones((1, 1)), -t_c * np.ones((1, 1)), [0])
    return tr


# %%
# Switching on the voltage
# ------------------------
# The Fermi level is at the resonance, :math:`\mu = \epsilon_0`, and the
# voltage raises the left lead by *V*. The current overshoots, rings with
# the period :math:`2\pi/V`, and settles at the Landauer current of the
# biased device, the integral of its transmission between the two
# chemical potentials.
gamma = 4 * t_c ** 2
times = np.linspace(0, 60, 601)
biases = (0.6, 0.9, 1.2)
runs = {}
for bias in biases:
    res = transient(dot(), times, voltages={0: lambda t, bias=bias: bias})
    current = res.currents[:, 0]
    energies = np.linspace(0, bias, 401)
    landauer = trapezoid(dot(bias).transmission(energies, 0, 1), energies) / (2 * np.pi)
    peaks = 1 + np.flatnonzero((current[1:-1] > current[:-2]) & (current[1:-1] > current[2:]))
    period = np.mean(np.diff(times[peaks[:4]]))
    runs[bias] = current, landauer
    print('V = {}: overshoot {:.2f} x Landauer, period {:.2f} (2 pi / V = {:.2f}), '
          'final current {:.5f} (Landauer {:.5f})'.format(
              bias, current.max() / landauer, period, 2 * np.pi / bias, current[-1], landauer))
    assert current.max() > 2 * landauer
    assert np.isclose(period * bias / (2 * np.pi), 1, rtol=1e-6, atol=0.1)
    assert np.allclose(res.currents[-1], [landauer, -landauer], atol=1e-5)

# %%
# Figure
# ------
# Left: the current from the left lead, and its Landauer value (dotted).
# Right: the distance to that value in units of the decay
# :math:`e^{-\Gamma t/2}`, against :math:`Vt/2\pi`: the curves oscillate
# together, once per unit.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for (bias, (current, landauer)), color in zip(runs.items(), ('#9ecae1', '#4292c6', '#08519c')):
    ax1.plot(times, current, color=color, label='V = {}'.format(bias))
    ax1.axhline(landauer, color=color, lw=0.8, ls=':')
    keep = times < 25
    ax2.plot(bias * times[keep] / (2 * np.pi),
             ((current - landauer) * np.exp(gamma * times / 2))[keep], color=color)
ax1.set(xlabel=r'time ($\hbar/t$)', ylabel='current from the left lead', xlim=(0, 40),
        title='A voltage switched on at t = 0')
ax1.legend(frameon=False)
ax2.set(xlabel=r'$Vt/2\pi$', ylabel=r'$(I - I_\infty)\,e^{\Gamma t/2}$', title='Ringing', xlim=(0, 4))
plt.show()
