r"""
Shirley's Floquet Hamiltonian: a Driven Two-Level System
========================================================

J. H. Shirley (Phys. Rev. 138, B979 (1965)) replaced a Hamiltonian periodic in
time by a larger one that does not depend on time. Every state is copied once
per number *n* of photons, and the harmonics of the drive become hoppings
between the copies: the time-dependent problem turns into a tight-binding
chain along *n*, tilted by the photon energy :math:`\omega`,

.. math::

    \mathcal{H}_{nn'} = H_{n-n'} + n\omega\,\delta_{nn'}\, .

Its eigenvalues are the quasienergies. Shirley's example was two levels
:math:`\omega_0` apart in an oscillating field,

.. math::

    H(t) = \frac{\omega_0}{2}\sigma_z + 2b\cos(\omega t)\,\sigma_x\, ,

which has no simple exact solution. His Hamiltonian gives its multiphoton
resonances and the shift found by Bloch and Siegert (Phys. Rev. 57, 522
(1940)). The same :math:`H(t)`, with :math:`\sigma_x` and :math:`\sigma_z`
exchanged, is a particle hopping between two sites whose energies oscillate.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.floquet import evolution_operator, harmonics, quasienergies, sambe_hamiltonian

SX = np.array([[0., 1.], [1., 0.]])
SZ = np.diag([1., -1.])
omega = 1.
period = 2 * np.pi / omega


def two_level(w0, b):
    '''H(t) of two levels w0 apart in the field 2 b cos(omega t).'''
    return lambda t: 0.5 * w0 * SZ + 2 * b * np.cos(omega * t) * SX


# %%
# Truncating the photon number
# ----------------------------
# The infinite matrix is cut at :math:`|n| \le n_{max}`. The two eigenvalues of
# the central zone converge to the quasienergies of the one-period evolution
# operator, which does not use photons at all, down to the error of its time
# steps (3e-8).


def central(w0, b, n_max):
    '''The two quasienergies of the central Floquet zone, from Shirley's matrix.'''
    en = np.linalg.eigvalsh(sambe_hamiltonian(harmonics(two_level(w0, b), period, 1), omega, n_max))
    return en[2 * n_max:2 * n_max + 2]


reference = quasienergies(two_level(0.7, 0.4), period, n_steps=4000)
cutoffs = list(range(1, 9))
errors = np.array([np.abs(central(0.7, 0.4, n) - reference).max() for n in cutoffs])
for n, err in zip(cutoffs, errors):
    print('n_max = {}: error {:.1e}'.format(n, err))
assert errors[0] > 1e-3 and errors[-1] < 1e-6

# %%
# Transition probability
# ----------------------
# Start in one level and average the probability of finding the other one over
# time and over the phase of the field. Shirley obtained it from the
# quasienergies :math:`\pm q` alone,
#
# .. math::
#
#     \bar P = \frac12\left[1 - 4\left(\frac{\partial q}{\partial\omega_0}\right)^2\right] ,
#
# so a resonance, :math:`\bar P = 1/2`, is an extremum of *q*. The derivative is
# the average of :math:`\sigma_z/2` in the eigenvector.


def probability(w0, b, n_max=12):
    '''Shirley's time-averaged transition probability.'''
    ham = sambe_hamiltonian(harmonics(two_level(w0, b), period, 1), omega, n_max)
    vec = np.linalg.eigh(ham)[1][:, 2 * n_max]
    slope = 0.5 * (np.abs(vec) ** 2 @ np.tile([1., -1.], 2 * n_max + 1))
    return 0.5 * (1 - 4 * slope ** 2)


def measured(w0, b, n_steps=64, n_periods=600):
    '''The same average, by following the state in time from every phase.'''
    ham, dt = two_level(w0, b), period / n_steps
    steps = np.array([evolution_operator(lambda t, s=s: ham(t + s * dt), dt, 4) for s in range(n_steps)])
    psi = np.tile([1. + 0j, 0.], (n_steps, 1))
    total = 0.
    for m in range(n_steps * n_periods):
        psi = np.einsum('sij,sj->si', np.roll(steps, -m, axis=0), psi)
        total += np.mean(np.abs(psi[:, 1]) ** 2)
    return total / (n_steps * n_periods)


b = 0.4
checks = np.array([0.4, 0.84, 1.6, 2.6])
direct = np.array([measured(w0, b) for w0 in checks])
for w0, p in zip(checks, direct):
    print('w0 = {}: P = {:.4f} in time, {:.4f} from the quasienergies'.format(w0, p, probability(w0, b)))
    assert np.isclose(p, probability(w0, b), rtol=1e-6, atol=5e-3)

# %%
# Resonances
# ----------
# In a weak field the levels absorb one photon at :math:`\omega_0 = \omega`, and
# three at :math:`\omega_0 = 3\omega`. There is no resonance at
# :math:`2\omega`: each photon flips the level. A stronger field moves the
# one-photon resonance to :math:`\omega_0 \approx \omega - b^2/\omega`, the
# Bloch-Siegert shift, which the rotating-wave approximation misses.
splittings = np.linspace(0.02, 3.6, 1433)
curves = {b: np.array([probability(w0, b) for w0 in splittings]) for b in (0.1, 0.25, 0.4)}

near_two = np.abs(splittings - 2) < 0.2
assert curves[0.1][near_two].max() < 0.05
near_three = np.abs(splittings - 3) < 0.4
assert curves[0.4][near_three].max() > 0.49

strengths = np.linspace(0.05, 0.25, 9)
shifts = []
for strength in strengths:
    grid = np.linspace(0.9, 1.01, 2201)
    shifts.append(omega - grid[np.argmax([probability(w0, strength, 6) for w0 in grid])])
shifts = np.array(shifts)
print('shift / (b^2 / omega):', np.round(shifts * omega / strengths ** 2, 3))
ratio = shifts * omega / strengths ** 2
assert np.isclose(ratio[0], 1, rtol=1e-6, atol=0.01)  # the leading order in b
assert np.allclose(ratio, 1, rtol=1e-6, atol=0.1)  # higher orders, still small at b = omega / 4

# %%
# Figure
# ------
# Left: the transition probability (lines), with the averages in time (dots).
# Middle: the Bloch-Siegert shift. Right: the error of the truncation.
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True,
                                    width_ratios=(1.6, 1, 1))
for (strength, curve), color in zip(curves.items(), ('#9ecae1', '#4292c6', '#08519c')):
    ax1.plot(splittings, curve, color=color, label=r'$b = {}\,\omega$'.format(strength))
ax1.plot(checks, direct, 'o', color='#08519c', ms=5)
ax1.set(xlabel=r'$\omega_0/\omega$', ylabel=r'$\bar P$', title='One- and three-photon resonances')
ax1.legend(frameon=False)
ax2.plot(strengths, shifts, 'o', color='#08519c', label="Shirley's matrix")
ax2.plot(strengths, strengths ** 2 / omega, 'k--', lw=1, label=r'$b^2/\omega$')
ax2.set(xlabel=r'$b/\omega$', ylabel=r'$(\omega - \omega_0^{res})/\omega$', title='Bloch-Siegert shift')
ax2.legend(frameon=False)
ax3.semilogy(cutoffs, errors, 'o-', color='#08519c')
ax3.set(xlabel=r'$n_{max}$', ylabel='error of the quasienergies', title='Truncated photon number')
plt.show()
