r"""
Klein tunnelling in graphene
============================

A potential barrier higher than the energy of an electron reflects it, all
but an exponentially small part. In 1929 Klein found that a relativistic
electron goes through: under the barrier it turns into a hole. In 2006
Katsnelson, Novoselov and Geim showed that the electrons of graphene, which
are massless Dirac fermions, do the same at energies of a fraction of an
electronvolt, and that at normal incidence the barrier is perfectly
transparent, whatever its height and width.

The reason is the pseudospin, the relative phase of the two sublattices. It
is tied to the direction of motion, and a potential that is smooth on the
scale of the lattice barely flips it, so an electron arriving head-on has no
state to be reflected into. At an energy :math:`E` and for a barrier of
height :math:`V` and width :math:`D`, matching the Dirac waves at the two
edges gives

.. math::

    T = \left[\cos^2 q_xD + \sin^2 q_xD\,
    \frac{\left(1 - \sin\phi\,\sin\theta\right)^2}{\cos^2\phi\,\cos^2\theta}\right]^{-1} ,\qquad
    \sin\phi = \frac{\hbar vk_y}{E}\, ,\quad \sin\theta = \frac{\hbar vk_y}{E - V}\, ,

with :math:`\hbar vq_x = \sqrt{(E - V)^2 - (\hbar vk_y)^2}`. This example
computes the transmission of the lattice and compares it with this formula.
"""
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from tbkit.transport import Transport

# %%
# One chain for every angle
# -------------------------
# The barrier depends on :math:`x` only, so the transverse wave vector
# :math:`k` is conserved. With :math:`x` along the armchair direction, each
# :math:`k` leaves a chain whose bonds alternate between :math:`t` (the bond
# along :math:`x`) and :math:`2t\cos(\sqrt3k/2)` (the two slanted bonds), for
# a bond length of 1. The Dirac point sits at :math:`k = 4\pi/3\sqrt3`, where
# the two are equal in magnitude. :math:`k_y` is measured from it.

t = -1.
v = 1.5 * abs(t)            # hbar times the Dirac velocity
K = 4 * np.pi / (3 * np.sqrt(3))
cell = 1.5                  # length along x of one (a, b) cell


def transmission(ky, energy, potential):
    '''Transmission through the onsite *potential* (one value per site), graphene leads.'''
    potential = np.asarray(potential, dtype=float)
    slanted = 2 * t * np.cos(np.sqrt(3) * (K + ky) / 2)
    bonds = np.where(np.arange(len(potential) - 1) % 2 == 0, t, slanted)
    device = Transport(sp.diags([bonds, potential, bonds], [-1, 0, 1]))
    left = [[potential[0], t], [t, potential[0]]]
    right = [[potential[-1], t], [t, potential[-1]]]
    to_left, to_right = np.array([[0., slanted], [0., 0.]]), np.array([[0., 0.], [slanted, 0.]])
    device.add_lead(left, to_left, to_left, [0, 1])
    device.add_lead(right, to_right, to_right, [len(potential) - 2, len(potential) - 1])
    return device.transmission(energy)[0]


def positions(n_cells):
    '''The position along x of every atom of *n_cells* cells.'''
    return (cell * np.arange(n_cells)[:, None] + [0., 1.]).ravel()


def barrier(height, n_cells, pad=12, edge=2.):
    '''A barrier of *n_cells* cells, whose edges rise over a few bonds.'''
    x = positions(n_cells + 2 * pad)
    left, right = pad * cell, (pad + n_cells) * cell
    return height * (np.tanh((x - left) / edge) - np.tanh((x - right) / edge)) / 2


def dirac(ky, energy, height, width):
    '''The transmission of a massless Dirac electron.'''
    q = np.sqrt(((energy - height) / v) ** 2 - ky ** 2 + 0j)
    kx = np.sqrt((energy / v) ** 2 - ky ** 2)
    mismatch = (energy * (energy - height) / v ** 2 - ky ** 2) / (kx * q)
    return 1 / (np.cos(q * width) ** 2 + np.sin(q * width) ** 2 * mismatch ** 2).real


# %%
# A transparent barrier
# ---------------------
# At normal incidence the barrier lets everything through, at any height. Its
# edges rise over a few bonds; the few parts in ten thousand that are still reflected
# come from the lattice, where the two atoms of a cell do not sit at exactly
# the same potential. For comparison, the same barrier in front of an ordinary electron (one orbital
# per site, a parabolic band) with the same energy above the bottom of its
# band: the transmission dies exponentially with the height.

energy, n_cells = 0.03, 80
heights = np.linspace(0., 0.15, 61)
klein = np.array([transmission(0., energy, barrier(V, n_cells)) for V in heights])


def ordinary(height, width=20):
    '''A parabolic band: a chain of hopping -1, energies measured from its bottom.'''
    onsite = 2 + np.concatenate([np.zeros(4), np.full(width, height), np.zeros(4)])
    chain = Transport(sp.diags([-np.ones(len(onsite) - 1), onsite, -np.ones(len(onsite) - 1)], [-1, 0, 1]))
    for site in (0, len(onsite) - 1):
        chain.add_lead([[2.]], [[-1.]], [[-1.]], [site])
    return chain.transmission(energy)[0]


parabolic = np.array([ordinary(V) for V in heights])
print('normal incidence, V = 5 E: graphene T = {:.5f}, ordinary electron T = {:.1e}'.format(
    klein[-1], parabolic[-1]))
print('lowest T of graphene over all heights: {:.4f}'.format(klein.min()))
assert klein.min() > 0.999
assert parabolic[-1] < 1e-4

# %%
# The other angles
# ----------------
# Away from normal incidence the barrier reflects, except at the resonances
# :math:`q_xD = n\pi`. The lattice follows the Dirac formula.

angles = np.radians(np.linspace(-80, 80, 161))
polar = {}
for V in (0.09, 0.13):
    ky = energy / v * np.sin(angles)
    lattice_T = np.array([transmission(k, energy, barrier(V, n_cells)) for k in ky])
    dirac_T = dirac(ky, energy, V, n_cells * cell)
    polar[V] = lattice_T, dirac_T
    print('V = {:.2f}: mean |T - Dirac| = {:.3f}, lowest T = {:.2f}'.format(
        V, np.abs(lattice_T - dirac_T).mean(), lattice_T.min()))
    assert np.abs(lattice_T - dirac_T).mean() < 0.05
    assert lattice_T.min() < 0.3 and lattice_T[80] > 0.999

# %%
# A smooth junction filters the angles
# ------------------------------------
# A real junction between electrons and holes changes over some distance.
# Where :math:`E - V(x)` is smaller than :math:`\hbar vk_y` there is no state,
# and the electron has to tunnel. Cheianov and Fal'ko (2006) found, for a
# potential of slope :math:`F`,
#
# .. math::
#
#     T = e^{-\pi\hbar vk_y^2/F}\, ,
#
# so a smooth junction only passes a narrow beam around the normal.

u, ramp = 0.15, 200         # the potential goes from -u to u over 200 cells
x = positions(ramp + 8) - 4 * cell
slope = 2 * u / (ramp * cell)
smooth = np.clip(slope * x - u, -u, u)
ky = np.linspace(-0.6, 0.6, 81) * u / v
junction = np.array([transmission(k, 0., smooth) for k in ky])
cheianov = np.exp(-np.pi * v * ky ** 2 / slope)
print('smooth junction: largest deviation from the formula {:.3f}'.format(np.abs(junction - cheianov).max()))
assert np.allclose(junction, cheianov, rtol=1e-6, atol=0.03)

fig = plt.figure(figsize=(12, 4), layout='constrained')
ax = fig.add_subplot(131)
ax.plot(heights / energy, klein, 'b', label='graphene')
ax.plot(heights / energy, parabolic, 'k--', label='ordinary electron')
ax.set_xlabel('barrier height $V/E$')
ax.set_ylabel('transmission')
ax.set_title('Normal incidence')
ax.legend()
ax = fig.add_subplot(132, projection='polar')
for (V, (lattice_T, dirac_T)), color in zip(polar.items(), 'br'):
    ax.plot(angles, lattice_T, color, label='V = {:.1f} E'.format(V / energy))
    ax.plot(angles, dirac_T, 'k:', lw=1)
ax.set_thetamin(-90)
ax.set_thetamax(90)
ax.set_title('Every angle (dots: Dirac)')
ax.legend(loc='upper left', bbox_to_anchor=(-0.25, 1.), fontsize=8)
ax = fig.add_subplot(133)
ax.plot(np.degrees(np.arcsin(ky * v / u)), junction, 'b', label='lattice')
ax.plot(np.degrees(np.arcsin(ky * v / u)), cheianov, 'k:', label="Cheianov-Fal'ko")
ax.set_xlabel('angle of incidence (degrees)')
ax.set_ylabel('transmission')
ax.set_title('Smooth junction')
ax.legend()
plt.show()
