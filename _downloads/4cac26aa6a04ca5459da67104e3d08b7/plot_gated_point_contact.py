'''
Self-Consistent Split Gate
==========================

Two metal fingers above a two-dimensional electron gas repel the electrons
below them and leave a narrow channel, whose conductance falls by steps of
:math:`2e^2/h` as the gate voltage closes it. The potential of the gates is
not the potential of the electrons: the gas moves its own charge, and screens
the gates. *hartree_poisson* solves both together, the Poisson equation on a
three-dimensional grid holding the gates, and the density of the open system,

.. math::

    V_i = V^{ext}_i + \\sum_jU_{ij}(n_j - n^0_j)\\, .

The bare potential of the gates overestimates the barrier: with the screened
one the contact pinches off at a stronger gate voltage.
'''

###############################################################################
# Device and gates
# ----------------
# A wire of 9 x 21 sites with two leads, in the plane *z* = 3 of the grid. The
# fingers lie two spacings above, and a grounded gate at the bottom.
import matplotlib.pyplot as plt
import numpy as np

from tbkit import Poisson, System, Transport, hartree_poisson
from tbkit.lattices import square

width, length = 9, 21
sys = System(square())
sys.lat.get_lattice(length, width)
sys.set_hopping([{'n': 1, 't': -1.}])
coor = sys.lat.coor
onsite = 2.8                                 # Fermi energy of 1.2 above the band bottom
sys.get_ham()
ham = sys.ham.toarray() + onsite * np.eye(sys.lat.sites)
x, y = np.rint(coor['x']).astype(int), np.rint(coor['y']).astype(int)

h_lead = onsite * np.eye(width) - np.eye(width, k=1) - np.eye(width, k=-1)


def device(potential):
    tr = Transport(ham + np.diag(potential))
    for column in (0, length - 1):
        sites = np.flatnonzero(x == column)
        tr.add_lead(h_lead, -np.eye(width), -np.eye(width), sites=[int(s) for s in sites[np.argsort(y[sites])]])
    return tr


tr = device(np.zeros(len(x)))

shape = (length, width, 6)
gx, gy, gz = np.indices(shape)
fingers = (gz == 5) & (np.abs(gx - length // 2) <= 2) & (np.abs(gy - width // 2) >= 2)
pois = Poisson(shape, {'split': fingers, 'back': gz == 0}, e2=6.)
pos = np.column_stack([x, y, np.full(len(x), 3)])
coulomb = pois.coulomb(pos)
lever = pois.gate_potential(pos, {'split': 1.})

###############################################################################
# Gate sweep
# ----------
# The positive background neutralizes the gas without the gates.
T = 0.02
background = hartree_poisson(tr, 0 * coulomb, temperature=T, degeneracy=2.).density
volts = np.linspace(0., 8., 14)
g_bare, g_scf, start = [], [], None
for v in volts:
    res = hartree_poisson(tr, coulomb, external=v * lever, background=background, temperature=T,
                          degeneracy=2., potential=start)
    start = res.potential
    g_scf.append(res.transport.transmission(0.)[0])
    g_bare.append(device(v * lever).transmission(0.)[0])
g_bare, g_scf = np.array(g_bare), np.array(g_scf)

assert np.all(g_scf[1:] >= g_bare[1:] - 1e-9)                    # screening keeps the contact open
assert np.all(np.diff(g_scf) < 0) and g_bare[-1] < 1e-3

# the electrons repelled by the fingers screen their potential, and the charge
# of the gates balances that of the gas
screened, bare = res.potential, volts[-1] * lever
centre = (x == length // 2) & (y == width // 2)
assert screened[centre] < 0.8 * bare[centre]
charge = res.density - background
total = pois.potential({'split': volts[-1]}, pos, charge)
assert np.isclose(sum(pois.gate_charge(total).values()), -charge.sum(), rtol=1e-6)

###############################################################################
# Figure
# ------
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
ax0.plot(volts, g_bare, 'o--', color='0.6', label='gate potential alone')
ax0.plot(volts, g_scf, 'ko-', label='Hartree-Poisson')
ax0.set(xlabel='electron energy on the gates', ylabel='$G$ ($2e^2/h$)', title='Closing the contact')
ax0.legend(frameon=False)
grid = np.full((length, width), np.nan)
grid[x, y] = res.density
im = ax1.imshow(grid.T, origin='lower', cmap='magma')
ax1.set(xlabel='$x$', ylabel='$y$', title='Electrons per site')
fig.colorbar(im, ax=ax1, shrink=0.6)
line = np.flatnonzero(y == width // 2)
line = line[np.argsort(x[line])]
ax2.plot(x[line], bare[line], '--', color='0.6', label='gates')
ax2.plot(x[line], screened[line], 'k', label='gates and electrons')
ax2.set(xlabel='$x$ along the axis of the channel', ylabel='$V$', title='Screened barrier')
ax2.legend(frameon=False)
plt.show()
