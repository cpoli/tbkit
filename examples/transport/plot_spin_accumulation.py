r"""
Spin Accumulation at the Edges of a Current-Carrying Strip
==============================================================

The spin Hall effect sends opposite spins to opposite edges of a conductor.
Kato and coworkers saw it in 2004 as a spin polarization, normal to the
film, with opposite signs at the two edges of a semiconductor channel. In a
ballistic strip with Rashba coupling between two normal leads, Nikolić and
coworkers (2005) found the same pattern from the scattering states.

This example computes the density of :math:`s_z` that an unpolarized
current carries through such a strip
(:meth:`~tbkit.transport.Transport.density`) and the spin currents that
bring it there (:meth:`~tbkit.transport.Transport.current`).
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import lattices
from tbkit.kspace import PAULI, ribbon
from tbkit.transport import Transport, lead_from_kspace

width, length, alpha, energy = 16, 40, 0.1, -2.5


def strip(rashba):
    return ribbon(lattices.square(), [
        {'i': 0, 'j': 0, 'R': (1, 0), 't': -np.eye(2) - 1j * rashba * PAULI['y']},
        {'i': 0, 'j': 0, 'R': (0, 1), 't': -np.eye(2) + 1j * rashba * PAULI['x']},
    ], width=width, direction=1, spin=True)


# %%
# The device: Rashba coupling in the strip, none in the leads
# ---------------------------------------------------------------

device = Transport(strip(alpha).finite_ham(length, sparse=True))
for direction, cell in ((-1, 0), (1, length - 1)):
    h0, v = lead_from_kspace(strip(0.), direction)
    device.add_lead(h0, v, -np.eye(2 * width), list(range(2 * width * cell, 2 * width * (cell + 1))))
positions = np.array([(x, y) for x in range(length) for y in range(width)], dtype='f8')

s_z = PAULI['z'] / 2
from_left, from_right, both = (device.density(energy, lead, s_z).reshape(length, width)
                               for lead in (0, 1, None))
print('largest s_z density: {:.4f} (from the left lead), {:.1e} (both leads)'.format(
    np.abs(from_left).max(), np.abs(both).max()))
# in equilibrium time reversal forbids any polarization
assert np.allclose(both, 0., atol=1e-9 * np.abs(from_left).max() + 1e-12)
# opposite at the two edges, and reversed with the current
assert np.allclose(from_left, -from_left[:, ::-1], atol=1e-10)
assert np.allclose(from_left, -from_right, atol=1e-10)

profile = from_left[length // 4:3 * length // 4].mean(axis=0)
edge = profile[:width // 2].sum()
print('net s_z of the lower and upper halves: {:+.4f}, {:+.4f} per unit length and energy'.format(
    edge, profile[width // 2:].sum()))
assert abs(edge) > 0.005

# %%
# The spin current
# --------------------
# Reversing the coupling reverses the accumulation, and without it there is
# none. The current of :math:`s_z` across the strip is not conserved, because
# the Rashba field turns the spins: its divergence is the torque
# (:meth:`~tbkit.transport.Transport.source`).

j_z = device.current(energy, 0, s_z)
torque = device.source(energy, 0, s_z)
inside = slice(width, width * (length - 1))  # the sites that no lead touches
assert np.allclose(j_z.sum(axis=1)[inside], torque[inside], atol=1e-10)
assert np.abs(torque[inside]).max() > 1e-3
charge = device.current(energy, 0, np.eye(2))
assert np.allclose(charge.sum(axis=1)[inside], 0, atol=1e-10)
transverse = device.current(energy, 0, s_z, positions=positions)[:, 1].reshape(length, width)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={'width_ratios': [2.4, 1]})
vmax = np.abs(from_left).max()
im = axes[0].imshow(from_left.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
axes[0].set_xlabel('$x$ (current to the right)')
axes[0].set_ylabel('$y$')
axes[0].set_title(r'Density of $s_z$ carried by the current')
fig.colorbar(im, ax=axes[0], label=r'$s_z$ per site and energy ($\hbar/t$)', shrink=0.8)
axes[1].plot(np.arange(width), profile, 'o-', label=r'density of $s_z$')
axes[1].plot(np.arange(width), transverse[length // 4:3 * length // 4].mean(axis=0), 's--',
             label=r'transverse current of $s_z$')
axes[1].axhline(0, color='0.7', lw=0.8)
axes[1].set_xlabel('$y$')
axes[1].set_title('Averaged along the strip')
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
