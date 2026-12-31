r"""
Spin-Transfer Torque in a Magnetic Trilayer
===============================================

A current that crosses a magnetic layer comes out polarized. Slonczewski
(1996) pointed out the consequence for a second layer, magnetized in another
direction: the electrons turn their spin to follow it, and by conservation of
angular momentum they exert a torque on its magnetization, strong enough in a
thin film to switch it.

This example takes a chain with two magnetic layers, a fixed one at an angle
:math:`\theta` and a free one along :math:`z`, and computes the torque on
the free layer from the scattering states in two ways: as the rate at which
its exchange field turns the spins
(:meth:`~tbkit.transport.Transport.source`), and as the spin current that
goes in and does not come out (:meth:`~tbkit.transport.Transport.current`).
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit.kspace import PAULI
from tbkit.transport import Transport

n_fixed, n_spacer, n_free, exchange, energy = 6, 5, 4, 0.8, -1.
n_sites = n_fixed + n_spacer + n_free + 4  # two normal sites at each end
fixed = np.arange(2, 2 + n_fixed)
free = np.arange(2 + n_fixed + n_spacer, 2 + n_fixed + n_spacer + n_free)


def trilayer(theta):
    '''Normal leads, a layer along (sin theta, 0, cos theta), a spacer, a layer along z.'''
    ham = np.kron(-np.eye(n_sites, k=1) - np.eye(n_sites, k=-1), np.eye(2)).astype(complex)
    for i in fixed:
        ham[2 * i:2 * i + 2, 2 * i:2 * i + 2] = -exchange * (np.sin(theta) * PAULI['x'] + np.cos(theta) * PAULI['z'])
    for i in free:
        ham[2 * i:2 * i + 2, 2 * i:2 * i + 2] = -exchange * PAULI['z']
    device = Transport(ham)
    for sites in ([0, 1], [2 * n_sites - 2, 2 * n_sites - 1]):
        device.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), sites)
    return device


def torque(device, lead):
    '''Torque on the free layer: minus what its exchange field gives to the electrons.'''
    return -np.array([device.source(energy, lead, PAULI[a] / 2)[free].sum() for a in 'xyz'])


# %%
# The torque is the absorbed spin current
# -------------------------------------------

device = trilayer(np.pi / 3)
tau = torque(device, 0)
absorbed = []
for a in 'xyz':
    j = device.current(energy, 0, PAULI[a] / 2)
    absorbed.append(j[free[0] - 1, free[0]] - j[free[-1], free[-1] + 1])
print('torque at 60 degrees:', tau.round(5), ' absorbed spin current:', np.round(absorbed, 5))
assert np.allclose(tau, absorbed, atol=1e-10)
assert np.isclose(tau[2], 0., atol=1e-10)  # the exchange along z cannot change s_z

# %%
# Dependence on the angle
# ---------------------------
# The torque has a component in the plane of the two magnetizations
# (:math:`x`, Slonczewski's, which drives the switching) and one normal to it
# (:math:`y`, like an exchange field). Both vanish when the layers are
# parallel or antiparallel. In equilibrium, with both leads at the same
# potential, only the second is left: it is the exchange coupling between
# the layers, and the first appears only with a current.

theta = np.linspace(0, np.pi, 31)
devices = [trilayer(t) for t in theta]
bias = np.array([torque(d, 0) for d in devices])
equilibrium = np.array([torque(d, None) for d in devices])
transmission = np.array([d.transmission(energy)[0] for d in devices])
assert np.allclose(bias[[0, -1]], 0, atol=1e-10)
assert np.all(np.abs(bias[5:-5, 0]) > 1e-3)
assert np.allclose(equilibrium[:, 0], 0, atol=1e-10) and np.abs(equilibrium[:, 1]).max() > 1e-3

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(theta / np.pi, 2 * np.pi * bias[:, 0], 'o-', ms=4, label=r'in the plane')
axes[0].plot(theta / np.pi, 2 * np.pi * bias[:, 1], 's-', ms=4, label=r'normal to it')
axes[0].plot(theta / np.pi, 2 * np.pi * equilibrium[:, 0], 'k:', label='in the plane, no current')
axes[0].set_xlabel(r'$\theta/\pi$')
axes[0].set_ylabel(r'torque per energy ($\hbar$)')
axes[0].set_title('Torque on the free layer')
axes[0].legend()
axes[1].plot(theta / np.pi, transmission, 'o-', ms=4)
axes[1].set_xlabel(r'$\theta/\pi$')
axes[1].set_ylabel(r'conductance ($e^2/h$)')
axes[1].set_title('Conductance of the trilayer')
fig.tight_layout()
plt.show()
