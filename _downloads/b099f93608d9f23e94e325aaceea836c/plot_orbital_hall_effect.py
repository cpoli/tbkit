r"""
The Orbital Hall Effect
===========================

Electrons can carry orbital angular momentum across an electric field, as
they carry spin in the spin Hall effect. Bernevig, Hughes and Zhang (2005)
predicted this orbital current in silicon, and Go and coworkers (2018)
showed that it needs neither spin-orbit coupling nor an orbital moment in
equilibrium: it is enough that the orbital character of the bands changes
with the wave vector. Spin-orbit coupling then turns a part of it into
a spin current.

This example uses the :math:`s`, :math:`p_x` and :math:`p_y` orbitals of a
square lattice. The Kubo formula of
:meth:`~tbkit.kspace.KSpace.spin_hall_conductivity` accepts any operator: the
current :math:`\{L_z, v_x\}/2` gives the orbital Hall conductivity, and
:math:`\{s_z, v_x\}/2` the spin one.
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import lattices
from tbkit.kspace import PAULI
from tbkit.slater_koster import orbital_angular_momentum, sk_kspace


def model(coupling, sps=0.5):
    '''s, px, py on a square lattice, with the spin-orbit term coupling * L_z s_z.'''
    ks = sk_kspace(lattices.square(), {'a': ['s', 'px', 'py']},
                   {1: {'ss_sigma': -0.5, 'sp_sigma': sps, 'pp_sigma': 0.5, 'pp_pi': -0.2}},
                   onsite={'a': {'s': -2.5, 'px': 0., 'py': 0.}}).with_spin()
    # (L_z)_{xy} = -i
    ks.set_hopping([{'i': 1, 'j': 2, 'R': (0, 0), 't': -1j * coupling * PAULI['z'] / 2}])
    return ks


l_z = np.zeros((3, 3), dtype=complex)
l_z[1:, 1:] = orbital_angular_momentum()[2][:2, :2]
l_z = np.kron(l_z, np.eye(2))

# %%
# An orbital current without spin-orbit coupling
# --------------------------------------------------
# Without the coupling no state has an orbital moment (time reversal and
# inversion forbid it), there is no spin Hall effect, and yet the orbital
# Hall conductivity is large. It vanishes with the
# :math:`s`-:math:`p` hybridization, which makes the orbital character
# turn with the wave vector.

free = model(0.)
e_f = np.linspace(-3.6, 2.2, 59)
orbital = free.spin_hall_conductivity(e_f, temperature=0.02, nk=80, spin_axis=l_z)
spin = free.spin_hall_conductivity(e_f, temperature=0.02, nk=80)
rigid = model(0., sps=0.).spin_hall_conductivity(e_f, temperature=0.02, nk=80, spin_axis=l_z)
print('largest orbital Hall conductivity: {:.3f} e/2pi; spin: {:.1e}; without hybridization: {:.1e}'.format(
    np.abs(orbital).max(), np.abs(spin).max(), np.abs(rigid).max()))
assert np.abs(orbital).max() > 0.3
assert np.allclose(spin, 0., atol=1e-9) and np.allclose(rigid, 0., atol=1e-9)

# %%
# Spin-orbit coupling converts it
# ------------------------------------
# The coupling :math:`\lambda L_zs_z` ties the spin to the orbital motion.
# The spin Hall conductivity starts linearly in :math:`\lambda`, and changes
# sign with it, while the orbital one is even.

couplings = np.array([-0.1, -0.05, 0.05, 0.1])
level = -2.
spin_l = np.array([model(c).spin_hall_conductivity(level, temperature=0.1, nk=80) for c in couplings])
orbital_l = np.array([model(c).spin_hall_conductivity(level, temperature=0.1, nk=80, spin_axis=l_z)
                      for c in couplings])
print('spin Hall / coupling:', (spin_l / couplings).round(3))
assert np.allclose(spin_l, -spin_l[::-1], atol=1e-9) and np.allclose(orbital_l, orbital_l[::-1], atol=1e-9)
assert np.allclose(spin_l[1] / couplings[1], spin_l[0] / couplings[0], rtol=0.1) and abs(spin_l[0]) > 1e-3
coupled = model(0.3)
orbital_c = coupled.spin_hall_conductivity(e_f, temperature=0.02, nk=80, spin_axis=l_z)
spin_c = coupled.spin_hall_conductivity(e_f, temperature=0.02, nk=80)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, orb, sp, title in ((axes[0], orbital, spin, 'No spin-orbit coupling'),
                           (axes[1], orbital_c, spin_c, r'$\lambda = 0.3$')):
    ax.plot(e_f, orb, label=r'orbital, $L_z$')
    ax.plot(e_f, sp, label=r'spin, $s_z$')
    ax.axhline(0, color='0.7', lw=0.8)
    ax.set_xlabel('$E_F$')
    ax.set_title(title)
axes[0].set_ylabel(r'Hall conductivity ($e/2\pi$)')
axes[0].legend()
fig.tight_layout()
plt.show()
