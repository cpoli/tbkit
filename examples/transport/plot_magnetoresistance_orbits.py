r"""
Magnetoresistance from the Orbits on the Fermi Surface
===========================================================

In a magnetic field an electron runs along the Fermi surface, in the plane
normal to the field. Chambers (1952) solved the Boltzmann equation in these
terms: the current is carried by the velocity of the electron averaged over
its past, within the relaxation time :math:`\tau`,

.. math::

    \sigma_{ab} = \frac{e^2\tau}{(2\pi)^d}\sum_n\int d^dk\;\delta(E_F-E_n)\,
    v^a\,\bar v^b\, ,\qquad
    \bar{\mathbf{v}} = \int_{-\infty}^0\frac{dt}{\tau}\,e^{t/\tau}\,
    \mathbf{v}(\mathbf{k}(t))\, .

The shape of the orbits then decides the resistivity in a strong field
(:func:`~tbkit.boltzmann.magnetoconductivity`). This example shows three
cases: one isotropic pocket has no magnetoresistance; electrons and holes in
equal numbers give a :math:`B^2` that never saturates; and a layered metal
saturates or not according to the *direction* of the field, which closes or
opens its orbits.
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import boltzmann, lattices
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice

# %%
# One pocket, and a compensated metal
# --------------------------------------
# A square-lattice band :math:`-2(\cos k_x+\cos k_y)` filled 0.2 above its
# bottom has the mass :math:`m = 1/2`. The second model adds the same band
# 7.6 lower, empty in a pocket of holes 0.2 deep around the corner of the zone. For two such
# parabolic pockets Drude's formula gives :math:`\rho(B)/\rho(0) = 1 +
# (\omega_c\tau)^2`, with :math:`\omega_c = 2\pi b/m` for :math:`b` flux
# quanta per cell.

one = KSpace(lattices.square())
one.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': -1.} for R in ((1, 0), (0, 1))])
one.set_onsite({'a': 4 - 0.2})

two = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0, 0)}, {'tag': 'b', 'r0': (0, 0)}],
                     prim_vec=[(1, 0), (0, 1)]))
two.set_hopping([{'i': i, 'j': i, 'R': R, 't': -1.} for i in (0, 1) for R in ((1, 0), (0, 1))])
two.set_onsite({'a': 4 - 0.2, 'b': -4 + 0.2})

b = np.linspace(0., 0.3, 13)
wc_tau = 2 * np.pi * b / 0.5


def resistivity(sigma):
    return np.linalg.inv(sigma)


rho_1 = resistivity(boltzmann.magnetoconductivity(one, 0., b, nk=60))
rho_2 = resistivity(boltzmann.magnetoconductivity(two, 0., b, nk=60))
mr_1 = rho_1[:, 0, 0] / rho_1[0, 0, 0] - 1
mr_2 = rho_2[:, 0, 0] / rho_2[0, 0, 0] - 1
hall = boltzmann.hall_coefficient(one, 0., nk=60)
print('largest omega_c tau = {:.2f}'.format(wc_tau[-1]))
print('magnetoresistance: one pocket {:.4f}, compensated {:.2f} (Drude {:.2f})'.format(
    mr_1[-1], mr_2[-1], wc_tau[-1] ** 2))
assert np.allclose(mr_1, 0., atol=0.01)
assert np.allclose(mr_2, wc_tau ** 2, rtol=0.08)
# the Hall resistivity of the pocket is linear, that of the compensated metal vanishes
assert np.allclose(rho_1[1:, 1, 0] / b[1:], hall, rtol=0.02)
assert np.allclose(rho_2[:, 1, 0], 0., atol=1e-3 * rho_2[:, 0, 0])

# %%
# Open orbits: the direction of the field matters
# -----------------------------------------------------
# A layered metal, with a hopping between the layers of 0.15, has a Fermi
# surface that is a slightly warped cylinder. A field along its axis cuts
# it in closed lines. A field in the plane also cuts it in lines that run
# along the whole Brillouin zone, on which the electron never turns back:
# the velocity across the layers averages out, but that along the
# plane does not, and the resistivity across the layers grows without limit.

layered = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0, 0, 0)}], prim_vec=[(1, 0, 0), (0, 1, 0), (0, 0, 1)]))
layered.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': t}
                     for R, t in (((1, 0, 0), -1.), ((0, 1, 0), -1.), ((0, 0, 1), -0.15))])
layered.set_onsite({'a': 2.})
b3 = np.array([0., 0.1, 0.2, 0.4])
rho_axis, rho_plane = (resistivity(boltzmann.magnetoconductivity(layered, 0., b3, nk=16, field=f))[:, 2, 2]
                       for f in ((0, 0, 1), (1, 0, 0)))
mr_axis, mr_plane = rho_axis / rho_axis[0] - 1, rho_plane / rho_plane[0] - 1
print('across the layers: field along the axis', mr_axis.round(3), ', in the plane', mr_plane.round(3))
assert np.all(np.abs(mr_axis) < 0.05)
assert mr_plane[-1] > 1.5 * mr_plane[-2] > 2 * mr_plane[1]

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(wc_tau, mr_2, 'o', color='tab:red', label='compensated')
axes[0].plot(wc_tau, wc_tau ** 2, 'k-', lw=1, label=r'$(\omega_c\tau)^2$')
axes[0].plot(wc_tau, mr_1, 's', color='tab:blue', label='one pocket')
axes[0].set_xlabel(r'$\omega_c\tau$')
axes[0].set_ylabel(r'$\rho_{xx}(B)/\rho_{xx}(0) - 1$')
axes[0].set_title('In the plane')
axes[0].legend()
axes[1].plot(b3, mr_plane, 'o-', color='tab:red', label='field in the plane (open orbits)')
axes[1].plot(b3, mr_axis, 's-', color='tab:blue', label='field along the axis (closed orbits)')
axes[1].set_xlabel(r'$B\tau$ (flux quanta per cell $\times\,\hbar/t$)')
axes[1].set_ylabel(r'$\rho_{zz}(B)/\rho_{zz}(0) - 1$')
axes[1].set_title('Across the layers of a layered metal')
axes[1].legend()
fig.tight_layout()
plt.show()
