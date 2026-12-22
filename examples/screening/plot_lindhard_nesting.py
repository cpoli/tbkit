r"""
The Lindhard Function: Nesting and the Stoner Criterion
=======================================================

A static potential :math:`\delta V e^{i\mathbf{q}\cdot\mathbf{r}}` shifts the
electrons of a metal by :math:`\delta n = \chi_0(\mathbf{q})\,\delta V`, with
the response function that Lindhard computed for the electron gas in 1954.
Its denominators :math:`E(\mathbf{k}) - E(\mathbf{k}+\mathbf{q})` vanish where
:math:`\mathbf{q}` joins two points of the Fermi surface. If it joins whole
portions of it (*nesting*), :math:`-\chi_0` peaks, and a weak interaction is
enough to order the electrons at that wave vector: the Stoner criterion

.. math::

    U_c\,|\chi_0(\mathbf{Q}, 0)| = 1

for a Hubbard interaction.

This example computes :math:`\chi_0` with :func:`~tbkit.screening.lindhard`
for a chain, where the closed form diverges at :math:`2k_F` (the Peierls
instability), and for the square lattice, whose half-filled Fermi surface is
nested by :math:`(\pi, \pi)`. The self-consistent mean field in real space
then confirms the critical interaction.
"""
import numpy as np
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.bridges import finite_system
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice
from tbkit.meanfield import hubbard_mean_field
from tbkit.plot import Plot
from tbkit.screening import lindhard, stoner_interaction
from tbkit.system import System


t = -1.
square = KSpace(lattices.square())
square.set_hopping([{'n': 1, 't': t}])

# %%
# The lattice
# -----------
# One orbital per cell of the square lattice, on a patch of
# :math:`5\times4` cells.

fig_lat = Plot(finite_system(square, (5, 4))).lattice(plt_hop=True, ms=12, figsize=(5.5, 4.5))

# %%
# One dimension: the peak at :math:`2k_F`
# ---------------------------------------
# For the band :math:`E = -2|t|\cos k` filled up to :math:`k_F`,
#
# .. math::
#
#     \chi_0(q) = -\frac{1}{4\pi|t|\sin(q/2)}\,
#     \ln\left|\frac{\tan\frac{q/2 + k_F}{2}}{\tan\frac{q/2 - k_F}{2}}\right| .

chain = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)]))
chain.set_hopping([{'n': 1, 't': t}])
k_f, nk = 1.1, 4000
q = 2 * np.pi / nk * np.arange(20, 2000, 20)
chi_chain = lindhard(chain, q[:, None], e_fermi=-2 * np.cos(k_f), nk=nk)
closed = -np.log(np.abs(np.tan((q / 2 + k_f) / 2) / np.tan((q / 2 - k_f) / 2))) / (4 * np.pi * np.sin(q / 2))
away = np.abs(q - 2 * k_f) > 0.05
assert np.allclose(chi_chain[away], closed[away], rtol=0.01)
assert abs(q[np.argmin(chi_chain)] - 2 * k_f) < 2 * (q[1] - q[0])

# %%
# Two dimensions: nesting
# -----------------------
# At half filling :math:`E(\mathbf{k} + \mathbf{Q}) = -E(\mathbf{k})` with
# :math:`\mathbf{Q} = (\pi, \pi)`: the whole Fermi surface is nested. Away
# from half filling the nesting is only partial, and the maximum moves off
# :math:`\mathbf{Q}`.

temperature, nk = 0.05, 64
fracs, qs = square.mesh_grid(nk)
chi_half = lindhard(square, qs, e_fermi=0., temperature=temperature, nk=nk)
chi_doped = lindhard(square, qs, e_fermi=-0.8, temperature=temperature, nk=nk)
best_half, best_doped = qs[np.argmin(chi_half)], qs[np.argmin(chi_doped)]
print('largest response at q = {} pi (half filling), {} pi (doped)'.format(
    best_half / np.pi, best_doped / np.pi))
assert np.allclose(best_half, np.pi)
assert not np.allclose(best_doped, np.pi)

# %%
# The Stoner criterion against the mean field
# -------------------------------------------
# On a torus of :math:`8\times8` sites, the Hubbard mean field must leave the
# paramagnet at exactly the smallest
# :math:`U_c(\mathbf{q})` (:func:`~tbkit.screening.stoner_interaction`) of the
# mesh of :math:`8\times8` wave vectors, and order at that wave vector.

n, temperature = 8, 0.2
q_torus = square.mesh_grid(n)[1]
u_q = stoner_interaction(square, q_torus, temperature=temperature, nk=n)
u_c, q_c = u_q.min(), q_torus[np.argmin(u_q)]
print('U_c = {:.3f} |t| at q = {} pi'.format(u_c, q_c / np.pi))
assert np.allclose(q_c, np.pi)

lat = lattices.square()
lat.get_lattice(n1=n, n2=n)
torus = System(lat, periodic=True)
torus.set_hopping([{'n': 1, 't': t}])
torus.get_ham()
wave = np.cos(lat.coor['x'] * q_c[0] + lat.coor['y'] * q_c[1])
u_over = np.array([0.9, 0.95, 0.99, 1.01, 1.05, 1.1, 1.2, 1.3])
moment = []
for ratio in u_over:
    res = hubbard_mean_field(torus.ham, ratio * u_c, n ** 2, temperature=temperature, seed=0)
    moment.append(abs(np.mean((res.n_up - res.n_dn) * wave)))
moment = np.array(moment)
assert np.all(moment[u_over < 1] < 1e-5) and np.all(moment[u_over > 1] > 0.05)

# %%
# The response and the order it drives
# ------------------------------------

# sphinx_gallery_thumbnail_number = 2
fig, ax = plt.subplots(2, 2, figsize=(9, 7.5), layout='constrained')
ax[0, 0].plot(q / np.pi, -closed, '-k', lw=1, label='closed form')
ax[0, 0].plot(q / np.pi, -chi_chain, '.b', ms=5, label='mesh sum')
ax[0, 0].axvline(2 * k_f / np.pi, color='r', ls='--', lw=0.8, label='$2k_F$')
ax[0, 0].set_xlabel(r'$q / \pi$')
ax[0, 0].set_ylabel(r'$-\chi_0\,|t|$')
ax[0, 0].set_title('chain')
ax[0, 0].legend()
top = -chi_half.min()
for a, chi, title in ((ax[0, 1], chi_half, 'square lattice, half filling'),
                      (ax[1, 0], chi_doped, r'square lattice, $E_F = -0.8|t|$')):
    im = a.pcolormesh(2 * fracs[0], 2 * fracs[1], -chi.reshape(nk, nk), cmap='viridis',
                      shading='nearest', vmin=0, vmax=top, rasterized=True)
    a.set_xlabel(r'$q_x / \pi$')
    a.set_ylabel(r'$q_y / \pi$')
    a.set_aspect('equal')
    a.set_title(title)
    fig.colorbar(im, ax=a, label=r'$-\chi_0\,|t|$')
ax[1, 1].plot(u_over, moment, 'o-b')
ax[1, 1].axvline(1., color='r', ls='--', lw=0.8, label=r'$U_c\,|\chi_0(\pi, \pi)| = 1$')
ax[1, 1].set_xlabel('$U / U_c$')
ax[1, 1].set_ylabel('staggered moment')
ax[1, 1].set_title('Hubbard mean field')
ax[1, 1].legend()
plt.show()
