r"""
Every Eigenvalue in a Region of the Complex Plane: the Modes of a Topological Laser
=====================================================================================

With gain and loss the Hamiltonian is not Hermitian, and its eigenvalues
are complex: :math:`\mathrm{Im}\,E > 0` is a mode that grows. Which modes
of a large sample grow, and how many, is a question about a region of the
complex plane. Shift-invert Arnoldi finds the eigenvalues nearest one
point, but not whether it has found them all, and the inertia count of
:meth:`~tbkit.system.System.get_eig_window` needs a Hermitian matrix.

:meth:`~tbkit.system.System.get_eig_region` counts by the argument
principle: the number of eigenvalues in a rectangle is the winding of
:math:`\det(z - H)` along its edges, with the determinants from sparse
factorizations. It then cuts the rectangle into pieces small enough for
Arnoldi, and checks the total against the count.

Here: a flake of the Haldane model, whose gap holds chiral edge states,
with loss everywhere except on its rim, which has gain. This is the
principle of the topological insulator laser of G. Harari et al., Science
359, eaar4003 (2018). For :math:`H = H_0 + i\Gamma`, with :math:`H_0`
Hermitian and :math:`\Gamma` the gain of each site, every eigenstate has

.. math::

    \mathrm{Im}\,E = \frac{\langle\psi|\Gamma|\psi\rangle}{\langle\psi|\psi\rangle}\, ,

so the modes that grow are those on the rim. In the gap, these are the
edge states.
"""
import time

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

import tbkit.lattices as lattices
from tbkit.system import System

t2, gain, loss = 0.2, 0.1, -0.1


def laser(n):
    '''A Haldane flake (bulk gap |E| < 1) with gain on its rim and loss inside.'''
    lat = lattices.honeycomb()
    lat.get_lattice(n, n)
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    for tag, sign in (('aa', 1), ('bb', -1)):
        sys.set_hopping([{'n': 2, 'ang': 60., 'tag': tag, 't': 1j * t2 * sign},
                         {'n': 2, 'ang': 0., 'tag': tag, 't': -1j * t2 * sign},
                         {'n': 2, 'ang': 120., 'tag': tag, 't': -1j * t2 * sign}])
    sys.set_onsite({'a': 0., 'b': 0.})
    sys.get_ham()
    # the rim: the sites within two cells of the four sides of the flake
    cells = np.linalg.solve(np.array(lat.prim_vec).T, np.array([lat.coor['x'], lat.coor['y']]))
    rim = np.any((cells < 2.) | (cells > n - 2.), axis=0)
    gamma = np.where(rim, gain, loss)
    sys.ham = sp.csr_matrix(sys.ham + 1j * sp.diags(gamma))
    return sys, gamma


re_window, im_window = (-0.5, 0.5), (0., 0.2)

# %%
# A small flake: the region against the dense spectrum
# -----------------------------------------------------

small, gamma = laser(14)
dense = np.linalg.eigvals(small.ham.toarray())
inside = dense[(np.abs(dense.real) <= 0.5) & (dense.imag >= 0.)]
inside = inside[np.argsort(inside.real)]
small.get_eig_region(re_window, im_window, n_slice=10)
print('{} sites: {} growing modes in the gap, max |E - E_dense| = {:.1e}'.format(
    small.lat.sites, len(small.en), np.max(np.abs(small.en - inside))))
assert len(small.en) == len(inside) > 0 and np.allclose(small.en, inside, atol=1e-9)

# %%
# A larger flake
# ---------------
#
# Only sparse matrices from here on.

large, gamma = laser(50)
start = time.perf_counter()
large.get_eig_region(re_window, im_window, eigenvec=True)
elapsed = time.perf_counter() - start
residual = np.max(np.linalg.norm(large.ham @ large.rn - large.rn * large.en, axis=0))
print('{} sites: {} growing modes in the gap in {:.1f} s, max residual {:.1e}'.format(
    large.lat.sites, len(large.en), elapsed, residual))
assert residual < 1e-7

# the growth rate is the gain that the mode sees
weight = np.abs(large.rn) ** 2 / np.sum(np.abs(large.rn) ** 2, axis=0)
assert np.allclose(large.en.imag, gamma @ weight, atol=1e-8)
on_rim = weight[gamma > 0].sum(axis=0)
print('weight on the rim: {:.0%} or more (it holds {:.0%} of the sites)'.format(
    on_rim.min(), np.mean(gamma > 0)))
assert on_rim.min() > 0.9 and np.mean(gamma > 0) < 0.2

# one chiral branch: the levels are evenly spaced around the perimeter
spacing = np.diff(large.en.real)
print('level spacing: {:.4f} +- {:.4f}'.format(spacing.mean(), spacing.std()))
assert spacing.std() < 0.1 * spacing.mean()

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
ax1.plot(dense.real, dense.imag, '.', color='0.6', ms=4, label='{} sites, all'.format(small.lat.sites))
ax1.plot(large.en.real, large.en.imag, '.', color='C3', ms=4,
         label='{:,} sites, get_eig_region'.format(large.lat.sites))
ax1.add_patch(plt.Rectangle((re_window[0], im_window[0]), 1., 0.2, fill=False, color='C0'))
ax1.axhline(0., color='k', lw=0.5)
ax1.set_xlabel(r'$\mathrm{Re}\,E/t$')
ax1.set_ylabel(r'$\mathrm{Im}\,E/t$')
ax1.legend(fontsize=8, loc='lower right')
best = np.argmax(large.en.imag)
sc = ax2.scatter(large.lat.coor['x'], large.lat.coor['y'], c=weight[:, best], s=1.5, cmap='magma',
                 rasterized=True)
ax2.set_aspect('equal')
ax2.set_title(r'the mode that grows fastest, $|\psi|^2$', fontsize=10)
ax2.axis('off')
fig.colorbar(sc, ax=ax2, shrink=0.8)
fig.tight_layout()
plt.show()
