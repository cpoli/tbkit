r"""
The valley Hall effect
======================

The low-energy electrons of graphene live in two valleys, around the corners
K and K' of the Brillouin zone. When the two sublattices have different
energies :math:`\pm M` (graphene on boron nitride, or a monolayer of
MoS\ :sub:`2`), a gap :math:`2M` opens and the bands acquire a Berry
curvature. Time reversal exchanges the valleys and flips the curvature, so
the total Hall effect vanishes. But an electric field sends the electrons of
the two valleys to opposite sides of the sample: in 2007 Xiao, Yao and Niu
predicted this valley Hall effect, measured in 2014 in MoS\ :sub:`2`
transistors (Mak et al.) and in graphene on boron nitride (Gorbachev et al.).

Near each valley the electrons are massive Dirac fermions, whose Hall
conductivity at the chemical potential :math:`\mu` is

.. math::

    |\sigma^{\rm valley}_{xy}| = \frac{e^2}{2h}\times
    \begin{cases} 1 & |\mu| < M\\ M/|\mu| & |\mu| > M\end{cases}

per valley and per spin.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit.models import haldane

# %%
# Opposite curvatures in the two valleys
# --------------------------------------
# :func:`tbkit.models.haldane` without its second-neighbour hopping is the
# honeycomb lattice with the sublattice energies :math:`\pm M`.
# :meth:`~tbkit.kspace.KSpace.berry_curvature` gives the flux through each
# plaquette of the mesh. Each plaquette belongs to the closest valley.

M, nk = 0.1, 480
velocity = 1.5              # hbar v of the honeycomb lattice, t = 1, bond length 1
gapped = haldane(t2=0., M=M)
b1, b2 = (np.array(b) for b in gapped.rec_vec)
frac = (np.arange(nk) + 0.5) / nk
k = frac[:, None, None] * b1 + frac[None, :, None] * b2

shifts = np.array([m * b1 + n * b2 for m in (-1, 0, 1) for n in (-1, 0, 1)])
corners = {"K": (2 * b1 + b2) / 3, "K'": (b1 + 2 * b2) / 3}
for corner in corners.values():
    assert np.isclose(np.diff(np.linalg.eigvalsh(gapped.get_ham(corner)))[0], 2 * M)
distance = {name: np.linalg.norm(k[..., None, :] - corner - shifts, axis=-1).min(-1)
            for name, corner in corners.items()}
in_K = distance['K'] < distance["K'"]

flux = gapped.berry_curvature(0, nk=nk)
valley = {'K': flux[in_K].sum() / (2 * np.pi), "K'": flux[~in_K].sum() / (2 * np.pi)}
total = gapped.chern_number(0, nk=60)
print("Berry flux / 2 pi: K {:+.3f}, K' {:+.3f}, total {:+.1e}".format(valley['K'], valley["K'"], total))
assert np.isclose(total, 0., atol=1e-8)
assert np.isclose(valley['K'], -valley["K'"], atol=1e-2)

# %%
# Half a quantum per valley
# -------------------------
# A single Dirac fermion would give exactly one half. On a lattice the
# curvature spreads a little into the other valley, and the half is reached
# as the gap closes.

masses = np.array([0.4, 0.2, 0.1, 0.05])
halves = []
for mass in masses:
    curvature = haldane(t2=0., M=mass).berry_curvature(0, nk=nk)
    halves.append(abs(curvature[in_K].sum()) / (2 * np.pi))
halves = np.array(halves)
print('valley Chern number:', ', '.join('{:.3f} (M = {})'.format(c, m) for c, m in zip(halves, masses)))
assert np.all(np.diff(halves) > 0) and np.isclose(halves[-1], 0.5, rtol=1e-6, atol=0.03)

# %%
# The valley Hall conductivity
# ----------------------------
# Filling the bands up to :math:`\mu` and adding the curvature of the
# occupied states of each valley: a plateau in the gap, then a decay as
# :math:`M/\mu`, since the two bands have opposite curvatures.

energies = gapped.get_bands(k.reshape(-1, 2)).reshape(nk, nk, 2)
fluxes = np.stack([flux, gapped.berry_curvature(1, nk=nk)], axis=-1)
mus = np.linspace(0., 0.4, 81)
sigma = {name: np.array([fluxes[mask][energies[mask] < mu].sum() for mu in mus]) / (2 * np.pi)
         for name, mask in (('K', in_K), ("K'", ~in_K))}
sign = np.sign(sigma['K'][0])
dirac = 0.5 * np.minimum(1., M / np.maximum(mus, 1e-12))
deviation = np.abs(np.abs(sigma['K']) - dirac).max()
print('largest deviation from the Dirac formula: {:.3f}'.format(deviation))
assert deviation < 0.05
assert np.allclose(sigma['K'], -sigma["K'"], rtol=1e-6, atol=0.02)

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
area = abs(np.cross(np.append(b1, 0), np.append(b2, 0))[2]) / nk ** 2
image = axs[0].pcolormesh(k[..., 0], k[..., 1], flux / area, cmap='RdBu_r', shading='nearest',
                          vmin=-60, vmax=60)
for name, corner in corners.items():
    axs[0].annotate(name, corner, xytext=(8, 8), textcoords='offset points')
axs[0].set_aspect('equal')
axs[0].set_xlabel('$k_x$')
axs[0].set_ylabel('$k_y$')
axs[0].set_title('Berry curvature of the lower band')
fig.colorbar(image, ax=axs[0])
axs[1].plot(masses, halves, 'o-')
axs[1].axhline(0.5, color='k', ls=':')
axs[1].set_xlim(0, None)
axs[1].set_ylim(0, 0.55)
axs[1].set_xlabel('sublattice energy M / t')
axs[1].set_ylabel('valley Chern number')
axs[1].set_title('One half per valley')
axs[2].plot(mus / M, sigma['K'], 'r', label='K')
axs[2].plot(mus / M, sigma["K'"], 'b', label="K'")
axs[2].plot(mus / M, sigma['K'] + sigma["K'"], 'k', label='total (charge)')
axs[2].plot(mus / M, sign * dirac, 'k:', label='Dirac fermion')
axs[2].plot(mus / M, -sign * dirac, 'k:')
axs[2].set_xlabel(r'$\mu / M$')
axs[2].set_ylabel(r'Hall conductivity ($e^2/h$ per spin)')
axs[2].set_title('Valley Hall conductivity')
axs[2].legend()
fig.tight_layout()
plt.show()
