r"""
Topological Insulators in Random Lattices: an Amorphous Chern Insulator
=======================================================================

Bloch's theorem gave topological insulators their invariants, but it is
not what protects them. Agarwala and Shenoy showed in 2017 that sites
thrown at random, with no lattice at all, can host a Chern insulator.
Their model has two orbitals per site and a hopping that depends only on
the vector :math:`(r, \theta)` between two sites,

.. math::

    H_{ij} = t(r)\, \frac{1}{2}
    \begin{pmatrix}
      -1 + t_2 & -i e^{-i\theta} + \lambda[(1+i)\sin^2\theta - 1] \\
      -i e^{i\theta} + \lambda[(1-i)\sin^2\theta - 1] & 1 + t_2
    \end{pmatrix},
    \qquad t(r) = e^{1 - r}\ (r < R),

with the onsite matrix

.. math::

    \epsilon = \begin{pmatrix} 2 + M & (1-i)\lambda \\
                               (1+i)\lambda & -(2 + M) \end{pmatrix}.

Without a Brillouin zone the topology is read in real space, three times:
the Bott index of a torus, the local Chern marker of an open sample, and
the conductance through it.
"""
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sparse

from tbkit import OrbitalSystem, Transport
from tbkit.lattices import random_points

LAM, T2, RANGE = 0.5, 0.25, 4.0  # parameters of the paper's figure 2
SIZE = 24.0


# %%
# A glass of sites
# ----------------
# :func:`tbkit.lattices.random_points` draws the sites uniformly in a box,
# one per unit area, and ``get_bonds_within`` lists all the pairs closer
# than the range of the hopping, with the vector that joins them (through
# the boundary on a torus).
def glass(lat, mass, periodic):
    """The Agarwala-Shenoy model on the sites of *lat*."""
    sys = OrbitalSystem(lat, orbitals={"a": ["s", "px"]}, periodic=periodic)
    i, j, d = sys.get_bonds_within(RANGE)
    theta = np.arctan2(d[:, 1], d[:, 0])
    sin2 = np.sin(theta) ** 2
    t = np.empty((len(i), 2, 2), dtype=complex)
    t[:, 0, 0], t[:, 1, 1] = -1 + T2, 1 + T2
    t[:, 0, 1] = -1j * np.exp(-1j * theta) + LAM * ((1 + 1j) * sin2 - 1)
    t[:, 1, 0] = -1j * np.exp(1j * theta) + LAM * ((1 - 1j) * sin2 - 1)
    t *= 0.5 * np.exp(1 - np.hypot(d[:, 0], d[:, 1]))[:, None, None]
    sys.set_hopping_block(dict(zip(zip(i.tolist(), j.tolist()), t)))
    sys.get_ham()
    onsite = [[2 + mass, (1 - 1j) * LAM], [(1 + 1j) * LAM, -2 - mass]]
    sys.ham = sys.ham + sparse.kron(sparse.eye(lat.sites), onsite, format="csr")
    return sys


MASS = -0.5
lat = random_points((SIZE, SIZE), int(SIZE ** 2), seed=2)
torus = glass(lat, MASS, periodic=True)
torus.get_eig(eigenvec=True)
gap = torus.en[lat.sites].real - torus.en[lat.sites - 1].real
fermi = 0.5 * (torus.en[lat.sites] + torus.en[lat.sites - 1]).real
bott = torus.get_bott_index(fermi)
print(f"{lat.sites} sites, gap {gap:.3f}, Bott index {bott:.6f}")

assert gap > 0.5
assert np.isclose(bott, -1, rtol=1e-6)

# %%
# The same number site by site
# ----------------------------
# Cut the torus open: the gap fills with edge states, and the average of
# the local Chern marker over the bulk is the same integer.
flake = glass(lat, MASS, periodic=False)
flake.get_eig(eigenvec=True)
marker = flake.get_local_chern_marker(fermi)
x, y = lat.coor["x"], lat.coor["y"]
edge = np.minimum.reduce([x, y, SIZE - x, SIZE - y])
bulk = edge > 6
in_gap = np.abs(flake.en.real - fermi) < 0.2 * gap
prob = np.sum(np.abs(flake.rn[:, in_gap]) ** 2, axis=1).reshape(-1, 2).sum(1)
on_edge = prob[edge < 3].sum() / prob.sum()
print(f"mean marker of the bulk: {marker[bulk].mean():.3f}")
print(f"{in_gap.sum()} states in the gap, {100 * on_edge:.0f}% within 3 of the edge")

assert np.isclose(marker[bulk].mean(), bott, rtol=1e-6, atol=0.15)
assert in_gap.sum() >= 4 and on_edge > 0.8


# %%
# One channel through the glass
# -----------------------------
# Every orbital within 2 of the left or right side is a contact, fed by a
# wire of its own. Dozens of channels arrive on either side, and exactly
# one gets through: the edge of the glass conducts :math:`e^2/h`.
def contacts(sys):
    """The open sample between two metallic contacts."""
    dev = Transport(sys.ham)
    for side in (x < 2, x > SIZE - 2):
        rows = np.flatnonzero(np.repeat(side, 2))
        wire = -2 * np.eye(len(rows))
        dev.add_lead(0 * wire, wire, wire, rows.tolist())
    return dev


dev = contacts(flake)
energies = np.linspace(-3, 3.5, 40)
trans = np.array([dev.transmission(e)[0] for e in energies])
mid = np.array([dev.transmission(e)[0]
                for e in fermi + gap * np.array([-0.25, 0.0, 0.25])])
print("transmission in the gap:", np.round(mid, 6))
assert np.allclose(mid, 1, rtol=1e-6, atol=1e-3)

# %%
# Losing the topology
# -------------------
# With a large mass of either sign every electron stays on its site. The Bott index drops
# to zero, and so does the conductance of the gap.
masses = np.array([-7.0, -5.0, -3.0, -0.5, 1.0, 3.0, 5.0, 7.0])
index, conductance = [], []
for mass in masses:
    sys = glass(lat, mass, periodic=True)
    sys.get_eig(eigenvec=True)
    middle = 0.5 * (sys.en[lat.sites] + sys.en[lat.sites - 1]).real
    index.append(sys.get_bott_index(middle))
    conductance.append(contacts(glass(lat, mass, False)).transmission(middle)[0])
    print(f"M = {mass:+.1f}: Bott {index[-1]:+.3f}, T = {conductance[-1]:.4f}")
index, conductance = np.array(index), np.array(conductance)

assert np.allclose(index[masses == -0.5], -1)
assert np.isclose(index[-1], 0., atol=1e-6) and conductance[-1] < 1e-2

# %%
# Figures
# -------
fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
im = axes[0].scatter(x, y, c=marker, s=22, cmap="RdBu", vmin=-2, vmax=2)
fig.colorbar(im, ax=axes[0], shrink=0.8)
axes[0].set_title("Local Chern marker")
im = axes[1].scatter(x, y, c=prob, s=22, cmap="magma_r", vmin=0)
fig.colorbar(im, ax=axes[1], shrink=0.8)
axes[1].set_title("Density of the states in the gap")
for ax in axes[:2]:
    ax.set(aspect="equal", xticks=[], yticks=[])
axes[2].plot(energies, trans, "C0")
axes[2].axhline(1, color="0.6", lw=0.8)
axes[2].axvspan(fermi - gap / 2, fermi + gap / 2, color="C1", alpha=0.2,
                label="gap of the torus")
axes[2].set(xlabel="energy", ylabel=r"conductance ($e^2/h$)",
            title="One channel through the glass")
axes[2].legend()
axes[3].plot(masses, -index, "o-", label="$-$Bott index")
axes[3].plot(masses, conductance, "s--", label="conductance in the gap")
axes[3].set(xlabel="mass $M$", title="Transition to a trivial glass")
axes[3].legend()
plt.show()
