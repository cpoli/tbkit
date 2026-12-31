r"""
Penrose Tiling: Confined States in a Quasicrystal
=================================================

The Penrose tiling covers the plane with two rhombi, never repeats, and
has a five-fold symmetry that no crystal allows. Put one orbital on every
vertex and hop along the edges of the rhombi,

.. math::

    H = -t \sum_{\langle i, j \rangle} c^\dagger_i c_j + \mathrm{h.c.}

Kohmoto and Sutherland found in 1986 that about 10% of all the states sit
exactly at :math:`E = 0`, in a peak of zero width. These states are *strictly* localized: their
amplitude vanishes identically outside a finite cluster, with no disorder
at all. Local patterns of the tiling trap them, and every pattern of a
quasicrystal repeats over and over.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from tbkit import System
from tbkit.lattices import penrose

# %%
# The tiling
# ----------
# :func:`tbkit.lattices.penrose` returns the vertices in a disk, which form
# a finite flake: there is no unit cell to repeat. The edges are the pairs
# at distance 1. The short diagonal of the thin rhombus is shorter than an
# edge, so bonds are chosen by distance and not by neighbour order.
RADIUS = 30.0
lat = penrose(RADIUS)
sys = System(lat)
sys.set_hopping_distance(1.0, -1.0, r_min=1.0)
sys.get_ham()
x, y = lat.coor["x"], lat.coor["y"]
r = np.hypot(x, y)
bulk = r < RADIUS - 6
coordination = np.diff(sys.ham.indptr)
is_a = lat.coor["tag"] == "a"
print(f"{lat.sites} vertices, {sys.hop.size} edges, "
      f"mean coordination in the bulk {coordination[bulk].mean():.3f}")

assert np.isclose(coordination[bulk].mean(), 4, rtol=1e-6, atol=0.05)
assert coordination[bulk].min() == 3 and coordination[bulk].max() <= 7
# bipartite: the edges only join a vertex 'a' to a vertex 'b'
assert np.all(is_a[sys.hop["i"]] != is_a[sys.hop["j"]])

# %%
# Five-fold symmetry
# ------------------
# The flake is mapped onto itself by a rotation of 72 degrees, which no
# lattice with a period in the plane allows.
z = x + 1j * y
turned = z * np.exp(2j * np.pi / 5)
nearest = np.array([np.abs(z - w).min() for w in turned[r < RADIUS - 1]])
print(f"largest displacement after a rotation of 72 degrees: {nearest.max():.1e}")
assert np.allclose(nearest, 0., atol=1e-8)

# %%
# States at zero energy
# ---------------------
# The open edge adds zero modes of its own. The weight that the zero-energy
# states have on the sites far from the edge counts those of the bulk.
en, vec = np.linalg.eigh(sys.ham.toarray().real)
zero = np.isclose(en, 0., atol=1e-9)
weight = np.sum(vec[:, zero] ** 2, axis=1)
fraction = weight[bulk].mean()
print(f"{zero.sum()} states at E = 0, bulk fraction {fraction:.4f}")
print(f"next level at |E| = {np.abs(en[~zero]).min():.4f}")

assert 0.09 < fraction < 0.105
assert np.abs(en[~zero]).min() > 0.05

# %%
# They are confined, not merely decaying: close to half of the vertices of
# the bulk carry no zero mode whatsoever.
empty = np.mean(weight[bulk] < 1e-12)
print(f"bulk vertices without any zero-mode amplitude: {empty:.2f}")
assert 0.3 < empty < 0.6

# %%
# One confined state
# ------------------
# The zero modes are degenerate, so any combination of them is a state.
# Those of a small disk cut out of the tiling whose amplitude also vanishes
# on every neighbour outside are exact states of the infinite tiling. They
# are the null vectors of the rows of :math:`H` that touch the disk.
ham = sys.ham.toarray().real
size = 0.0
while True:
    size += 0.1
    inside = r < size
    rows = np.any(ham[:, inside] != 0, axis=1)
    _, s, vh = np.linalg.svd(ham[np.ix_(rows, inside)])
    if inside.sum() > np.sum(s > 1e-10):
        break
state = np.zeros(lat.sites)
state[inside] = vh[-1]
support = np.abs(state) > 1e-10
print(f"disk of radius {size:.1f}: confined state on {support.sum()} vertices, "
      f"|H psi| = {np.abs(ham @ state).max():.1e}")
assert np.allclose(ham @ state, 0., atol=1e-10)
assert len(set(lat.coor["tag"][support])) == 1  # on one sublattice

# %%
# Figures
# -------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
segments = np.stack([np.c_[x, y][sys.hop["i"]], np.c_[x, y][sys.hop["j"]]], 1)
for ax, lim in ((axes[0], 12), (axes[1], 5)):
    ax.add_collection(LineCollection(segments, colors="0.75", lw=0.8, zorder=0))
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[],
           yticks=[])
im = axes[0].scatter(x, y, c=weight, s=14, cmap="magma_r", vmin=0)
fig.colorbar(im, ax=axes[0], label="zero-mode weight", shrink=0.8)
axes[0].set_title("Where the zero modes live")
top = np.abs(state).max()
axes[1].scatter(x[support], y[support], c=state[support], s=90, cmap="coolwarm",
                vmin=-top, vmax=top, edgecolors="k")
axes[1].set_title("One confined state")
axes[2].hist(en, bins=np.linspace(-4.3, 4.3, 130), density=True, color="C0")
axes[2].set(xlabel="energy", ylabel="density of states",
            title=f"{100 * fraction:.1f}% of the bulk states at $E = 0$")
plt.show()
