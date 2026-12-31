r"""
Fibonacci Chain: Gaps Labelled by the Golden Mean
=================================================

A quasicrystal has long-range order without a period. The simplest one is
the Fibonacci chain: a sequence of long (``L``) and short (``S``) bonds
grown by the substitution

.. math::

    L \to LS, \qquad S \to L,

in which the ratio of ``L`` to ``S`` tends to the golden mean
:math:`\tau = (1 + \sqrt 5)/2`. Kohmoto, Kadanoff and Tang, and
independently Ostlund *et al.*, solved it in 1983 with a map of transfer
matrices: the spectrum is a Cantor set and its states are *critical*,
neither extended nor localized.

There is no Brillouin zone, yet the gaps carry integers. The number of
states per site below any gap is

.. math::

    N = p + \frac{q}{\tau}, \qquad p, q \in \mathbb{Z},

the *gap labelling*, checked here on the periodic approximants
:func:`tbkit.lattices.fibonacci` gives.
"""
import matplotlib.pyplot as plt
import numpy as np

from tbkit import KSpace
from tbkit.lattices import fibonacci

TAU = (1 + np.sqrt(5)) / 2
HOP = {"L": 1.0, "S": 1.6}  # the electron hops better along the short bonds


# %%
# The chain and its approximants
# ------------------------------
# After n substitutions the word has a Fibonacci number of bonds. Repeating
# it gives a crystal with that many sites per cell. The tag of a site names
# the bond on its right.
def approximant(generation, hop=HOP):
    """Bloch model of the n-th periodic approximant."""
    lat = fibonacci(generation)
    n = len(lat.unit_cell)
    word = [site["tag"] for site in lat.unit_cell]
    ks = KSpace(lat)
    ks.set_hopping([{"i": i, "j": (i + 1) % n, "R": (int(i == n - 1),),
                     "t": hop[bond]} for i, bond in enumerate(word)])
    return ks, word, lat.prim_vec[0][0]


for gen in range(1, 6):
    print(gen, "".join(approximant(gen)[1]))


def band_edges(generation, hop=HOP):
    """Lower and upper edge of every band, at k = 0 and the zone boundary."""
    ks, word, length = approximant(generation, hop)
    e = np.array([np.linalg.eigvalsh(ks.get_ham((k,)))
                  for k in (0.0, np.pi / length)])
    return e.min(0), e.max(0)


# %%
# The spectrum shrinks to a Cantor set
# ------------------------------------
# The total width of the bands falls as a power of the number of sites per
# cell: no interval of energy survives in the quasiperiodic limit. The
# uniform chain keeps its width 4.
gens = range(4, 15)
sizes, widths = [], []
for gen in gens:
    lo, hi = band_edges(gen)
    sizes.append(len(lo))
    widths.append(np.sum(hi - lo))
sizes, widths = np.array(sizes), np.array(widths)
power = -np.polyfit(np.log(sizes[-6:]), np.log(widths[-6:]), 1)[0]
lo, hi = band_edges(10, {"L": 1.0, "S": 1.0})
print(f"total band width: {widths[0]:.3f} ({sizes[0]} sites) -> "
      f"{widths[-1]:.3f} ({sizes[-1]} sites), exponent {power:.3f}")
print(f"uniform chain: {np.sum(hi - lo):.4f}")

assert np.all(np.diff(widths) < 0)
assert power > 0.1
assert np.isclose(np.sum(hi - lo), 4, rtol=1e-6)

# %%
# Every gap has an integer
# ------------------------
# In an approximant with F sites per cell the filling below a gap is an
# integer over F, and the golden mean is replaced by a ratio of Fibonacci
# numbers. The label q is read as the smallest integer (in absolute value)
# with :math:`q/\tau` equal to the filling modulo 1, up to 1/F.
lo, hi = band_edges(12)
n_sites = len(lo)
gaps = lo[1:] - hi[:-1]
filling = np.arange(1, n_sites) / n_sites
largest = np.argsort(gaps)[::-1][:14]
qs = np.arange(-12, 13)


def label(nu):
    """The label q of a filling, and its distance to q/tau mod 1."""
    miss = np.abs((qs / TAU - nu + 0.5) % 1 - 0.5)
    ok = miss < 0.5 / n_sites
    q = qs[ok][np.argmin(np.abs(qs[ok]))]
    return q, miss[qs == q][0]


labels = {}
for m in largest:
    q, miss = label(filling[m])
    labels[m] = q
    print(f"gap {gaps[m]:.4f} at filling {filling[m]:.5f}: q = {q:+d}, "
          f"off by {miss:.1e}")

assert max(label(filling[m])[1] for m in largest) < 1e-4
assert np.isclose(filling[largest[0]] % 1, 1 / TAU, rtol=1e-6, atol=1e-4) or \
    np.isclose(filling[largest[0]] % 1, 1 - 1 / TAU, rtol=1e-6, atol=1e-4)
# chiral symmetry: gaps come in pairs of opposite labels
assert sorted(labels.values()) == sorted(-q for q in labels.values())

# %%
# A label belongs to the quasiperiodic order, not to the hoppings: it is
# the same for every ratio of the two amplitudes.
for ratio in (1.1, 1.6, 3.0):
    lo_r, hi_r = band_edges(12, {"L": 1.0, "S": ratio})
    m = int(np.argmax(lo_r[1:] - hi_r[:-1]))
    q, _ = label(filling[m])
    print(f"t_S/t_L = {ratio}: largest gap {lo_r[m + 1] - hi_r[m]:.4f}, "
          f"|q| = {abs(q)}")
    assert abs(q) == 1

# %%
# Figures
# -------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
for gen in range(2, 11):
    for a, b in zip(*band_edges(gen)):
        axes[0].plot([gen, gen], [a, b], "C0", lw=7, solid_capstyle="butt")
axes[0].set(xlabel="generation", ylabel="energy",
            title="Bands of the approximants")

centers = 0.5 * (lo + hi)
axes[1].plot(centers, np.arange(1, n_sites + 1) / n_sites, "k.", ms=2)
for m in largest[:10]:
    axes[1].annotate(f"{labels[m]:+d}", (0.5 * (hi[m] + lo[m + 1]), filling[m]),
                     color="C3", ha="center", va="bottom")
axes[1].set(xlabel="energy", ylabel="states per site below",
            title=r"Gap labels $q$: $N = p + q/\tau$")

axes[2].loglog(sizes, widths, "o", label="Fibonacci")
axes[2].loglog(sizes, widths[-1] * (sizes / sizes[-1]) ** -power, "k--", lw=1,
               label=f"power {-power:.2f}")
axes[2].axhline(4, color="0.6", label="uniform chain")
axes[2].set(xlabel="sites per cell", ylabel="total band width",
            title="No band survives")
axes[2].legend()
plt.show()
