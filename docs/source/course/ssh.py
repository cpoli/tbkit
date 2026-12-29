# %% [markdown]
# # The SSH chain: a first topological insulator
#
# Take a chain of atoms whose bonds alternate, weak, strong, weak, strong.
# It is an insulator either way. But if you cut it so that it **ends on a
# weak bond**, a state appears at each end, at zero energy, and almost
# nothing you do to the bonds removes it. This notebook shows why.
#
# **By the end you will be able to**
#
# 1. write the Bloch Hamiltonian of a chain with two sites per cell;
# 2. find its gap, and say when it closes;
# 3. compute a winding number, and say why it cannot change smoothly;
# 4. predict the number of edge states of a finite chain from its bulk;
# 5. derive the shape of an edge state, and compare it with the numerics;
# 6. say which symmetry protects the edge states, and break it.
#
# **You need** Bloch's theorem, 2x2 matrices, and a little NumPy. Allow
# about two hours.
#
# **How it works.** There are six exercises. In each one, write the body of
# a function, then run the cell below it, which checks your answer and gives
# a hint if it is wrong. The other cells run as they are, and none of them
# needs your answers, so you can skip an exercise and come back to it.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tbkit import models
from tbkit.bridges import finite_system
from tbkit.plot import Plot

# %% [markdown]
# ## 1. The model
#
# Each unit cell $n$ holds two sites, $a$ and $b$. An electron hops with
# amplitude $v$ inside a cell and $w$ between neighbouring cells:
#
# $$H = \sum_n \left( v\,|a_n\rangle\langle b_n| + w\,|a_{n+1}\rangle\langle b_n| \right) + \text{h.c.}$$
#
# We take $v, w \geq 0$. Here are the two ways to dimerize an open chain of
# 8 cells. The thicker the bond, the larger the hopping.

# %%
fig, axes = plt.subplots(2, 1, figsize=(8, 3.4), layout='constrained')
for ax, (v, w) in zip(axes, [(1., 0.4), (0.4, 1.)]):
    Plot(finite_system(models.ssh(v, w), 8)).lattice(plt_hop=True, ms=10, ax=ax)
    ax.set_title(f'$v = {v}$, $w = {w}$', fontsize=12)
plt.show()

# %% [markdown]
# Look at the ends of the second chain. What happens to the first and the
# last site when $v \to 0$?
#
# ### Exercise 1: the Bloch Hamiltonian
#
# Insert the Bloch states $|k, a\rangle = \sum_n e^{ikn} |a_n\rangle$ and
# $|k, b\rangle = \sum_n e^{ikn} |b_n\rangle$ into $H$. The result is a 2x2
# matrix for each $k$ (the lattice constant is 1):
#
# $$H(k) = \begin{pmatrix} 0 & h(k) \\ h(k)^* & 0 \end{pmatrix}.$$
#
# Find $h(k)$ and write the function that returns $H(k)$.

# %%
def ssh_hamiltonian(k, v, w):
    '''H(k) of the SSH chain, a complex array of shape (2, 2).'''
    ### BEGIN SOLUTION
    # a_n couples to b_n (same cell, amplitude v) and to b_{n-1}
    # (previous cell, amplitude w, Bloch phase e^{-ik})
    h = v + w * np.exp(-1j * k)
    return np.array([[0., h], [np.conj(h), 0.]])
    ### END SOLUTION

# %%
# Check of exercise 1
for k, v, w in [(0., 1., 0.4), (np.pi, 1., 0.4), (0.7, 0.4, 1.), (-2.1, 0.9, 1.3)]:
    ham = np.asarray(ssh_hamiltonian(k, v, w))
    assert ham.shape == (2, 2), 'H(k) must be a 2x2 array.'
    assert np.allclose(ham, ham.conj().T), 'H(k) must be Hermitian.'
    exact = models.ssh(v, w).get_ham([k])
    assert not np.allclose(ham, exact.conj()) or np.allclose(ham, exact), (
        'The sign of k is reversed: which cell holds the other neighbour of a_n?')
    assert np.allclose(ham, exact), f'H(k) is wrong at k = {k}, v = {v}, w = {w}.'
print('Exercise 1: correct.')

# %% [markdown]
# ## 2. The bands and the gap
#
# The eigenvalues of $H(k)$ are $E_\pm(k) = \pm|h(k)|$. tbkit computes them
# along a path in $k$:

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout='constrained', sharey=True)
ks = np.linspace(-np.pi, np.pi, 201)
for ax, (v, w) in zip(axes, [(1., 0.5), (1., 1.), (0.5, 1.)]):
    ax.plot(ks, models.ssh(v, w).get_bands(ks[:, None]), color='C0')
    ax.set_title(f'$v = {v}$, $w = {w}$', fontsize=12)
    ax.set_xlabel('$k$')
    ax.set_xticks([-np.pi, 0., np.pi], [r'$-\pi$', '0', r'$\pi$'])
axes[0].set_ylabel('$E$')
plt.show()

# %% [markdown]
# The first and the last chain have **the same bands**. Nothing in the
# energies of an infinite chain tells them apart.
#
# ### Exercise 2: the gap
#
# Find the gap between the two bands, for any $v, w \geq 0$. At which $k$ is
# it, and when does it close?

# %%
def gap(v, w):
    '''Energy gap between the two bands of the SSH chain.'''
    ### BEGIN SOLUTION
    # |v + w e^{-ik}| is smallest at k = pi, where the two terms are opposite
    return 2. * abs(v - w)
    ### END SOLUTION

# %%
# Check of exercise 2
for v, w in [(1., 0.5), (0.5, 1.), (1., 1.), (0.2, 1.7), (1.3, 0.)]:
    en = models.ssh(v, w).mesh_bands(nk=200)
    exact = en[:, 1].min() - en[:, 0].max()
    answer = gap(v, w)
    assert not (exact > 1e-8 and abs(2. * answer - exact) < 1e-8), (
        'Half of it is missing: the gap goes from the lower band to the upper one.')
    assert abs(answer - exact) < 1e-8, f'gap({v}, {w}) should be {exact:.3f}, not {answer:.3f}.'
print('Exercise 2: correct.')

# %% [markdown]
# ## 3. The winding number
#
# The two chains differ in their **eigenstates**, which depend on the phase
# of $h(k)$. Follow $h(k)$ in the complex plane while $k$ crosses the
# Brillouin zone: it draws a closed loop.

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout='constrained', sharex=True, sharey=True)
for ax, (v, w) in zip(axes, [(1., 0.5), (1., 1.), (0.5, 1.)]):
    h = np.array([models.ssh(v, w).get_ham([k])[0, 1] for k in ks])
    ax.plot(h.real, h.imag, color='C0')
    ax.plot(0., 0., 'o', color='C3')
    ax.set_title(f'$v = {v}$, $w = {w}$', fontsize=12)
    ax.set_xlabel(r'Re $h$')
    ax.set_aspect('equal')
axes[0].set_ylabel(r'Im $h$')
plt.show()

# %% [markdown]
# The gap closes when the loop touches the origin (red). As long as the gap
# stays open, the loop cannot cross the origin, so **the number of times it
# goes around the origin cannot change**. This integer is the winding number
# $\nu$.
#
# ### Exercise 3: count the turns
#
# Compute $\nu$ numerically: sample $h(k)$ over the Brillouin zone, follow
# its phase, and divide the total change of phase by $2\pi$. Count the turns
# as positive, whatever their direction.
#
# *Useful functions:* `np.angle` gives a phase in $(-\pi, \pi]$, and
# `np.unwrap` removes the jumps of $2\pi$.

# %%
def winding(v, w, nk=400):
    '''Number of turns of h(k) around the origin, for v != w.'''
    ### BEGIN SOLUTION
    k = np.linspace(-np.pi, np.pi, nk + 1)  # both ends: the loop is closed
    phase = np.unwrap(np.angle(v + w * np.exp(-1j * k)))
    return round(abs(phase[-1] - phase[0]) / (2. * np.pi))
    ### END SOLUTION

# %%
# Check of exercise 3
for v, w in [(1., 0.5), (0.5, 1.), (0.9, 1.), (1., 0.9), (0.2, 1.7), (1.7, 0.2)]:
    exact = abs(models.ssh(v, w).berry_phase(0, positions=False)) / np.pi
    answer = winding(v, w)
    assert answer > -1e-6, 'Count the turns as positive.'
    assert abs(answer - round(answer)) < 1e-6, (
        f'winding({v}, {w}) = {answer:.4f} is not an integer: does your loop close?')
    assert abs(answer - exact) < 1e-6, f'winding({v}, {w}) should be {exact:.0f}, not {answer:.0f}.'
print('Exercise 3: correct.')

# %% [markdown]
# The check used another quantity, the **Zak phase**: the Berry phase of the
# lower band across the Brillouin zone. With both sites of a cell placed at
# the same point, it is $\pi\nu$ (modulo $2\pi$):

# %%
for v, w in [(1., 0.5), (0.5, 1.)]:
    zak = models.ssh(v, w).berry_phase(0, positions=False)
    print(f'v = {v}, w = {w}: Zak phase = {abs(zak) / np.pi:.3f} pi')

# %% [markdown]
# **Think about it.** In an infinite chain, you could just as well call
# $(b_n, a_{n+1})$ the unit cell. This swaps $v$ and $w$, hence $\nu = 0$ and
# $\nu = 1$. So what does $\nu$ really tell? The next section answers: the
# *end* of a chain decides which cell to use, the one that is not cut.
#
# ## 4. Open chains: the edge states
#
# Now cut the chain, keeping whole cells $(a_n, b_n)$, and follow the energies
# from $v = 0$ to $v = 2w$.

# %%
n_cells = 20
vs = np.linspace(0., 2., 81)
energies = []
for v in vs:
    chain = finite_system(models.ssh(v, 1.), n_cells)
    chain.get_ham()
    chain.get_eig()
    energies.append(np.sort(chain.en.real))
fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
ax.plot(vs, energies, color='C0', lw=0.8)
ax.axvline(1., color='k', ls=':')
ax.set_xlabel('$v/w$')
ax.set_ylabel('$E/w$')
ax.set_title(f'Open chain of {n_cells} cells')
plt.show()

# %% [markdown]
# For $v < w$, two states sit at zero energy, inside the gap.
#
# ### Exercise 4: from the bulk to the edge
#
# Write a function that counts the states of an open chain **inside the bulk
# gap**. Build the chain with `finite_system` as above. Then compare the
# result with your winding number: this is the *bulk-boundary
# correspondence*.

# %%
def count_edge_states(v, w, n_cells):
    '''Number of states of an open SSH chain inside the bulk gap.'''
    ### BEGIN SOLUTION
    chain = finite_system(models.ssh(v, w), n_cells)
    chain.get_ham()
    chain.get_eig()
    # the bands start at -|v - w| and +|v - w|
    return int(np.sum(np.abs(chain.en) < abs(v - w)))
    ### END SOLUTION

# %%
# Check of exercise 4
for v, w in [(1., 0.5), (0.5, 1.), (0.8, 1.), (1., 0.8), (0.3, 2.)]:
    answer = count_edge_states(v, w, 30)
    zak = abs(models.ssh(v, w).berry_phase(0, positions=False))
    exact = 2 * round(zak / np.pi)
    assert answer == exact, (
        f'count_edge_states({v}, {w}, 30) should be {exact}, not {answer}. '
        'The gap goes from -|v - w| to |v - w|.')
print('Exercise 4: correct. The number of edge states is twice the winding number.')

# %% [markdown]
# **Think about it.** Try `count_edge_states(0.9, 1., 5)`. Why does it
# disagree with the winding number? How long must the chain be? (The next
# exercise helps.)
#
# ## 5. The shape of an edge state
#
# ### Exercise 5: solve for the zero mode
#
# Look for a state of zero energy at the left end of a long chain. Write
# $H\psi = 0$ on the sites $b_n$: it relates $\psi_{a,n+1}$ to $\psi_{a,n}$.
# On the first site, $a_0$, it fixes $\psi_{b,0}$.
#
# Return the normalized state as an array of length `2 * n_cells`, in the
# order $a_0, b_0, a_1, b_1, \dots$

# %%
def left_edge_state(v, w, n_cells):
    '''Zero mode at the left end of an SSH chain, for v < w.'''
    ### BEGIN SOLUTION
    # On b_n: v psi_{a,n} + w psi_{a,n+1} = 0. On a_0: v psi_{b,0} = 0, and
    # then every psi_{b,n} vanishes.
    psi = np.zeros(2 * n_cells)
    psi[::2] = (-v / w) ** np.arange(n_cells)
    return psi / np.linalg.norm(psi)
    ### END SOLUTION

# %%
# Check of exercise 5
for v, w, n_cells in [(0.5, 1., 20), (0.7, 1., 30), (0.4, 1.5, 12)]:
    psi = np.asarray(left_edge_state(v, w, n_cells))
    assert psi.shape == (2 * n_cells,), f'The state must have {2 * n_cells} components.'
    assert abs(np.linalg.norm(psi) - 1.) < 1e-10, 'Normalize the state.'
    assert np.allclose(psi[1::2], 0.), 'The zero mode of the left end vanishes on the sites b.'
    chain = finite_system(models.ssh(v, w), n_cells)
    chain.get_ham()
    # H psi = 0, except at the far end, where psi is exponentially small
    residual = np.linalg.norm(chain.ham @ psi)
    assert residual < 1.01 * v * (v / w) ** (n_cells - 1), (
        f'H psi is not zero (its norm is {residual:.2g}): check the ratio psi_a(n+1) / psi_a(n).')
print('Exercise 5: correct.')

# %% [markdown]
# The state lives on one sublattice and shrinks by $-v/w$ from one cell to
# the next, so it decays over $\xi = 1/\ln(w/v)$ cells. In a finite chain the
# left and right states overlap a little: the true eigenstates are their sum
# and their difference, at energies $\pm\varepsilon$ with
# $\varepsilon \propto (v/w)^N$. Both statements can be checked:

# %%
v, w, n_cells = 0.5, 1., 20
chain = finite_system(models.ssh(v, w), n_cells)
chain.get_ham()
chain.get_eig(eigenvec=True)
mode = chain.rn[:, np.argmin(np.abs(chain.en))]
n = np.arange(n_cells)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
axes[0].semilogy(n, np.abs(mode[::2]) ** 2, 'o', label='sites $a$')
axes[0].semilogy(n, np.abs(mode[1::2]) ** 2, 's', label='sites $b$')
axes[0].semilogy(n, 0.5 * (1. - (v / w) ** 2) * (v / w) ** (2 * n), 'k-', lw=0.8,
                 label=r'$\propto (v/w)^{2n}$')
axes[0].set_xlabel('cell $n$')
axes[0].set_ylabel(r'$|\psi|^2$')
axes[0].legend()

lengths = np.arange(2, 21)
splitting = []
for length in lengths:
    chain = finite_system(models.ssh(v, w), int(length))
    chain.get_ham()
    chain.get_eig()
    splitting.append(np.abs(chain.en).min())
axes[1].semilogy(lengths, splitting, 'o', label='numerics')
axes[1].semilogy(lengths, w * (1. - (v / w) ** 2) * (v / w) ** lengths, 'k-', lw=0.8,
                 label=r'$w(1 - v^2/w^2)(v/w)^N$')
axes[1].set_xlabel('number of cells $N$')
axes[1].set_ylabel(r'$\varepsilon$')
axes[1].legend()
plt.show()

# %% [markdown]
# ## 6. What protects the edge states?
#
# The hoppings only connect $a$ to $b$. Let $\Gamma$ be the diagonal matrix
# with $+1$ on the sites $a$ and $-1$ on the sites $b$. Then
#
# $$\Gamma H \Gamma = -H .$$
#
# This is **chiral symmetry**. If $\psi$ has energy $E$, then $\Gamma\psi$ has
# energy $-E$: the levels come in pairs, and a lone state at one end has no
# partner to pair with, so it is stuck at $E = 0$.
#
# ### Exercise 6: test the symmetry
#
# Write a function that takes the Hamiltonian of an open chain, a real or
# complex array in the order $a_0, b_0, a_1, b_1, \dots$, and says if it has
# chiral symmetry. Before running the check, guess: does disorder in the
# hoppings break it? Does disorder in the site energies?

# %%
def is_chiral(ham):
    '''True if Gamma H Gamma = -H, to a tolerance of 1e-10.'''
    ### BEGIN SOLUTION
    sign = np.ones(len(ham))
    sign[1::2] = -1.
    # (Gamma H Gamma)_ij = sign_i H_ij sign_j
    return bool(np.allclose(sign[:, None] * ham * sign, -ham, rtol=0., atol=1e-10))
    ### END SOLUTION

# %%
# Check of exercise 6
def disordered_chain(v, w, n_cells, hopping=0., onsite=0.):
    '''Open chain with random hoppings and/or random site energies.'''
    chain = finite_system(models.ssh(v, w), n_cells)
    chain.set_hopping_dis(hopping)
    chain.set_onsite_dis(onsite)
    chain.get_ham()
    return chain

clean = disordered_chain(0.5, 1., 10).ham.toarray()
assert is_chiral(clean), 'The clean chain has chiral symmetry.'
assert is_chiral(disordered_chain(0.5, 1., 10, hopping=0.4).ham.toarray()), (
    'Random hoppings still connect a to b only: the symmetry holds.')
assert not is_chiral(disordered_chain(0.5, 1., 10, onsite=0.4).ham.toarray()), (
    'Random site energies are on the diagonal of H, which must vanish.')
second_neighbours = clean.copy()
second_neighbours[0, 2] = second_neighbours[2, 0] = 0.1
assert not is_chiral(second_neighbours), (
    'A hopping from a to a breaks the symmetry too: test all of H, not only its diagonal.')
print('Exercise 6: correct.')

# %% [markdown]
# See what each kind of disorder does to the edge states. Each point is an
# average over 50 random chains of the energy $|E|$ closest to zero.

# %%
np.random.seed(0)
strengths = np.linspace(0., 0.4, 9)
fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
for kind in ('hopping', 'onsite'):
    mean = []
    for strength in strengths:
        lowest = []
        for _ in range(50):
            chain = disordered_chain(0.5, 1., 20, **{kind: strength})
            chain.get_eig()
            lowest.append(np.abs(chain.en).min())
        mean.append(np.mean(lowest))
    ax.plot(strengths, mean, 'o-', label=f'{kind} disorder')
ax.set_xlabel('disorder strength')
ax.set_ylabel('mean $|E|$ of the state closest to zero')
ax.legend()
plt.show()

# %% [markdown]
# Disorder in the hoppings leaves the edge states at zero energy. Disorder in
# the site energies breaks the symmetry and moves them at once, even when the
# bulk gap stays open.
#
# ## Summary
#
# | | $v > w$ | $v < w$ |
# |---|---|---|
# | bulk bands | gap $2(v - w)$ | gap $2(w - v)$ |
# | winding number | 0 | 1 |
# | chain ends on | a strong bond | a weak bond |
# | edge states | none | one per end, at $E = 0$ |
#
# The winding number changes only if the gap closes, or if chiral symmetry is
# broken.
#
# ## To go further
#
# * Add one site to the chain, so that it has an odd number of sites. How many
#   zero modes are there for $v < w$? For $v > w$? At which end?
# * Join two chains, one with $v < w$ and one with $v > w$. Where is the zero
#   mode? The gallery has [a chain with such a defect](https://cpoli.github.io/tbkit/api/gallery/topology/plot_ssh_model.html).
# * The Zak phase also gives the position of the electrons inside the cell:
#   see [the Zak phase example](https://cpoli.github.io/tbkit/api/gallery/topology/plot_zak_phase.html).
#
# **References**
#
# * W. P. Su, J. R. Schrieffer and A. J. Heeger, *Solitons in Polyacetylene*,
#   Phys. Rev. Lett. 42, 1698 (1979).
# * J. Zak, *Berry's phase for energy bands in solids*, Phys. Rev. Lett. 62,
#   2747 (1989).
# * J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological
#   Insulators*, Springer (2016), chapter 1, [arXiv:1509.02295](https://arxiv.org/abs/1509.02295).
