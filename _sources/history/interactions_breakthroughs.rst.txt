Breakthroughs in Flat Bands and Interactions
============================================

Flat bands from lattice geometry and from a moiré twist, the Hubbard model
and magnetic order in mean field, from spin waves to altermagnets, density
waves and electron crystals, its exact solution in one dimension and the
fractional Chern insulator of a flat Chern band, and superconductivity from
the BCS gap equation to chiral p-wave pairing, Kitaev's Majorana chain, the
nanowires that realize it, and the superfluid weight of flat bands. It traces the ideas
behind :mod:`tbkit.lattices`, :mod:`tbkit.moire`, :mod:`tbkit.meanfield`,
:mod:`tbkit.manybody` and :mod:`tbkit.bdg`.

.. contents:: Timeline
   :local:
   :depth: 1

1930/1952 -- Spin Waves
-------------------------

F. Bloch showed in 1930 that the lowest excitations of a ferromagnet are not
single reversed spins but waves of them. An antiferromagnet is harder: its
ordered state is not an eigenstate of the Heisenberg model, and the waves
change the ground state itself. P. W. Anderson and R. Kubo solved it in 1952
by expanding in the fluctuations of the spins. Turning all the moments
together costs nothing, so the energy vanishes linearly with the wave
vector; on a lattice of spins 1/2 with :math:`z` neighbours and exchange
:math:`J`,

.. math::

   \omega(\mathbf q) = \frac{zJ}{2}\sqrt{1 - |\gamma(\mathbf q)|^2}\, ,\qquad
   \gamma(\mathbf q) = \frac1z\sum_n e^{i\mathbf q\cdot\mathbf d_n}\, .

The same waves come out of the electrons. At half filling and strong
repulsion the Hubbard model (1963, below) has :math:`J = 4t^2/U`, and the
spin waves are the poles of its transverse spin response around the
mean-field order, as Schrieffer, Wen and Zhang worked out for the cuprates
in 1989.

*Implementation:* :func:`tbkit.screening.spin_susceptibility` computes the
spin response in the random-phase approximation around the order found by
:func:`tbkit.meanfield.hartree_fock`.

*References:* F. Bloch, "Zur Theorie des Ferromagnetismus," Z. Phys. 61,
206-219 (1930); P. W. Anderson, "An approximate quantum theory of the
antiferromagnetic ground state," Phys. Rev. 86, 694-701 (1952); R. Kubo,
"The spin-wave theory of antiferromagnetics," Phys. Rev. 87, 568-580 (1952);
J. R. Schrieffer, X. G. Wen, and S. C. Zhang, "Dynamic spin fluctuations and
the bag mechanism of high-:math:`T_c` superconductivity," Phys. Rev. B 39,
11663-11679 (1989).

*Example:* ``examples/screening/plot_spin_waves.py`` follows the poles of the
spin response of the honeycomb antiferromagnet and confirms that they
approach the Heisenberg spin waves as :math:`U` grows: within 8% at
:math:`U = 16t`, less than half the deviation at :math:`U = 8t`.

.. minigallery:: ../../examples/screening/plot_spin_waves.py

1955 -- The Peierls Instability
-------------------------------------

R. Peierls noticed, while preparing his book on solids, that a
one-dimensional metal cannot be stable: displacing its atoms with the
wave vector :math:`2k_F` opens a gap at the Fermi level, and at small
displacements the electrons gain more than the springs cost. For a
half-filled chain with hoppings :math:`t(1 - \beta s)` and springs
:math:`K`, the bonds alternate, and the gap

.. math::

   E_g = \frac{16t}{e}\, e^{-1/\lambda}\, ,\qquad
   \lambda = \frac{4t\beta^2}{\pi K}\, ,

has the essential singularity that BCS (1957, below) found two years
later for the superconductor, with the same ratio of the gap to the
transition temperature. W. P. Su, J. R. Schrieffer and A. J. Heeger took
the model to polyacetylene in 1979, where the boundary between the two
patterns of bonds is a mobile soliton that carries a level in the middle
of the gap.

*Implementation:* :func:`tbkit.meanfield.electron_lattice` relaxes the
atoms of any :class:`~tbkit.kspace.KSpace` model whose hoppings depend on
the lengths of the bonds, with or without interactions, at any
temperature.

*References:* R. E. Peierls, *Quantum Theory of Solids* (Oxford
University Press, 1955). W. P. Su, J. R. Schrieffer, and A. J. Heeger,
"Solitons in Polyacetylene," Phys. Rev. Lett. 42, 1698-1701 (1979).

*Example:* ``examples/correlations/plot_peierls_instability.py`` finds
the dimerization from random displacements, its gap within 2% of the
weak-coupling law, its melting near :math:`E_g/3.53`, and the soliton of a
ring of 121 atoms, of profile :math:`\tanh(x\delta/a)`, with one level at
the middle of the gap.

.. minigallery:: ../../examples/correlations/plot_peierls_instability.py

1957 -- BCS Theory and the Self-Consistent Gap Equation
-------------------------------------------------------------

J. Bardeen, L. N. Cooper and J. R. Schrieffer explained superconductivity
by a condensate of Cooper pairs, whose gap solves a self-consistent *gap
equation*, :math:`1 = \frac{V}{N}\sum_{\mathbf{k}}\tanh(E_{\mathbf{k}}/2T)/2E_{\mathbf{k}}`.
At weak coupling its solution is universal: :math:`\Delta(T)` vanishes
as :math:`\sqrt{1-T/T_c}` at :math:`T_c`, with :math:`\Delta(0) =
1.764\,k_BT_c` for every material. In real space (de Gennes, 1966,
below) it becomes the self-consistency of the gap site by site,
:math:`\Delta_i = V\langle c_{i\downarrow}c_{i\uparrow}\rangle`.

*Implementation:* :func:`tbkit.bdg.s_wave_gap` (real-space s-wave gap
equation, uniform or site-dependent attraction, any temperature).

*References:* J. Bardeen, L. N. Cooper, and J. R. Schrieffer, "Theory of
Superconductivity," Phys. Rev. 108, 1175-1204 (1957).

*Example:* ``examples/superconductivity/plot_bcs_gap_equation.py``
confirms, on a clean :math:`12\times12` torus, a uniform real-space gap
equal to the k-space BCS solution at every temperature, a :math:`T_c`
(from the linear vanishing of :math:`\Delta^2`) within 1% of the
linearized gap equation, :math:`\Delta(0)/T_c = 1.764` to 2%, and the
proximity effect of a half-superconducting chain.

.. minigallery:: ../../examples/superconductivity/plot_bcs_gap_equation.py

1960/1962 -- Spin-Density Waves
--------------------------------------

A. W. Overhauser showed that, in the Hartree-Fock approximation, the
paramagnetic state of an electron gas is never the ground state: a static
modulation of the spin, a *spin-density wave*, always lowers the energy.
On a lattice the clearest case is a nested Fermi surface. For the
half-filled square lattice, the wave vector :math:`(\pi, \pi)` maps the
Fermi surface onto itself, and any repulsion :math:`U` opens a gap
:math:`2\Delta` that solves

.. math::

   \frac{1}{U} = \frac{1}{N}\sum_{\mathbf{k}}
   \frac{1}{2\sqrt{\varepsilon_{\mathbf{k}}^2 + \Delta^2}}\, ,

the gap equation of BCS (1957 above) with a repulsion. A repulsion
:math:`V` between neighbours favours the charge-density wave of the same
wave vector instead; in mean field the two exchange at :math:`U = 4V`.

*Implementation:* :func:`tbkit.meanfield.hartree_fock`, the mean field of
an infinite crystal on a k-mesh, with on-site and extended interactions;
:func:`tbkit.moire.supercell` for the cell of the order and
:func:`tbkit.moire.unfold` for its bands in the original Brillouin zone.

*References:* A. W. Overhauser, "Giant Spin Density Waves," Phys. Rev.
Lett. 4, 462 (1960); A. W. Overhauser, "Spin Density Waves in an Electron
Gas," Phys. Rev. 128, 1437 (1962); B. Chattopadhyay and D. M. Gaitonde,
"Phase diagram of the half-filled extended Hubbard model in two
dimensions," arXiv:cond-mat/9703213 (the boundary :math:`U = 4V`).

*Example:* ``examples/correlations/plot_spin_and_charge_density_waves.py``
confirms the gap equation to :math:`10^{-6}` from :math:`U = 1.5t` to
:math:`8t`, equal energies of the two waves at :math:`V = U/4` and the
order of their energies on either side, and the jump of the charge
correlations at the same :math:`V` in the exact ground state of eight
sites, whose energy is below the Hartree-Fock one.

.. minigallery:: ../../examples/correlations/plot_spin_and_charge_density_waves.py

1963 -- The Hubbard Model
--------------------------------

J. Hubbard -- with M. Gutzwiller and J. Kanamori, the same year --
reduced interacting electrons in narrow bands to their bare bones:
hopping between neighbouring sites, and a repulsion :math:`U` between
two electrons on the same site,

.. math::

   H = \sum_{\langle ij\rangle\sigma} t\,c^\dagger_{i\sigma}c_{j\sigma}
       + U\sum_i n_{i\uparrow}n_{i\downarrow}\, .

It is the reference model of itinerant magnetism and of the Mott
insulator, and, doped, a candidate model of high-temperature
superconductivity. Its simplest approximation lets each spin move in the
mean density of the other (unrestricted Hartree-Fock). On graphene
flakes it predicts magnetic zigzag edges, each edge ferromagnetic and
neighbouring edges opposite (Fujita et al. 1996; Son, Cohen and Louie
2006).

*Implementation:* :func:`tbkit.meanfield.hubbard_mean_field`, the
self-consistent collinear mean field of any *System* Hamiltonian, at zero
or finite temperature.

*References:* J. Hubbard, "Electron Correlations in Narrow Energy Bands,"
Proc. R. Soc. Lond. A 276, 238-257 (1963); M. C. Gutzwiller, Phys. Rev.
Lett. 10, 159 (1963); J. Kanamori, Prog. Theor. Phys. 30, 275 (1963);
M. Fujita, K. Wakabayashi, K. Nakada, and K. Kusakabe, J. Phys. Soc.
Jpn. 65, 1920 (1996).

*Example:* ``examples/correlations/plot_hubbard_edge_magnetism.py``
confirms that a 216-site zigzag hexagon at :math:`U = 2|t|` has every
outer edge atom magnetized, up on one sublattice and down on the other,
with a total :math:`S_z = 0`; and that a finite flake needs :math:`U` above
a threshold that shrinks as its edges get longer.

.. minigallery:: ../../examples/correlations/plot_hubbard_edge_magnetism.py

1966 -- The Bogoliubov-de Gennes Equations
-----------------------------------------------

N. N. Bogoliubov (1958) diagonalized the BCS Hamiltonian with
quasiparticles that are part electron, part hole. P.-G. de Gennes
(1966) wrote the same mean field site by site: a quasiparticle is a
two-component wave function :math:`(u_i, v_i)` solving

.. math::

   \begin{pmatrix} h - \mu & \Delta \\ \Delta^\dagger & -(h - \mu)^T\end{pmatrix}
   \begin{pmatrix} u \\ v\end{pmatrix} = E\begin{pmatrix} u \\ v\end{pmatrix}\, ,

with a spectrum symmetric about zero (particle-hole symmetry) and a
pairing potential :math:`\Delta_i` free to vary in space. On a clean
lattice it gives back :math:`E_{\mathbf{k}} = \pm\sqrt{\xi_{\mathbf{k}}^2 +
|\Delta|^2}`; its reach is everything else -- vortices, interfaces,
disorder, the proximity effect, and junctions. In a normal region between
two superconductors an electron is Andreev-reflected as a hole at each
interface (A. F. Andreev, 1964), and the round trips quantize into
*Andreev bound states* inside the gap (de Gennes and Saint-James, 1963);
with no normal region and a phase difference :math:`\varphi`, one bound
state sits at :math:`\Delta|\cos(\varphi/2)|` (Kulik and Omelyanchuk,
1977) and carries the Josephson current. The same equations, with
self-consistency, give the real-space gap equation of the BCS entry
above, and, with p-wave pairing, the Majorana modes below.

*Implementation:* :func:`tbkit.bdg.bdg_ham` (real-space BdG matrix of any
Hamiltonian and pairing), :func:`~tbkit.bdg.pairing_s_wave` and
:func:`~tbkit.bdg.pairing_bonds`, :func:`~tbkit.bdg.particle_hole` (the
symmetry :math:`\tau_x\mathcal{K}`), and :func:`~tbkit.bdg.bdg_kspace` for
the Bloch form.

*References:* N. N. Bogoliubov, "On a new method in the theory of
superconductivity," Nuovo Cimento 7, 794-805 (1958); P.-G. de Gennes,
*Superconductivity of Metals and Alloys* (Benjamin, 1966); P.-G. de
Gennes and D. Saint-James, "Elementary excitations in the vicinity of a
normal metal-superconducting metal contact," Phys. Lett. 4, 151-152
(1963); A. F. Andreev, Sov. Phys. JETP 19, 1228-1231 (1964); I. O. Kulik
and A. N. Omel'yanchuk, Sov. J. Low Temp. Phys. 3, 459 (1977).

*Example:* ``examples/superconductivity/plot_bogoliubov_de_gennes_equations.py``
confirms the BCS spectrum :math:`\pm\sqrt{\xi_k^2+\Delta^2}` and the
particle-hole symmetry of an s-wave ring, an Andreev level within 2% of
:math:`\Delta|\cos(\varphi/2)|` at a phase jump between two 200-site
superconductors, and subgap de Gennes-Saint-James states that multiply,
and sink towards zero energy, as a normal region grows from 0 to 200
sites.

.. minigallery:: ../../examples/superconductivity/plot_bogoliubov_de_gennes_equations.py

1966/1991-1992 -- Nagaoka and Mielke-Tasaki Flat-Band Ferromagnetism
----------------------------------------------------------------------------

Can the Hubbard repulsion alone make a ferromagnet? Aligned spins never
share a site, but aligning them costs kinetic energy, and mean-field
(Stoner) arguments are unreliable. Y. Nagaoka (1966) gave the first
rigorous case: at :math:`U = \infty`, with exactly one electron fewer
than sites, the ground state is the saturated ferromagnet, which lets
the hole move most freely. A. Mielke (1991-1992) found a second one at
*finite* :math:`U`: on line graphs such as the kagome lattice the lowest
band is exactly flat, and filled with electrons of one spin it costs no
kinetic energy over any other filling and no interaction energy at all
-- a ferromagnetic ground state for every :math:`U > 0`, unique when the
band is exactly filled. H. Tasaki (1992) built a family of decorated
lattices with the same property, and later (1995) proved that the
ferromagnet survives when the flat band is bent into a nearly flat one,
provided :math:`U` is large compared with its width. Flat bands have been
the main route to itinerant ferromagnetism in lattice models since,
and Lieb's ferrimagnet (1989, below) is their bipartite cousin.

*Implementation:* :func:`tbkit.lattices.kagome` on a torus
(:class:`~tbkit.system.System` with ``periodic=True``) and
:func:`tbkit.meanfield.hubbard_mean_field`, started from a saturated or a
paramagnetic density.

*References:* Y. Nagaoka, "Ferromagnetism in a Narrow, Almost Half-Filled
s Band," Phys. Rev. 147, 392-405 (1966); A. Mielke, "Ferromagnetic ground
states for the Hubbard model on line graphs," J. Phys. A 24, L73-L77
(1991); A. Mielke, "Exact ground states for the Hubbard model on the
Kagome lattice," J. Phys. A 25, 4335-4345 (1992); H. Tasaki,
"Ferromagnetism in the Hubbard models with degenerate single-electron
ground states," Phys. Rev. Lett. 69, 1608-1611 (1992); H. Tasaki,
"Ferromagnetism in Hubbard Models," Phys. Rev. Lett. 75, 4678-4681
(1995).

*Example:* ``examples/correlations/plot_flat_band_ferromagnetism.py``
confirms, by exact diagonalization of square clusters with one hole,
the saturated ferromagnet above :math:`U_c = 18.58|t|` (4 sites) and
:math:`51.8|t|` (6 sites) and at :math:`U = 1000|t|` on 9 sites; on a
48-site kagome torus, a mean-field ground state of spin 17/2 and energy
:math:`-2t` per electron for every :math:`U` down to :math:`0.01t`; and,
with a second-neighbour hopping, a threshold proportional to the width
of the band, :math:`U_c \approx 3.46\,W`.

.. minigallery:: ../../examples/correlations/plot_flat_band_ferromagnetism.py

1968 -- Lieb and Wu: the Exact Solution of the Hubbard Chain
-------------------------------------------------------------------

E. H. Lieb and F. Y. Wu solved the one-dimensional Hubbard model exactly,
by the Bethe ansatz, five years after it was proposed. At half filling
the ground-state energy per site is an integral over Bessel functions,
:math:`E_0/N = -4|t|\int_0^\infty J_0(\omega)J_1(\omega)\,d\omega/
[\omega(1+e^{\omega U/2|t|})]`, from :math:`-4|t|/\pi` for free electrons to
the Heisenberg chain at large *U*. The charge gap that follows from it is
positive for every :math:`U > 0`: the half-filled chain is a Mott
insulator however weak the repulsion, with no Mott transition at a
finite *U*, exponentially small gap at weak coupling and
:math:`\Delta \to U - 4|t|` at strong coupling. It remains the benchmark
of every approximate treatment of the Hubbard model, mean field first.

*Implementation:* :func:`tbkit.manybody.exact_diagonalization` (sparse
Fock-space Hamiltonian of any cluster, Lanczos), on rings from
:meth:`tbkit.kspace.KSpace.finite_ham` with ``twist`` for closed-shell
boundary conditions.

*References:* E. H. Lieb and F. Y. Wu, "Absence of Mott Transition in an
Exact Solution of the Short-Range, One-Band Model in One Dimension,"
Phys. Rev. Lett. 20, 1445-1448 (1968).

*Example:* ``examples/correlations/plot_lieb_wu_hubbard_chain.py``
confirms, by exact diagonalization of rings of 6 to 12 sites (up to
853776 states) extrapolated in :math:`1/L^2`, the Lieb-Wu energy per site
within 0.5% at :math:`U = 0, 2, 4, 8|t|`; and, fitted in powers of
:math:`1/L`, the charge gap within 0.5% at :math:`U = 8|t|` and
:math:`16|t|`.

.. minigallery:: ../../examples/correlations/plot_lieb_wu_hubbard_chain.py

1973/1988 -- Frustration and the 120-Degree Order of the Triangular Antiferromagnet
-------------------------------------------------------------------------------------------

On a triangle, three antiparallel spins cannot all be satisfied. G.
Wannier (1950) showed that the Ising triangular antiferromagnet never
orders; P. W. Anderson (1973) proposed that the quantum Heisenberg one is
a resonating-valence-bond spin liquid; D. A. Huse and V. Elser (1988), and
later numerical work, found that it orders after all, *non-collinearly*:
the moments of the three sublattices point 120 degrees apart, with zero
total moment. Frustration has remained the main route to spin liquids,
and the half-filled triangular Hubbard model its simplest itinerant
version.

*Implementation:* :func:`tbkit.meanfield.hubbard_mean_field_noncollinear`
(spin-rotation invariant Hartree-Fock: the whole onsite spin density
matrix, moments in any direction, spin-orbit Hamiltonians accepted; with
moments along :math:`z` it reduces to
:func:`~tbkit.meanfield.hubbard_mean_field`).

*References:* G. H. Wannier, Phys. Rev. 79, 357 (1950); P. W. Anderson,
"Resonating valence bonds: A new kind of insulator?," Mater. Res. Bull. 8,
153-160 (1973); D. A. Huse and V. Elser, Phys. Rev. Lett. 60, 2531
(1988); H. R. Krishnamurthy, C. Jayaprakash, S. Sarker, and W. Wenzel,
Phys. Rev. Lett. 64, 950 (1990).

*Example:* ``examples/correlations/plot_noncollinear_120_degree_order.py``
confirms the 120-degree state from random starts (neighbouring moments at
:math:`\cos = -1/2`, zero total moment, coplanar), below the collinear
up-up-down state, and the Heisenberg limit :math:`-1.5\,t^2/U` (versus
:math:`-\frac43t^2/U`) per bond at :math:`U = 40t`.

.. minigallery:: ../../examples/correlations/plot_noncollinear_120_degree_order.py

1989 -- Lieb's Theorem and Flat-Band Lattices
----------------------------------------------------

E. Lieb proved one of the few rigorous, non-perturbative results
about the many-body Hubbard problem: on a bipartite lattice with unequal
numbers of sites on its two sublattices :math:`A` and :math:`B`, the
half-filled ground state has total spin exactly
:math:`S = \bigl||A|-|B|\bigr|/2`, for *any* repulsion :math:`U>0` --
ferrimagnetic order, with a net moment, derived without approximation.
The lattice Lieb used to prove it -- a square lattice with an extra site
at the midpoint of every bond, so three sites per unit cell split two-to-one
between the sublattices -- turns out to have an exactly flat (dispersionless) single-particle
band already at the *noninteracting* level, from destructive interference
confining an eigenstate to a single 4-site plaquette with zero amplitude
everywhere else; the kagome lattice shares the same flat-band mechanism
on a different geometry. A flat band's macroscopic, noninteracting
degeneracy is exactly the extreme limit in which arbitrarily weak
interactions dominate -- the underlying reason flat-band lattices remain
an active route to engineered strong correlation and (on kagome, with
further ingredients) topological flat-band physics.

Both lattices owe their flat band to the same thing -- a unit cell with
more sites than the number of independent ways an electron can leave it:

.. plot::

    import matplotlib.pyplot as plt
    from lattice_figures import plot_lattice
    import tbkit.lattices as lattices

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    plot_lattice(lattices.lieb(), n1=3, n2=3, ax=axes[0],
                      title='Lieb: corner + two edge-centre sites')
    plot_lattice(lattices.kagome(), n1=4, n2=3, ax=axes[1],
                      title='kagome: corner-sharing triangles')

*Implementation:* :func:`tbkit.lattices.lieb` and :func:`tbkit.lattices.kagome`
provide both lattices' unit cells directly, ready for
:class:`~tbkit.kspace.KSpace`; :func:`tbkit.meanfield.hubbard_mean_field`
solves the Hubbard model in mean field, whose lowest-energy solution
obeys Lieb's spin count.

*Example:* ``examples/correlations/plot_lieb_theorem.py`` confirms that
the flat band of the Lieb lattice lives on the :math:`B` sites, and the
ferrimagnetic ground state, :math:`S = ||A|-|B||/2` with opposite moments
on the two sublattices, on tori and open flakes of two sizes at two
values of :math:`U`.

*References:* E. H. Lieb, "Two Theorems on the Hubbard Model," Phys.
Rev. Lett. 62, 1201-1204 (1989).

.. minigallery::
   ../../examples/flat_bands/plot_flat_bands.py
   ../../examples/correlations/plot_lieb_theorem.py

1994 -- The d-Wave Pairing of the Cuprates
----------------------------------------------

The gap of a superconductor can change sign over the Fermi surface.
On a square lattice whose electrons attract each other on neighbouring
sites, the gap of the bonds along :math:`x` and :math:`y` can have
opposite signs, :math:`\Delta(\mathbf{k}) \propto \cos k_x - \cos k_y`,
with four nodes where quasiparticles cost no energy. C. C. Tsuei, J. R.
Kirtley and co-workers showed that the cuprates pair this way with an
experiment on the phase alone: a ring of
:math:`\mathrm{YBa_2Cu_3O_{7-\delta}}` crossing three grains, oriented so
that a *d* wave changes sign once around it, holds a spontaneous *half*
flux quantum.

*Implementation:* :func:`tbkit.bdg.bond_gap` solves the gap equation of
an attraction on any bonds of a :class:`~tbkit.kspace.KSpace` model, and
gives the free energy that decides between the symmetries; its result is
a ``KSpace`` of the quasiparticles.

*References:* C. C. Tsuei, J. R. Kirtley, C. C. Chi, L. S. Yu-Jahnes,
A. Gupta, T. Shaw, J. Z. Sun, and M. B. Ketchen, "Pairing Symmetry and
Flux Quantization in a Tricrystal Superconducting Ring of
:math:`\mathrm{YBa_2Cu_3O_{7-\delta}}`," Phys. Rev. Lett. 73, 593-596
(1994).

*Example:* ``examples/superconductivity/plot_d_wave_pairing.py`` compares
the free energies of the two symmetries against the filling (*d* wave
near half filling, extended *s* wave at low filling), and finds the four
nodes and their linear density of states.

.. minigallery:: ../../examples/superconductivity/plot_d_wave_pairing.py

2000 -- Chiral p-wave Superconductors
---------------------------------------

Spinless electrons in two dimensions can pair in the state
:math:`p_x + ip_y`. N. Read and D. Green showed in 2000 that this
superconductor has two phases. At strong pairing the pairs are ordinary
bound molecules. At weak pairing the phase is topological, with a Chern
number of 1 for its Bogoliubov quasiparticles: a chiral Majorana mode runs
along the edge, and each vortex holds a Majorana zero mode. D. Ivanov showed
in 2001 that exchanging these vortices rotates the ground state among several
degenerate ones. They are non-abelian anyons, the starting point of
topological quantum computing, and Kitaev's chain (2001, below) is the same
idea in one dimension.

*Implementation:* :func:`tbkit.bdg.bdg_kspace` with a complex pairing on the
bonds, whose bands have a :meth:`~tbkit.kspace.KSpace.chern_number` and a
:meth:`~tbkit.kspace.KSpace.surface_spectral_function`;
:func:`tbkit.bdg.bdg_ham` for a finite disk with a vortex.

*References:* N. Read and D. Green, Phys. Rev. B 61, 10267 (2000); D. A.
Ivanov, Phys. Rev. Lett. 86, 268 (2001).

*Example:* ``examples/superconductivity/plot_chiral_p_wave.py`` confirms the
Chern number of each phase and the closing of the gap between them, the edge
mode of the weak-pairing phase, and the zero mode that appears with a vortex,
half in its core and half at the edge.

.. minigallery:: ../../examples/superconductivity/plot_chiral_p_wave.py

2000/2011 -- A Topological Flat Band on the Kagome Lattice
------------------------------------------------------------------

K. Ohgushi, S. Murakami, and N. Nagaosa showed in 2000 that
a canted (non-coplanar) magnetic texture on the kagome lattice, via the
scalar spin chirality its itinerant electrons pick up hopping around
each elementary triangle, acts on those electrons exactly like a
complex nearest-neighbor hopping amplitude :math:`te^{i\phi}` --
breaking time-reversal symmetry with no net magnetic field, the kagome
counterpart of Haldane's honeycomb construction above. That complex
phase gaps the flat band's symmetry-protected touching point with the
lattice's middle band (above), leaving the (no longer exactly flat)
lower band a genuine Chern insulator. Eleven years later, three
independent 2011 papers (Tang, Mei, and Wen; Sun, Gu, Katsura, and Das
Sarma; Neupert, Santos, Chamon, and Mudry) generalized the same idea
into a broader research program: engineer lattice models whose lowest
band is simultaneously *nearly flat* and topologically nontrivial, as a
route to fractional-quantum-Hall-like physics -- a fractional Chern
insulator (2011, below) -- entirely without Landau levels or a net
magnetic field.

*Implementation:* :func:`tbkit.lattices.kagome` with every nearest-neighbor
hopping set to the same complex amplitude :math:`te^{i\phi}` (rather
than the real, uniform :math:`t` used above) via
:meth:`tbkit.kspace.KSpace.set_hopping`; :meth:`~tbkit.kspace.KSpace.chern_number`
and :meth:`~tbkit.kspace.KSpace.berry_curvature` (1982 above) diagnose the
resulting band's topology exactly as for the Haldane model.

*References:* K. Ohgushi, S. Murakami, and N. Nagaosa, "Spin Anisotropy
and Quantum Hall Effect in the Kagome Lattice: Chiral Spin State Based
on a Ferromagnet," Phys. Rev. B 62, R6065-R6068 (2000); E. Tang, J.-W.
Mei, and X.-G. Wen, "High-Temperature Fractional Quantum Hall States,"
Phys. Rev. Lett. 106, 236802 (2011); K. Sun, Z. Gu, H. Katsura, and S.
Das Sarma, "Nearly Flatbands with Nontrivial Topology," Phys. Rev. Lett.
106, 236803 (2011); T. Neupert, L. Santos, C. Chamon, and C. Mudry,
"Fractional Quantum Hall States at Zero Magnetic Field," Phys. Rev.
Lett. 106, 236804 (2011).

*Example:* ``examples/topology/plot_kagome_chern_band.py`` confirms the
flat band and middle band are exactly degenerate at :math:`\Gamma` when
:math:`\phi=0`, confirms a real gap (larger than 0.3t) opens across the
whole Brillouin zone once :math:`\phi\ne0`, and confirms the resulting
three bands' Chern numbers are exactly :math:`-1, 0, +1` -- summing to
zero, as they must.

.. minigallery:: ../../examples/topology/plot_kagome_chern_band.py

2001 -- The Kitaev Chain and Majorana Zero Modes
-------------------------------------------------------

A. Kitaev wrote down the simplest topological superconductor: spinless
fermions on a chain, with nearest-neighbour hopping and p-wave pairing.
In the Bogoliubov-de Gennes description its spectrum is
:math:`\pm\sqrt{(2t\cos k - \mu)^2 + 4|\Delta|^2\sin^2k}`; for
:math:`|\mu| < 2|t|` it is topological, and an open chain binds a
*Majorana* zero mode at each end -- half a fermion, pinned at zero energy
by particle-hole symmetry. Its realization in nanowires is the 2010
entry below.

Kitaev's bulk invariant is the *Majorana number*
:math:`\mathcal{M} = \mathrm{sign}[\mathrm{Pf}A(0)\,\mathrm{Pf}A(\pi)]`, from the
Pfaffians of the Hamiltonian written in Majorana operators at the two
time-reversal-invariant momenta: :math:`-1` when the chain is topological.

*Implementation:* :mod:`tbkit.bdg` -- the real-space BdG Hamiltonian
(:func:`~tbkit.bdg.bdg_ham`, with bond or s-wave pairings), and the BdG
Bloch Hamiltonian (:func:`~tbkit.bdg.bdg_kspace`), whose Berry phase,
open chains and symmetry class follow from the usual **KSpace** tools;
:func:`~tbkit.bdg.majorana_number` (with :func:`~tbkit.bdg.pfaffian`) gives
the Majorana number, and the parity of the Chern number in 2D.

*References:* A. Y. Kitaev, "Unpaired Majorana Fermions in Quantum
Wires," Physics-Uspekhi 44, 131-136 (2001).

*Example:* ``examples/superconductivity/plot_kitaev_chain.py`` confirms
the bulk spectrum, the Berry phase :math:`\pi` and the Majorana number
:math:`-1` for :math:`|\mu| < 2|t|` (0 and :math:`+1` outside), and two zero modes (:math:`|E| \sim 10^{-12}`) at the ends of
an open 40-site chain in the topological phase only.

.. minigallery:: ../../examples/superconductivity/plot_kitaev_chain.py

2007 -- Magnetism of Triangular Graphene Nanoislands
-----------------------------------------------------------

J. Fernández-Rossier and J. J. Palacios asked which graphene flakes are
magnets, and found the answer in their shape. A triangle with zigzag
edges has all three edges on the same sublattice, :math:`A`, and
:math:`N_Z = |A| - |B|` more :math:`A` than :math:`B` sites; the
nearest-neighbour Hamiltonian then has :math:`N_Z` states at exactly
zero energy, all on :math:`A` and concentrated on the edges. At half
filling they hold :math:`N_Z` electrons, which -- like the open shell of
an atom -- align (Hund's rule): the flake carries a spin
:math:`S = N_Z/2` growing with its size, for *any* repulsion :math:`U`,
whereas a hexagonal flake (no zero modes) needs :math:`U` above a
threshold. It is Lieb's theorem (1989) made concrete in a molecule, and
the first proposal of nanographene magnets. Triangulene, the smallest
such flake with :math:`S = 1`, was synthesized on a surface in 2017,
and its larger siblings were seen to be magnetic soon after.

*Implementation:* :meth:`tbkit.graphene.GrapheneLattice.triangle_zigzag`
and :meth:`~tbkit.graphene.GrapheneLattice.hexagon_zigzag` cut the
flakes; :func:`tbkit.meanfield.hubbard_mean_field` solves the Hubbard
model.

*References:* J. Fernández-Rossier and J. J. Palacios, "Magnetism in
Graphene Nanoislands," Phys. Rev. Lett. 99, 177204 (2007); M. Ezawa,
"Metallic graphene nanodisks: Electronic and magnetic properties," Phys.
Rev. B 76, 245415 (2007); N. Pavliček et al., "Synthesis and
characterization of triangulene," Nat. Nanotechnol. 12, 308-311 (2017).

*Example:* ``examples/correlations/plot_triangular_graphene_nanoislands.py``
confirms :math:`N_Z = |A|-|B|` zero modes, all on :math:`A`, and a spin
:math:`S = N_Z/2` at :math:`U = 0.1|t|` and :math:`2|t|` for triangles of
9 to 81 sites; a moment equal, at :math:`U = 0.05|t|`, to half the
zero-mode density (within 0.005); and a 96-site hexagon with no moment at
:math:`U = 0.1|t|`.

.. minigallery:: ../../examples/correlations/plot_triangular_graphene_nanoislands.py

2010 -- Majorana Nanowires
---------------------------------

Kitaev's chain needs spinless fermions with p-wave pairing, which no
material offers. R. M. Lutchyn, J. D. Sau and S. Das Sarma, and
independently Y. Oreg, G. Refael and F. von Oppen, built one from
ordinary parts: a semiconductor nanowire with strong Rashba spin-orbit
coupling, a Zeeman field :math:`V_Z` perpendicular to the spin-orbit
field, and s-wave pairing :math:`\Delta` induced by a nearby
superconductor. The field leaves a single spin-orbit band at the Fermi
level, whose inherited pairing is effectively p-wave, and the wire is
topological once

.. math::

   V_Z^2 > \Delta^2 + \mu_0^2\, ,

:math:`\mu_0` the chemical potential from the band bottom: a Majorana
zero mode is then bound to each end. The zero-bias conductance peaks
reported in InSb wires (Mourik et al., 2012) launched an experimental
search for topological qubits that is still debated -- disorder and
smooth confinement can mimic the signature.

*Implementation:* :class:`tbkit.orbital.OrbitalSystem` with
``spin=True``, :meth:`~tbkit.orbital.OrbitalSystem.set_rashba` and
:meth:`~tbkit.orbital.OrbitalSystem.set_zeeman`, made superconducting by
:func:`tbkit.bdg.bdg_ham` with :func:`~tbkit.bdg.pairing_s_wave`; the
periodic wire (a spinful :class:`~tbkit.kspace.KSpace` through
:func:`~tbkit.bdg.bdg_kspace`) gives :func:`~tbkit.bdg.majorana_number`.

*References:* R. M. Lutchyn, J. D. Sau, and S. Das Sarma, "Majorana
Fermions and a Topological Phase Transition in
Semiconductor-Superconductor Heterostructures," Phys. Rev. Lett. 105,
077001 (2010); Y. Oreg, G. Refael, and F. von Oppen, "Helical Liquids
and Majorana Bound States in Quantum Wires," Phys. Rev. Lett. 105,
177002 (2010); V. Mourik et al., "Signatures of Majorana Fermions in
Hybrid Superconductor-Semiconductor Nanowire Devices," Science 336,
1003-1007 (2012).

*Example:* ``examples/superconductivity/plot_majorana_nanowire.py``
confirms that the real-space and Bloch wires agree, a Majorana number of
:math:`-1` exactly inside :math:`V_Z^2 > \Delta^2 + \mu_0^2` (a 31x31
grid in the phase diagram), and, with :math:`\mu` at the band bottom, a gap that
closes at :math:`V_Z = \Delta` and two states at :math:`|E| < 10^{-10}`
on the outer 20 sites of a 200-site wire beyond it.

.. minigallery:: ../../examples/superconductivity/plot_majorana_nanowire.py

2011 -- Fractional Chern Insulators
-------------------------------------------

Three groups showed in 2011 that the fractional quantum Hall effect does
not need Landau levels. T. Neupert, L. Santos, C. Chamon and C. Mudry,
and D. N. Sheng, Z.-C. Gu, K. Sun and L. Sheng, filled the nearly flat
Chern band of a lattice model (the checkerboard lattice of Sun, Gu,
Katsura and Das Sarma, above) to one third with spinless fermions
repelling on nearest-neighbour bonds, and found by exact
diagonalization on a torus what the Laughlin state at :math:`\nu = 1/3`
gives: three nearly degenerate ground states separated by a gap, which
exchange under the insertion of a flux quantum, so that the Hall
conductance is :math:`e^2/3h`. N. Regnault and B. A. Bernevig named the
state a *fractional Chern insulator*, studied it with the interaction
projected onto the flat band, and showed that its quasiholes count as
those of the Laughlin state. Fractional Chern insulators were later
observed without a magnetic field in twisted :math:`\mathrm{MoTe_2}`
(2023) and in rhombohedral graphene on hexagonal boron nitride (2024).

*Implementation:* :func:`tbkit.manybody.project_interaction` (a
density-density interaction projected onto Bloch states) and
:func:`tbkit.manybody.exact_diagonalization` with a general two-body
interaction ``W`` in a sector of total crystal momentum (``momentum``);
:meth:`tbkit.kspace.KSpace.finite_ham` with ``twist`` for the flux.

*References:* T. Neupert, L. Santos, C. Chamon, and C. Mudry, "Fractional
Quantum Hall States at Zero Magnetic Field," Phys. Rev. Lett. 106, 236804
(2011); D. N. Sheng, Z.-C. Gu, K. Sun, and L. Sheng, "Fractional quantum
Hall effect in the absence of Landau levels," Nat. Commun. 2, 389 (2011);
N. Regnault and B. A. Bernevig, "Fractional Chern Insulator," Phys. Rev.
X 1, 021014 (2011).

*Example:* ``examples/correlations/plot_fractional_chern_insulator.py``
confirms, for the checkerboard band (flatness 27, :math:`C = -1`) at
filling 1/3 on a :math:`4\times6` torus (8 fermions, 735471 states in 24
momentum sectors), three ground states in the sectors :math:`(0, 0)`,
:math:`(0, 2)` and :math:`(0, 4)`, spread over :math:`0.002t` below a gap
of :math:`0.07t`; and, as one flux quantum is threaded, a gap that stays
open while each ground state moves to the next sector.

.. minigallery:: ../../examples/correlations/plot_fractional_chern_insulator.py

2011/2018 -- Magic-Angle Twisted Bilayer Graphene
--------------------------------------------------------

R. Bistritzer and A. H. MacDonald showed that two graphene layers twisted
by a small angle :math:`\theta` form a moiré superlattice whose interlayer
tunnelling :math:`w` renormalizes the Dirac velocity,
:math:`v^*/v = (1-3\alpha^2)/(1+6\alpha^2)` with
:math:`\alpha = w/\hbar vk_\theta`, and flattens the two bands at charge
neutrality at a series of *magic angles*, the first near
:math:`1.1°`. In 2018 Y. Cao, P. Jarillo-Herrero and co-workers found,
in exactly those bands, correlated insulating states and
superconductivity -- the start of "twistronics" and of moiré materials as
tunable platforms for strong correlations.

*Implementation:* :func:`tbkit.moire.twisted_bilayer` (commensurate moiré
cells of honeycomb or square layers, every hopping a function of the bond
vector, :func:`tbkit.moire.pz_hopping` by default),
:func:`tbkit.moire.commensurate_angle`, and
:func:`tbkit.moire.magic_angle_parameter` (:math:`w`, :math:`\alpha`,
:math:`v^*/v` of the same model).

*References:* R. Bistritzer and A. H. MacDonald, "Moire bands in twisted
double-layer graphene," PNAS 108, 12233-12237 (2011); J. M. B. Lopes dos
Santos, N. M. R. Peres, and A. H. Castro Neto, Phys. Rev. B 86, 155449
(2012); P. Moon and M. Koshino, Phys. Rev. B 85, 195458 (2012); Y. Cao et
al., Nature 556, 43-50 and 80-84 (2018).

*Example:* ``examples/moire/plot_magic_angle_twisted_bilayer.py``
confirms :math:`w \approx 110` meV and a first magic angle near
:math:`1.1°` for the Moon-Koshino hoppings, a tight-binding Dirac velocity
within 3% of Bistritzer-MacDonald at 9.4°, 6.0° and 4.4°, and -- at the
magic value of :math:`\alpha`, reached at 6.0° by scaling the interlayer
hoppings, since the 1.05° cell (11908 orbitals) is too large for dense
Bloch matrices -- central bands more than 15 times narrower.

.. minigallery:: ../../examples/moire/plot_magic_angle_twisted_bilayer.py

2015 -- Flat-Band Superconductivity and the Quantum Metric
------------------------------------------------------------------

The superfluid weight :math:`D` -- the stiffness of London's
supercurrent, :math:`j = -DA` -- is :math:`n/m` in BCS theory, so a flat
band, infinitely heavy, should carry no supercurrent however strongly
its electrons pair. S. Peotta and P. Törmä showed that a flat band of
several orbitals does: its Cooper pairs move by the geometry of the
Bloch states. For an isolated flat band at filling :math:`\nu`, with a
uniform pairing :math:`\Delta` small compared with the band gaps
(:math:`\hbar = e = 1`),

.. math::

   D_{\mu\nu} = 8\Delta\sqrt{\nu(1-\nu)}\int\frac{d^2\mathbf{k}}{(2\pi)^2}\,g_{\mu\nu}(\mathbf{k})\, ,

with :math:`g` the quantum metric of the band (1980 entry of
:doc:`topology_breakthroughs`): :math:`D` is linear in :math:`\Delta`,
hence in the attraction, rather than exponentially small in it. Since
the metric bounds the Berry curvature, a Chern band has
:math:`\mathrm{Tr}\,D \ge \frac{4\Delta}{\pi}\sqrt{\nu(1-\nu)}\,|C|`: a
topological flat band is always a superconductor. Julku et al. (2016)
found the same geometric superfluid weight in the Lieb lattice, and the
result became a leading explanation of superconductivity in the flat
bands of magic-angle twisted bilayer graphene (2011/2018 above).

*Implementation:* :func:`tbkit.bdg.superfluid_weight` (the curvature of
the BdG grand potential in a uniform vector potential, for any band, at
any temperature, the spin-down electrons being the time-reversed partners
of the model); :meth:`tbkit.kspace.KSpace.quantum_geometric_tensor` for
the metric, and :func:`tbkit.kspace.magnetic_supercell` for Peotta and
Törmä's Harper-Hubbard model.

*References:* S. Peotta and P. Törmä, "Superfluidity in topologically
nontrivial flat bands," Nat. Commun. 6, 8944 (2015); A. Julku, S.
Peotta, T. I. Vanhala, D.-H. Kim, and P. Törmä, "Geometric Origin of
Superfluidity in the Lieb-Lattice Flat Band," Phys. Rev. Lett. 117,
045303 (2016); L. Liang, T. I. Vanhala, S. Peotta, T. Siro, A. Harju,
and P. Törmä, "Band geometry, Berry curvature, and superfluid weight,"
Phys. Rev. B 95, 024515 (2017).

*Example:* ``examples/superconductivity/plot_flat_band_superconductivity.py``
confirms, on an exactly flat, isolated band of a dimerized Lieb lattice,
the formula to 2% for every component of :math:`D` at fillings from
0.03 to 0.97, and :math:`D/\Delta` constant to 3% up to
:math:`\Delta = 0.05|t|`, while a dispersive band of the same lattice
changes by less than 5%; and, for the :math:`C = 1` lowest band of the
Harper-Hubbard model at flux 1/8, a metric within 1% of the Chern bound
and a superfluid weight within 4% of the formula and of the topological
bound.

.. minigallery:: ../../examples/superconductivity/plot_flat_band_superconductivity.py

2020 -- Generalized Wigner Crystals in Moiré Lattices
-------------------------------------------------------------

E. Wigner predicted in 1934 that electrons crystallize when their
repulsion exceeds their kinetic energy. In the moiré superlattice of
WSe\ :sub:`2`/WS\ :sub:`2` the bands are narrow enough for it, and the
sites of the crystal are those of the superlattice. E. C. Regan et al. observed
insulating states at 1/3 and 2/3 of an electron (hole) per site, *generalized
Wigner crystals* in which the carriers occupy one or two of the three
sublattices of a :math:`\sqrt3\times\sqrt3` cell. Y. Xu et al. found nearly
two dozen such fractions the same year. They need the long range of the
Coulomb interaction: an on-site repulsion does not act between carriers
on different sites.

*Implementation:* :func:`tbkit.meanfield.screened_coulomb`, the bonds of
a Coulomb interaction screened by gates (or a Yukawa potential), and
:func:`tbkit.meanfield.hartree_fock` for the crystal.

*References:* E. C. Regan et al., "Mott and generalized Wigner crystal
states in WSe2/WS2 moiré superlattices," Nature 579, 359 (2020); Y. Xu et
al., "Correlated insulating states at fractional fillings of moiré
superlattices," Nature 587, 214 (2020).

*Example:* ``examples/correlations/plot_generalized_wigner_crystal.py``
confirms, on a triangular lattice with a gated Coulomb interaction, a
uniform metal at :math:`V_1 = t` and crystals with a gap above
:math:`5t` at :math:`V_1 = 15t` for both fillings, a density above 0.8 on
one site of three at 1/3, and, for four electrons on twelve sites, an exact
weight of the crystal that grows with :math:`V_1` to more than 0.85.

.. minigallery:: ../../examples/correlations/plot_generalized_wigner_crystal.py

2019/2024 -- Altermagnets
---------------------------

Magnets with collinear moments were either ferromagnets, with a net moment
and spin-split bands, or antiferromagnets, with neither. S. Hayami, Y.
Yanagi and H. Kusunose (2019), R. González-Hernández et al. (2021) and L.
Šmejkal, J. Sinova and T. Jungwirth (2022) recognized a third class. When a
rotation, and no translation or inversion, relates the two opposite moments,
the net moment vanishes but the bands are split, without spin-orbit
coupling:

.. math::

   E_\uparrow(k_x, k_y) = E_\downarrow(-k_y, k_x)\, .

The splitting changes sign around the Brillouin zone, like a d wave, and an
electric current is spin-polarized. Photoemission showed such split
bands in MnTe in 2024.

*Implementation:* :func:`tbkit.meanfield.hartree_fock` finds the order;
:func:`tbkit.boltzmann.transport_distribution` gives the conductivity of each
spin.

*References:* S. Hayami, Y. Yanagi, and H. Kusunose, J. Phys. Soc. Jpn. 88,
123702 (2019); R. González-Hernández et al., Phys. Rev. Lett. 126, 127701
(2021); L. Šmejkal, J. Sinova, and T. Jungwirth, Phys. Rev. X 12, 031042
(2022) and 12, 040501 (2022); J. Krempaský et al., Nature 626, 517 (2024);
P. Das, V. Leeb, J. Knolle, and M. Knap, Phys. Rev. Lett. 132, 263402 (2024).

*Example:* ``examples/correlations/plot_altermagnet.py`` confirms opposite
self-consistent moments of zero sum, a spin splitting that a rotation by 90
degrees reverses and that vanishes on the diagonals, its absence in the plain
antiferromagnet, and opposite spin polarizations of the currents along
:math:`x` and :math:`y`.

.. minigallery:: ../../examples/correlations/plot_altermagnet.py

See Also
--------

- :doc:`index` -- the other chapters of this chronology.
- :doc:`/tutorial` -- a narrative walkthrough of the same API.
- :doc:`/tbkit` -- the full API reference.
- :doc:`/api/gallery/index` -- every example, including those not linked above.
