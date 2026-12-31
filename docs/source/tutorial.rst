Tutorial
========

This page goes through **tbkit** in the order you would normally use it: define a lattice, build a real-space Tight-Binding model and
diagonalize it, build the same model's Bloch Hamiltonian in reciprocal
space, then layer on more physics (disorder, strain, a magnetic field,
spin-orbit coupling, topology, edge states), and on to three dimensions,
several orbitals per site, large lattices, transport, interactions,
superconductivity, and non-Hermitian and driven systems.

New to tbkit? Do the :doc:`getting_started/quickstart` first: it takes five
minutes. You don't have to read this page in one go: each section names the
examples that go further. The code blocks run in order, in one session, and
the test suite runs them that way. They start with::

    import numpy as np
    import matplotlib.pyplot as plt

A Tight-Binding Hamiltonian describes electrons hopping between localized
orbitals:

.. math::

    H = \sum_i \epsilon_i c_i^\dagger c_i + \sum_{i \neq j} t_{ij}\, c_i^\dagger c_j

where :math:`\epsilon_i` are onsite energies and :math:`t_{ij}` are
hopping amplitudes between orbitals *i* and *j*. Everything in **tbkit**
is about building this matrix (or, in reciprocal space, its Bloch analog
:math:`H(\mathbf{k})`) and then doing something with it: diagonalizing
it, plotting it, evolving a wavepacket under it.


Building a lattice
-------------------

:class:`tbkit.lattice.Lattice` defines the geometry: a unit cell (a list of
orbitals, each with a sublattice *tag* and a position) and one to
three primitive vectors::

    from tbkit.lattice import Lattice

    unit_cell = [{'tag': 'a', 'r0': (0., 0.)}]
    prim_vec = [(1., 0.), (0., 1.)]
    lat = Lattice(unit_cell=unit_cell, prim_vec=prim_vec)
    lat.get_lattice(n1=6, n2=6)   # 6x6 unit cells -> 36 sites

The unit cell is the motif; the primitive vectors say how to repeat it.
Here one site per cell repeated on a square grid:

.. plot::

    from lattice_figures import plot_lattice
    import tbkit.lattices as lattices

    plot_lattice(lattices.square(), n1=4, n2=3,
                      title='square: 1 site per unit cell')

Throughout this page, the shaded parallelogram is the unit cell, the
arrows are :math:`\mathbf{a}_1` and :math:`\mathbf{a}_2`, and the sites
drawn solid and labelled are the cell's own orbitals -- every faded site
is a copy of one of them, translated by some
:math:`\mathbf{R}=n_1\mathbf{a}_1+n_2\mathbf{a}_2`.

``lat.coor`` now holds every site's position and tag. Sculpt the shape
with methods like ``remove_sites``, ``ellipse_in``/``ellipse_out``,
``boundary_line``, or by adding/subtracting two lattices (``lat1 + lat2``).
:mod:`tbkit.lattices` has the common lattices (chain, square, triangular,
honeycomb, kagome, Lieb) ready to use, along with quasicrystals, fractals and
random points. The unit cell is what distinguishes the periodic
ones: one site for the square and triangular lattices, two for the
honeycomb, three for the kagome and Lieb:

.. plot::

    import matplotlib.pyplot as plt
    from lattice_figures import plot_lattice
    import tbkit.lattices as lattices

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (name, lat, n1, n2) in zip(axes.ravel(), [
            ('triangular', lattices.triangular(), 4, 3),
            ('honeycomb', lattices.honeycomb(), 4, 3),
            ('kagome', lattices.kagome(), 4, 3),
            ('lieb', lattices.lieb(), 3, 3)]):
        plot_lattice(lat, n1=n1, n2=n2, title=name, ax=ax)

See ``lat.plot()`` to look at what you built, and
:doc:`/api/gallery/tight_binding/plot_building_finite_lattices` for many more shapes.

:mod:`tbkit.models` goes one step further, to the hoppings: the named
models of the literature (SSH, Rice-Mele, Kitaev chain, Haldane,
Qi-Wu-Zhang, Kane-Mele, BHZ, the three-band TMD model, a 3D topological
insulator, a Weyl semimetal, kagome, Lieb, the 2D SSH and
Benalcazar-Bernevig-Hughes models, graphene), each in one call with the parameters of
its paper, e.g. ``models.haldane(t2=0.1, M=0.2)``. They are
:class:`~tbkit.kspace.KSpace` models (see below);
:func:`~tbkit.bridges.finite_system` cuts one into a finite
:class:`~tbkit.system.System` (an :class:`~tbkit.orbital.OrbitalSystem` for a
model with spin).

Sculpting works on the finite patch. Cutting a disc out of a honeycomb
sheet, for instance:

.. plot::

    import matplotlib.pyplot as plt
    from lattice_figures import plot_flake
    from tbkit.graphene import GrapheneLattice

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
    for ax, shape in zip(axes, ('hexagon_zigzag', 'circle')):
        lat = GrapheneLattice()
        getattr(lat, shape)(n=6)
        plot_flake(lat.coor, title='{} ({} sites)'.format(shape, lat.sites),
                        ax=ax, c=['#3b76af', '#ef8636'])


Real space: build and solve a finite system
---------------------------------------------

:class:`tbkit.system.System` takes a *Lattice* and builds the Hamiltonian
from a list of hoppings::

    from tbkit.system import System

    flake = System(lat)
    flake.set_onsite({'a': 0.})
    flake.set_hopping([{'n': 1, 't': 1.}])   # nearest-neighbor hopping t=1
    flake.get_ham()
    flake.get_eig()
    energies = flake.en                      # eigenenergies, sorted

Hoppings are addressed by neighbor order (``'n': 1`` is nearest-neighbor,
``'n': 2`` next-nearest, ...; ``flake.print_distances()`` lists them), and
optionally further filtered by bond angle or by sublattice-pair tag --
see :meth:`tbkit.system.System.set_hopping`'s docstring for the full
mini-language. For anything that doesn't fit that pattern, ``i,j``-indexed
hoppings work directly on the actual real-space site indices printed by
``lat.plot(plt_index=True)``. Hamiltonians can be Hermitian or, if you fill
in both the upper and the lower parts independently (``upper_part=True``
and ``upper_part=False``), non-Hermitian.

``tbkit.plot.Plot`` plots the lattice, the spectrum, sublattice
polarization, eigenstate intensities, and the density of states
(:meth:`~tbkit.plot.Plot.dos`)::

    from tbkit.plot import Plot
    p = Plot(flake)
    p.spectrum()
    p.dos(broadening=0.1)

.. minigallery:: ../../examples/tight_binding/plot_visualizing_a_model.py


Reciprocal space: Bloch Hamiltonians and band structures
------------------------------------------------------------

A finite flake is one way to look at a lattice; the other is to keep it
infinite and periodic, and work with its Bloch Hamiltonian
:math:`H(\mathbf{k})`. :class:`tbkit.kspace.KSpace` builds it from a small
set of *intra-unit-cell* hoppings, each tagged by which neighboring cell
(:math:`\mathbf{R} = n_1\mathbf{a}_1+n_2\mathbf{a}_2`) it connects to::

    from tbkit import lattices
    from tbkit.kspace import KSpace, reciprocal_vectors

    honeycomb = lattices.honeycomb()
    bonds = [{'i': 0, 'j': 1, 'R': (0, 0), 't': 1.},
             {'i': 0, 'j': 1, 'R': (-1, 0), 't': 1.},
             {'i': 0, 'j': 1, 'R': (0, -1), 't': 1.}]
    gra = KSpace(honeycomb)
    gra.set_hopping(bonds)

(``gra.set_hopping([{'n': 1, 't': 1.}])``, by neighbor order as in a *System*,
gives the same bonds.) Those three dictionaries are exactly the three bonds leaving the cell's
``'a'`` site: one to the ``'b'`` in the same cell
(:math:`\mathbf{R}=(0,0)`), and one each to the ``'b'`` of the cells at
:math:`\mathbf{R}=(-1,0)` and :math:`\mathbf{R}=(0,-1)`.

.. plot::

    from lattice_figures import plot_lattice
    import tbkit.lattices as lattices

    plot_lattice(lattices.honeycomb(), n1=4, n2=3,
                      title="honeycomb: 'a' and 'b' per unit cell")

Only one representative of each bond is needed -- the reverse bond
(:math:`j\to i`, :math:`\mathbf{R}\to-\mathbf{R}`) is added automatically
as its Hermitian conjugate. Diagonalize at a single k-point with
``get_ham``/``LA.eigh``, over an explicit set of k-points with
``get_bands``, or along a path through high-symmetry points with
``k_path`` (:func:`~tbkit.kspace.reciprocal_vectors` gives the reciprocal
lattice vectors to build that path from)::

    b1, b2 = (np.array(v) for v in reciprocal_vectors(honeycomb.prim_vec))
    Gamma, K, M = np.zeros(2), (b1 - b2)/3, b1/2
    gra.k_path([Gamma, K, M, Gamma], nk=60)
    fig = gra.plot_bands(node_labels=[r'$\Gamma$', 'K', 'M', r'$\Gamma$'])

:func:`~tbkit.kspace.high_symmetry_path` recognizes the Bravais lattice
and returns a standard path with its labels (here
:math:`\Gamma`-M-K-:math:`\Gamma`)::

    from tbkit.kspace import high_symmetry_path

    points, labels = high_symmetry_path(honeycomb)
    gra.k_path(points, nk=60)
    fig = gra.plot_bands(node_labels=labels)

``gra.mesh_bands(nk)`` samples a uniform mesh over the whole Brillouin
zone instead (used internally by ``plot_dos``, and for the topology tools
below). See :doc:`/api/gallery/tight_binding/plot_graphene_bands`. On top of
the bands: ``plot_bands(weights=gra.band_weights('a'))`` colors them by
their weight on a sublattice (fat bands), ``plot_fermi_surface(E)``
draws the constant-energy contours, and ``plot_dos(kernel='tetrahedron')``
gives the density of states without broadening.

.. minigallery:: ../../examples/tight_binding/plot_graphene_bands.py


Disorder, strain, and a magnetic field
-----------------------------------------

On a *System*, ``set_onsite_dis``/``set_hopping_dis`` add uniform random
disorder; ``GrapheneSystem.set_hop_linear_strain`` (in :mod:`tbkit.graphene`)
applies triaxial strain. An orbital magnetic field is added via the
Peierls substitution -- each hopping amplitude gets multiplied by a phase
equal to the line integral of the vector potential along the bond::

    in_field = System(lat)
    in_field.set_hopping([{'n': 1, 't': 1.}])
    in_field.set_magnetic_field(alpha=0.01)   # alpha = B/Phi_0, flux quanta per unit area
    in_field.get_ham()

Set the hoppings first: the field, like disorder and strain, modifies the
bonds that exist when you call it.

``set_peierls_phase`` takes an arbitrary phase function for a
non-uniform field or a different gauge. See
:doc:`/api/gallery/magnetic_field/plot_magnetic_field` for an Aharonov-Bohm ring, where the
spectrum is checked to be exactly periodic in the enclosed flux.

.. minigallery:: ../../examples/magnetic_field/plot_magnetic_field.py


Spin and spin-orbit coupling
--------------------------------

``KSpace(lat, spin=True)`` gives every site a spin-1/2 degree of freedom
(orbitals double: ``2*i, 2*i+1`` are the up/down components of site *i*).
``set_onsite``/``set_hopping`` then also accept 2x2 matrices -- built from
:data:`tbkit.kspace.PAULI`'s Pauli matrices -- for spin-dependent terms::

    from tbkit.kspace import PAULI

    lam = 0.06                   # spin-orbit coupling
    kmele = KSpace(honeycomb, spin=True)
    kmele.set_hopping(bonds)
    # intrinsic SOC, along the three second-neighbor vectors a2, -a1, a1-a2
    # (120 degrees apart, as the lattice's C3 symmetry requires)
    for R in [(0, 1), (-1, 0), (1, -1)]:
        kmele.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': 1j*lam*PAULI['z']}])
        kmele.set_hopping([{'i': 1, 'j': 1, 'R': R, 't': -1j*lam*PAULI['z']}])

A plain number is still accepted for a spin-independent hopping (expanded
to ``t*PAULI['0']``), and onsite values accept a pair ``(E_up, E_down)``
for a Zeeman-like splitting. ``models.kane_mele()`` gives this model in one
call.


Topology: Berry curvature and Chern numbers
------------------------------------------------

For a periodic (*KSpace*) model, :meth:`~tbkit.kspace.KSpace.chern_number`
gives the Chern number of a group of bands (an isolated band, or several
occupied bands below a gap), computed by the gauge-invariant
Fukui-Hatsugai-Suzuki lattice method -- an integer, for a group of bands
with a gap above and below it everywhere in the Brillouin zone::

    from tbkit import models

    hal = models.haldane(t1=1., t2=0.1, phi=np.pi/2, M=0.)
    print(hal.chern_number(bands=[0], nk=40))     # 1.0

Check the gap first. The bands of plain graphene touch, so its lower band has
no Chern number, whatever integer the method returns.

:meth:`~tbkit.kspace.KSpace.berry_curvature` gives the underlying
:math:`\mathbf{k}`-resolved curvature (``chern_number`` is just its sum,
divided by :math:`2\pi`). See :doc:`/api/gallery/topology/plot_haldane_topology` for the
Haldane model -- the original Chern insulator -- reproducing its
topological phase transition (Chern number 1 in one phase, 0 in the
other) as a sublattice mass term is tuned.

.. minigallery:: ../../examples/topology/plot_haldane_topology.py


Edge states: cutting a ribbon
----------------------------------

Bulk topology has a physical consequence at an edge. :func:`tbkit.kspace.ribbon`
cuts a ribbon -- periodic along one primitive vector, finite (open
boundary, a chosen number of unit cells) along the other -- out of any
periodic model, keeping its hoppings intact::

    from tbkit.kspace import ribbon

    rib = ribbon(honeycomb, bonds, width=30, direction=1)
    rib.k_path([(-np.pi,), (np.pi,)], nk=200)
    fig = rib.plot_bands()

For a zigzag graphene ribbon this reproduces the famous zero-energy edge
flat band (:doc:`/api/gallery/tight_binding/plot_zigzag_edge_states`);
cutting a ribbon from the Kane-Mele model above instead shows helical
edge states crossing the bulk gap, protected by Kramers' theorem
(:doc:`/api/gallery/topology/plot_edge_states`). Both are checked numerically.

.. minigallery:: ../../examples/tight_binding/plot_zigzag_edge_states.py

.. minigallery:: ../../examples/topology/plot_edge_states.py

A ribbon or slab has two surfaces, and its width must beat the decay
length of the surface states. :meth:`~tbkit.kspace.KSpace.surface_spectral_function`
avoids both: it gives the spectral function of the outermost cell of a
*semi-infinite* crystal (the iterative surface Green's function), the
tight-binding picture of a photoemission map::

    # (001) surface of a 3D model, along a path of k-points of the surface zone
    ti = models.topological_insulator_3d()
    path = [(k, 0., 0.) for k in np.linspace(-1., 1., 41)]
    omega = np.linspace(-2, 2, 101)
    A = ti.surface_spectral_function(path, omega, direction=2)
    A_bulk = ti.surface_spectral_function(path, omega, direction=2, bulk=True)

See :doc:`/api/gallery/topology/plot_3d_topological_insulator` for the
surface Dirac cone of a 3D topological insulator.


More topology: Berry phases, Wannier centres, and Z2
-------------------------------------------------------

In one dimension (or along one direction of a 2D/3D model),
:meth:`~tbkit.kspace.KSpace.berry_phase` gives the Zak phase of a group
of bands -- a Wilson loop across the Brillouin zone -- and
:meth:`~tbkit.kspace.KSpace.wannier_centers` the positions, in units of
the lattice constant, of the corresponding hybrid Wannier functions. For
the SSH chain the Wannier centre sits at the middle of the strong bond,
inside the cell (0.25 here) or between two cells (0.75)::

    lat_ssh = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0.5, 0.)}],
                      prim_vec=[(1., 0.)])
    ssh = KSpace(lat_ssh)
    ssh.set_hopping([{'i': 0, 'j': 1, 'R': (0,), 't': 0.5},
                            {'i': 1, 'j': 0, 'R': (1,), 't': 1.}])
    zak = ssh.berry_phase(0, nk=200)       # -pi/2: Wannier centre at 0.75
    centre = ssh.wannier_centers(0, nk=200)

By default the orbital positions inside the cell enter the Bloch phases
(``positions=True``), so the result is a physical polarization; pass
``positions=False`` for the periodic-gauge value, which inversion
symmetry quantizes to 0 or :math:`\pi` (here :math:`\pi`). With time-reversal
symmetry, :meth:`~tbkit.kspace.KSpace.wannier_flow` follows the Wannier
centres across half the Brillouin zone and
:meth:`~tbkit.kspace.KSpace.z2_invariant` counts how often they wind --
the Kane-Mele :math:`\mathbb{Z}_2` invariant -- while, for an
inversion-symmetric model, :meth:`~tbkit.kspace.KSpace.parity_z2` gets
the same number from the Fu-Kane parities at the time-reversal-invariant
momenta::

    nu = kmele.z2_invariant([0, 1], nk=60, nk_perp=41)

:meth:`~tbkit.kspace.KSpace.symmetry_error` checks whether a unitary or
antiunitary operator is a symmetry of the Bloch Hamiltonian, and
:meth:`~tbkit.kspace.KSpace.tenfold_class` names the Altland-Zirnbauer
class; :meth:`~tbkit.kspace.KSpace.quantum_geometric_tensor` gives the
quantum metric (its real part) and Berry curvature (its imaginary part)
at one k-point. :func:`~tbkit.kspace.magnetic_supercell` builds the
magnetic Bloch Hamiltonian of a rational flux :math:`p/q` per unit cell,
whose Chern numbers are the TKNN Hall conductances. Topology survives
without translation invariance: on a finite, even disordered, flake
:meth:`~tbkit.system.System.get_local_chern_marker` is the Chern number
site by site. See :doc:`the topology examples </api/gallery/topology/index>`.

.. minigallery:: ../../examples/topology/plot_zak_phase.py


Hall conductivities at any Fermi level
------------------------------------------

The Chern number is the Hall conductance of a filled group of bands. At
any Fermi level -- in a gap, inside a band, at finite temperature --
:meth:`~tbkit.kspace.KSpace.hall_conductivity` sums the Berry curvature
of the occupied states with the Kubo formula, in units of :math:`e^2/h`
in 2D (for a 3D model, on a plane, or as the full Hall vector in
:math:`e^2/(h\cdot\mathrm{length})`). One mesh diagonalization serves a
whole array of Fermi energies; for the Haldane model ``hal`` above::

    e_f = np.linspace(-3., 3., 301)
    sigma = hal.hall_conductivity(e_f, nk=120)   # = chern_number in the gap
    sigma_t = hal.hall_conductivity(e_f, temperature=0.05, nk=60, refine=4)

In a gap it equals :meth:`~tbkit.kspace.KSpace.chern_number` (the sign of
TKNN; the docstring relates it to the Ohm's-law tensor). ``refine``
resamples the hot spots of the curvature on a finer submesh.
:meth:`~tbkit.kspace.KSpace.spin_hall_conductivity` does the same for the
spin current :math:`\{s_z, v_x\}/2` of a spinful model, in units of
:math:`e/2\pi` -- 1 in the gap of the Kane-Mele model::

    sigma_s = kmele.spin_hall_conductivity(0., nk=60)

For large, disordered samples, :func:`tbkit.kpm.hall_conductivity`
computes the Kubo-Bastin Hall conductivity in real space, on a torus
built by :meth:`~tbkit.kspace.KSpace.finite_ham` with the velocities of
:meth:`~tbkit.kspace.KSpace.finite_velocity`::

    import tbkit.kpm as kpm

    ham = hal.finite_ham(100, periodic=True, sparse=True)
    vx, vy = hal.finite_velocity(100, periodic=True, sparse=True)
    area = 100**2 * abs(np.linalg.det(np.array(hal.lat.prim_vec)))
    energies, sigma = kpm.hall_conductivity(ham, vx, vy, n_moments=256, area=area)

The same Berry curvature, with other energy weights, gives the orbital
magnetization (whose slope in a gap is :math:`\sigma_{xy}`, the Streda
formula), the anomalous Nernst conductivity and the thermal Hall
conductivity; :meth:`~tbkit.kspace.KSpace.axion_angle` follows
:math:`\theta` of a 3D insulator along a parameter path::

    magnetization = hal.orbital_magnetization(e_f, nk=120)
    alpha = hal.anomalous_nernst_conductivity(e_f, 0.05, nk=120)
    kappa = hal.thermal_hall_conductivity(e_f, 0.05, nk=120)

See :doc:`the hall effects examples </api/gallery/hall_effects/index>`, :doc:`/api/gallery/magnetic_field/plot_orbital_magnetization`
and :doc:`/api/gallery/topology/plot_axion_angle`.

.. minigallery:: ../../examples/hall_effects/plot_anomalous_hall_effect.py


Three dimensions
------------------

Give the unit cell 3D positions and three primitive vectors and every
tool above works in 3D: ``get_lattice(n1, n2, n3)`` and
``Lattice.slab`` in real space, three-component ``'R'`` in *KSpace*,
and ``chern_number(..., plane=(0, 1), k_fixed=f)`` on a plane of the
Brillouin zone (*f* is a fraction of the third reciprocal vector) -- the way
to find Weyl points, where it jumps::

    cubic = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
    cube = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0., 0.)}], prim_vec=cubic)
    cube.get_lattice(n1=10, n2=10, n3=10)

    weyl = models.weyl_semimetal(k0=np.pi/2)      # Weyl points at kz = +-pi/2
    inside = weyl.chern_number(bands=[0], plane=(0, 1), k_fixed=0.)
    outside = weyl.chern_number(bands=[0], plane=(0, 1), k_fixed=0.5)
    print(round(abs(inside)))      # 1
    print(round(abs(outside)))     # 0

:func:`~tbkit.kspace.ribbon` then cuts a slab (finite along one
direction, periodic along the other two). See
:doc:`the three dimensions examples </api/gallery/three_dimensions/index>`.

.. minigallery:: ../../examples/three_dimensions/plot_weyl_semimetal.py


Several orbitals per site, and Slater-Koster integrals
----------------------------------------------------------

:func:`tbkit.slater_koster.sk_kspace` builds a *KSpace* with several
orbitals per site (s, p, d) from Slater-Koster bond integrals, keyed by
neighbour order; an optional ``overlap`` gives a non-orthogonal basis,
and the bands then solve the generalized eigenproblem
:math:`H\psi = ES\psi`::

    from tbkit.slater_koster import sk_kspace

    orbitals = {'a': ['s', 'px', 'py', 'pz'], 'b': ['s', 'px', 'py', 'pz']}
    graphene = sk_kspace(lattices.honeycomb(), orbitals,
                         {1: {'ss_sigma': -6.77, 'sp_sigma': 5.58,
                              'pp_sigma': 5.04, 'pp_pi': -3.03}},
                         onsite={'a': {'s': -8.87}, 'b': {'s': -8.87}})

:class:`tbkit.orbital.OrbitalSystem` is the real-space counterpart, with
spin: Zeeman, atomic and Kane-Mele spin-orbit coupling, Rashba coupling
and Peierls phases on multi-orbital flakes. See :doc:`the orbitals examples </api/gallery/orbitals/index>`.

.. minigallery:: ../../examples/orbitals/plot_slater_koster.py


Large lattices: sparse solvers and the kernel polynomial method
--------------------------------------------------------------------

Above ``System.dense_max`` sites, *System* finds neighbours with a
k-d tree instead of a dense distance matrix,
:meth:`~tbkit.system.System.get_eig_sparse` finds a few eigenstates near
an energy by shift-invert, and :meth:`~tbkit.system.System.get_eig_window`
finds all those in an energy window (spectrum slicing, each slice counted
exactly by Sylvester inertia); :meth:`~tbkit.system.System.get_eig_region` does
the same in a rectangle of the complex plane for non-Hermitian Hamiltonians.

For spectral quantities of hundreds of thousands of sites, :mod:`tbkit.kpm` expands them in Chebyshev
polynomials -- density of states, local density of states, the
Kubo-Greenwood conductivity, the spectral function :math:`A(\mathbf{k}, E)`
of a disordered sample, its optical conductivity and its second-order
(nonlinear) conductivity -- at the cost of a few hundred sparse
matrix-vector products. The same recursion, with
Bessel coefficients, evolves a state in time exactly
(:func:`~tbkit.kpm.time_evolution`, or
``Propagation.get_propagation(..., method='chebyshev')``)::

    import tbkit.kpm as kpm

    sheet = lattices.square()
    sheet.get_lattice(n1=100, n2=100)               # 10,000 sites
    big = System(sheet)
    big.set_hopping([{'n': 1, 't': 1.}])
    big.get_ham()
    energies, rho = kpm.dos(big.ham, n_moments=256, n_random=24)

    psi0 = np.zeros(sheet.sites, complex)
    psi0[sheet.sites // 2] = 1.                     # start on one site
    psi = kpm.time_evolution(big.ham, psi0, times=[1., 2., 5.])

See :doc:`the large scale examples </api/gallery/large_scale/index>`.

.. minigallery:: ../../examples/large_scale/plot_kernel_polynomial_method.py
    ../../examples/large_scale/plot_kpm_spectral_function.py
    ../../examples/large_scale/plot_kpm_optical_conductivity.py
    ../../examples/large_scale/plot_spectrum_slicing.py


Green's functions, occupations, and transport
------------------------------------------------

:meth:`~tbkit.system.System.get_green` and
:meth:`~tbkit.system.System.get_ldos` give the retarded Green's function
and local density of states; :meth:`~tbkit.system.System.get_fermi_level`,
``get_occupations`` and ``get_charge_density`` fill the levels with a
given number of electrons, at zero or finite temperature
(:mod:`tbkit.occupation`). :class:`tbkit.transport.Transport` attaches
semi-infinite leads to a finite device and returns the Landauer
transmission, from the scattering matrix of the exact lead modes
(:meth:`~tbkit.transport.Transport.smatrix`). The scattering states and
their local density of states come from
:meth:`~tbkit.transport.Transport.wave_function` and
:meth:`~tbkit.transport.Transport.ldos`.

A lead is any 1D *KSpace* model, for example a strip cut with
:func:`~tbkit.kspace.ribbon`, its orbitals placed in the device's
coordinates. :meth:`~tbkit.transport.Transport.attach_lead` finds the
device sites under the lead and couples them with the lead's own
hoppings::

    from tbkit.transport import Transport

    # the leads: a strip 6 sites wide, like the 6 x 6 flake, periodic along x
    square_bonds = [{'i': 0, 'j': 0, 'R': (1, 0), 't': 1.},
                    {'i': 0, 'j': 0, 'R': (0, 1), 't': 1.}]
    strip = ribbon(lattices.square(), square_bonds, width=6, direction=1)

    tr = Transport(flake.ham)
    tr.attach_lead(flake, strip, -1)          # continued to -x
    tr.attach_lead(flake, strip, 1)           # continued to +x
    energies = np.linspace(-3.9, 3.9, 40)
    conductance = tr.transmission(energies)   # in units of e^2/h
    s = tr.smatrix(0.)                        # mode-resolved: s.submatrix(1, 0)

:meth:`~tbkit.transport.Transport.add_lead` attaches a lead by hand: its
cell Hamiltonian and coupling (:func:`~tbkit.transport.lead_from_kspace`
cuts them from a *KSpace* model), a coupling matrix and the device sites
it touches. A device whose edge is ragged relative to the lead (a disc
under a strip) is completed with ``attach_lead(flake, strip, 1,
extend=True)``, which adds the missing lead sites and returns the
enlarged Hamiltonian and site positions. See :doc:`the transport examples </api/gallery/transport/index>`.

.. minigallery:: ../../examples/transport/plot_landauer_conductance.py ../../examples/transport/plot_automatic_lead_attachment.py


Interactions and superconductivity
-------------------------------------

:func:`tbkit.meanfield.hubbard_mean_field` solves the Hubbard model in
the unrestricted Hartree-Fock approximation, self-consistently, from
any single-particle Hamiltonian::

    from tbkit.meanfield import hubbard_mean_field

    result = hubbard_mean_field(flake.ham, U=2., n_electrons=flake.lat.sites)
    result.magnetization, result.total_spin, result.energy

:func:`tbkit.meanfield.hartree_fock` does the same for an infinite
crystal, on a k-mesh of a *KSpace*, with interactions between sites as
well (``V``, a number for the nearest neighbours or a list of bonds such as
that of :func:`~tbkit.meanfield.screened_coulomb`). An order that
enlarges the cell needs the enlarged cell, here the two sites of an
antiferromagnet on the square lattice::

    from tbkit.meanfield import hartree_fock
    from tbkit.moire import supercell

    square = KSpace(lattices.square())
    square.set_hopping([{'n': 1, 't': -1.}])
    cell = supercell(square.with_spin(), [[1, 1], [1, -1]])
    result = hartree_fock(cell, n_electrons=2, U=4., V=0.5, nk=20,
                          magnetization=[(0, 0, 0.3), (0, 0, -0.3)])
    result.gap, result.energy
    result.kspace.get_bands([(0., 0.), (np.pi/2, 0.)])   # a KSpace, with all its tools

.. minigallery:: ../../examples/correlations/plot_spin_and_charge_density_waves.py ../../examples/correlations/plot_generalized_wigner_crystal.py

:mod:`tbkit.bdg` builds Bogoliubov-de Gennes Hamiltonians, in real space
(``bdg_ham`` with the pairings ``pairing_bonds``/``pairing_s_wave``) and
in reciprocal space (``bdg_kspace``, a *KSpace* whose extra orbitals are
the holes, so all the topology tools above apply to it). See
:doc:`the correlations examples </api/gallery/correlations/index>` and :doc:`the superconductivity examples </api/gallery/superconductivity/index>`.

.. minigallery:: ../../examples/superconductivity/plot_kitaev_chain.py


Non-Hermitian bands and Floquet driving
-------------------------------------------

``KSpace.set_hopping(..., hermitian=False)`` stores a hopping without
its conjugate, for non-reciprocal models (the Hatano-Nelson chain);
:meth:`~tbkit.kspace.KSpace.spectral_winding` gives the point-gap
winding number that predicts the skin effect,
:meth:`~tbkit.kspace.KSpace.finite_ham` an open or closed finite chain,
and :meth:`~tbkit.kspace.KSpace.gbz` the generalized Brillouin zone.

In two dimensions, bands touch at **diabolical points** (Hermitian
degeneracies, such as graphene's Dirac points) or at **exceptional
points**, where the eigenvectors coalesce as well. :mod:`tbkit.exceptional`
tells them apart. Its functions take a 2D *KSpace*, or any callable
returning a matrix for a point of a parameter plane, and a closed loop
(:func:`~tbkit.exceptional.circle`, or polygon vertices)::

    import tbkit.exceptional as ex

    # graphene with a non-Hermitian coupling i*gamma between the sublattices
    lossy = KSpace(honeycomb)
    lossy.set_hopping(bonds)
    lossy.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': 0.3j},
                       {'i': 1, 'j': 0, 'R': (0, 0), 't': 0.3j}], hermitian=False)
    eps = ex.find_exceptional_points(lossy, nk=40)   # positions, charges, orders
    eps.total_charge                                # 0: EPs come in pairs
    loop = ex.circle(eps.k[0], 0.05)
    ex.vorticity(lossy, loop)                         # +-1/2 (0 around a Dirac point)
    ex.discriminant_winding(lossy, loop)              # -+1, no band tracking needed
    ex.encircle(lossy, loop, n_loops=2).phase         # pi: back after 2 loops, sign flipped
    arcs = ex.fermi_arcs(lossy, nk=60)                # Re E_+ = Re E_- between the EPs

:meth:`~tbkit.kspace.KSpace.biorthogonal_chern_number` gives the Chern
number of a non-Hermitian band from its left and right eigenvectors (the
LR, RL, RR and LL definitions agree) when a real or imaginary line gap
isolates it. :meth:`~tbkit.kspace.KSpace.chern_number` raises a
ValueError for a non-Hermitian band without a real line gap. See
:doc:`the non-Hermitian examples </api/gallery/non_hermitian/index>` and
:doc:`/api/gallery/topology/plot_diabolical_points`.

:mod:`tbkit.floquet` handles time-periodic Hamiltonians: the evolution
operator over a period, quasienergies, the Floquet Hamiltonian and the
Sambe (extended-space) Hamiltonian. :class:`tbkit.floquet.FloquetKSpace`
drives a *KSpace* with a vector potential :math:`\mathbf{A}(t)` and
behaves as the static *KSpace* of its Floquet Hamiltonian -- bands,
Chern numbers and all::

    from tbkit.floquet import FloquetKSpace

    omega, a0 = 12., 0.6
    light = lambda t: (a0 * np.cos(omega * t), a0 * np.sin(omega * t))
    driven = FloquetKSpace(gra, light, 2 * np.pi / omega, n_steps=60)
    chern = driven.chern_number(0, nk=16)

The Chern numbers of :math:`H_F` do not always count a driven system's
edge states: in *anomalous* Floquet phases every band has :math:`C = 0`
while chiral edge states cross every gap. :func:`tbkit.floquet.step_drive`
builds a piecewise-constant drive from a list of models (**KSpace**
models, ribbons, or **System** flakes), evolved exactly;
:meth:`~tbkit.floquet.DrivenKSpace.winding_number` gives the winding
number of Rudner et al. in the gap at *epsilon*, and
:meth:`~tbkit.floquet.DrivenKSpace.edge_state_count` counts the edge
states of a driven ribbon::

    from tbkit.floquet import step_drive

    # a square lattice with two sublattices: one bond at a time, then a pause
    pair = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (1., 0.)}],
                   prim_vec=[(2., 0.), (1., 1.)])
    T = 1.
    steps = []
    for R in [(0, 0), (-1, 1), (-1, 0), (0, -1), None]:
        step = KSpace(pair)
        step.set_hopping([{'i': 0, 'j': 1, 'R': R or (0, 0),
                           't': 0. if R is None else 2.5 * np.pi / T}])
        steps.append(step)
    drive = step_drive(steps, [T / 5] * 5)
    w = drive.winding_number(epsilon=np.pi / T)      # 1 at perfect transfer

See :doc:`/api/gallery/non_hermitian/plot_skin_effect` and :doc:`the floquet examples </api/gallery/floquet/index>`.

.. minigallery:: ../../examples/floquet/plot_floquet_chern_insulator.py


Where next
--------------

* :doc:`tbkit` -- the full API reference, generated from the source
  docstrings.
* :doc:`how_to` -- a task, the function for it, and an example.
* :doc:`api/gallery/index` -- complete scripts for everything above, and more.
* :doc:`history/index` -- the breakthroughs behind these methods.
* `The test suite <https://github.com/cpoli/tbkit/tree/master/tests>`__ -- every claim above (flat bands, Chern numbers, Kramers
  degeneracy, flux periodicity, ...) is checked against an analytic or
  independently-computed result somewhere in the test suite; reading them
  alongside the code they test is a good way to see the underlying physics
  made concrete.
