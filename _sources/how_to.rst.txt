Find a function
===============

Look up what you want to do. The middle column links to the reference, the
last one to a complete script with its figures. The search box (:kbd:`Ctrl` +
:kbd:`K`, or :kbd:`⌘` + :kbd:`K`) finds a function by name.

Build a lattice
---------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Use a common lattice
     - :func:`~tbkit.lattices.honeycomb`,
       :func:`~tbkit.lattices.square`,
       :func:`~tbkit.lattices.kagome`,
       :func:`~tbkit.lattices.lieb`
     - :doc:`/api/gallery/tight_binding/plot_building_finite_lattices`
   * - Start from a named model (SSH, Haldane, Kane-Mele, ...)
     - :mod:`tbkit.models`
     - :doc:`/api/gallery/topology/plot_haldane_topology`
   * - Define my own unit cell
     - :class:`~tbkit.lattice.Lattice`
     - :doc:`/api/gallery/tight_binding/plot_building_finite_lattices`
   * - Cut a flake into a shape
     - :meth:`~tbkit.lattice.Lattice.boundary_line`,
       :meth:`~tbkit.lattice.Lattice.ellipse_in`,
       :meth:`~tbkit.lattice.Lattice.remove_dangling`,
       :class:`~tbkit.graphene.GrapheneLattice`
     - :doc:`/api/gallery/tight_binding/plot_building_finite_lattices`
   * - Add vacancies or impurities
     - :meth:`~tbkit.lattice.Lattice.remove_sites`,
       :meth:`~tbkit.system.System.set_onsite_def`,
       :meth:`~tbkit.system.System.set_hopping_def`
     - :doc:`/api/gallery/tight_binding/plot_defects_and_impurities`
   * - Build a quasicrystal
     - :func:`~tbkit.lattices.penrose`,
       :func:`~tbkit.lattices.ammann_beenker`,
       :func:`~tbkit.lattices.fibonacci`
     - :doc:`/api/gallery/disorder/plot_penrose_confined_states`
   * - Twist two layers
     - :func:`~tbkit.moire.twisted_bilayer`,
       :func:`~tbkit.moire.commensurate_angle`
     - :doc:`/api/gallery/moire/plot_magic_angle_twisted_bilayer`
   * - Look at the lattice and its bonds
     - :meth:`~tbkit.plot.Plot.lattice`,
       :meth:`~tbkit.plot.Plot.lattice_hop`
     - :doc:`/api/gallery/tight_binding/plot_visualizing_a_model`

Define the Hamiltonian
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Set hoppings by neighbour order
     - :meth:`System.set_hopping() <tbkit.system.System.set_hopping>`,
       :meth:`KSpace.set_hopping() <tbkit.kspace.KSpace.set_hopping>`
     - :doc:`/api/gallery/models/plot_neighbour_hoppings`
   * - Make hoppings depend on parameters
     - :meth:`~tbkit.kspace.KSpace.set_params`,
       :mod:`tbkit.values`
     - :doc:`/api/gallery/tight_binding/plot_parametrized_hamiltonians`
   * - Put several orbitals on a site
     - :class:`~tbkit.orbital.OrbitalSystem`,
       :func:`~tbkit.slater_koster.sk_kspace`
     - :doc:`/api/gallery/orbitals/plot_slater_koster`
   * - Add spin and spin-orbit coupling
     - :class:`~tbkit.kspace.KSpace`,
       :meth:`~tbkit.orbital.OrbitalSystem.set_rashba`,
       :meth:`~tbkit.orbital.OrbitalSystem.set_spin_orbit`
     - :doc:`/api/gallery/orbitals/plot_rashba_spin_orbit_coupling`
   * - Use a non-orthogonal basis
     - :meth:`~tbkit.kspace.KSpace.set_overlap`
     - :doc:`/api/gallery/orbitals/plot_lowdin_orthogonalization`
   * - Discretize a k·p model
     - :func:`~tbkit.continuum.discretize`,
       :func:`~tbkit.continuum.discretize_symbolic`
     - :doc:`/api/gallery/models/plot_kp_theory_on_a_lattice`
   * - Fit parameters to reference bands
     - :func:`~tbkit.fitting.fit_bands`
     - :doc:`/api/gallery/models/plot_fitting_bands`
   * - Add a magnetic field
     - :meth:`~tbkit.system.System.set_magnetic_field`,
       :meth:`~tbkit.system.System.set_peierls_phase`,
       :func:`~tbkit.kspace.magnetic_supercell`
     - :doc:`/api/gallery/magnetic_field/plot_magnetic_field`
   * - Add disorder
     - :meth:`~tbkit.system.System.set_onsite_dis`,
       :meth:`~tbkit.system.System.set_hopping_dis`
     - :doc:`/api/gallery/disorder/plot_anderson_localization`
   * - Strain graphene
     - :meth:`~tbkit.graphene.GrapheneSystem.set_hop_linear_strain`
     - :doc:`/api/gallery/strain/plot_pseudo_magnetic_field`

Solve and plot
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Get every energy level
     - :meth:`~tbkit.system.System.get_eig`,
       :meth:`~tbkit.plot.Plot.spectrum`
     - :doc:`/api/gallery/tight_binding/plot_building_finite_lattices`
   * - Get a few levels of a large system
     - :meth:`~tbkit.system.System.get_eig_sparse`,
       :meth:`~tbkit.system.System.get_eig_window`
     - :doc:`/api/gallery/large_scale/plot_spectrum_slicing`
   * - Plot bands along a k-path
     - :func:`~tbkit.kspace.high_symmetry_path`,
       :meth:`~tbkit.kspace.KSpace.k_path`,
       :meth:`~tbkit.kspace.KSpace.plot_bands`
     - :doc:`/api/gallery/tight_binding/plot_graphene_bands`
   * - Color bands by orbital or spin
     - :meth:`~tbkit.kspace.KSpace.band_weights`,
       :meth:`~tbkit.kspace.KSpace.plot_spin_texture`
     - :doc:`/api/gallery/tight_binding/plot_projected_bands_and_spin_textures`
   * - Plot a Fermi surface
     - :meth:`~tbkit.kspace.KSpace.plot_fermi_surface`
     - :doc:`/api/gallery/tight_binding/plot_fermi_surfaces`
   * - Get a density of states
     - :func:`~tbkit.dos.density_of_states`,
       :func:`~tbkit.dos.tetrahedron_dos`,
       :func:`~tbkit.kpm.dos`
     - :doc:`/api/gallery/tight_binding/plot_tetrahedron_method`
   * - Plot a wavefunction
     - :meth:`~tbkit.plot.Plot.intensity_disk`
     - :doc:`/api/gallery/tight_binding/plot_zigzag_edge_states`
   * - Fill the levels with electrons
     - :meth:`System.get_fermi_level() <tbkit.system.System.get_fermi_level>`,
       :meth:`~tbkit.system.System.get_charge_density`,
       :meth:`KSpace.get_fermi_level() <tbkit.kspace.KSpace.get_fermi_level>`
     -
   * - Unfold the bands of a supercell
     - :func:`~tbkit.moire.unfold`
     - :doc:`/api/gallery/moire/plot_band_unfolding`

Go between a crystal and a finite sample
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Cut a finite sample from a crystal
     - :func:`~tbkit.bridges.finite_system`
     - :doc:`/api/gallery/models/plot_pipeline_bridges`
   * - Turn a finite model into a crystal
     - :func:`~tbkit.bridges.kspace_from_system`
     - :doc:`/api/gallery/models/plot_pipeline_bridges`
   * - Cut a ribbon and see its edge states
     - :func:`~tbkit.kspace.ribbon`
     - :doc:`/api/gallery/topology/plot_edge_states`
   * - Get the surface states of a half-infinite crystal
     - :meth:`~tbkit.kspace.KSpace.surface_spectral_function`
     - :doc:`/api/gallery/three_dimensions/plot_weyl_semimetal`
   * - Remove the edges of a sample
     - :class:`~tbkit.system.System`
     - :doc:`/api/gallery/tight_binding/plot_periodic_boundaries`

Topology and symmetry
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Chern number
     - :meth:`~tbkit.kspace.KSpace.chern_number`,
       :meth:`~tbkit.kspace.KSpace.plot_berry_curvature`
     - :doc:`/api/gallery/topology/plot_haldane_topology`
   * - Zak or Berry phase
     - :meth:`~tbkit.kspace.KSpace.berry_phase`
     - :doc:`/api/gallery/topology/plot_zak_phase`
   * - :math:`\mathbb{Z}_2` invariant, in 2D or 3D
     - :meth:`~tbkit.kspace.KSpace.z2_invariant`,
       :meth:`~tbkit.kspace.KSpace.z2_indices_3d`,
       :meth:`~tbkit.kspace.KSpace.parity_z2`
     - :doc:`/api/gallery/topology/plot_kane_mele_z2`
   * - Spin or mirror Chern number
     - :meth:`~tbkit.kspace.KSpace.spin_chern_number`,
       :meth:`~tbkit.kspace.KSpace.mirror_chern_number`
     - :doc:`/api/gallery/topology/plot_spin_chern_number`
   * - Topology of a disordered sample
     - :meth:`~tbkit.system.System.get_local_chern_marker`,
       :meth:`~tbkit.system.System.get_bott_index`
     - :doc:`/api/gallery/topology/plot_local_chern_marker`
   * - Topology created by disorder
     - :func:`~tbkit.topology.bott_index`
     - :doc:`/api/gallery/topology/plot_topological_anderson_insulator`
   * - Weyl points
     - :func:`~tbkit.topology.find_weyl_points`
     - :doc:`/api/gallery/three_dimensions/plot_weyl_semimetal`
   * - Corner states and quadrupole moment
     - :func:`~tbkit.higher_order.quadrupole_moment`,
       :func:`~tbkit.higher_order.corner_charges`
     - :doc:`/api/gallery/higher_order/plot_quadrupole_insulator`
   * - Quantum metric
     - :meth:`~tbkit.kspace.KSpace.quantum_geometric_tensor`
     - :doc:`/api/gallery/topology/plot_quantum_geometry`
   * - Symmetry class (tenfold way)
     - :meth:`~tbkit.kspace.KSpace.tenfold_class`
     - :doc:`/api/gallery/topology/plot_tenfold_way`
   * - Space-group operations and irreps
     - :func:`~tbkit.symmetry.find_symmetries`,
       :func:`~tbkit.symmetry.irreps`
     - :doc:`/api/gallery/tight_binding/plot_irreps_of_graphene_bands`
   * - Wannier functions
     - :func:`~tbkit.wannier.wannierize`
     - :doc:`/api/gallery/models/plot_building_maximally_localized_wannier_functions`

Transport and response
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Conductance between leads
     - :meth:`~tbkit.transport.Transport.attach_lead`,
       :meth:`~tbkit.transport.Transport.transmission`
     - :doc:`/api/gallery/transport/plot_landauer_conductance`
   * - Scattering matrix
     - :meth:`~tbkit.transport.Transport.smatrix`
     - :doc:`/api/gallery/transport/plot_scattering_matrix`
   * - Conductance of a long device
     - :class:`~tbkit.transport.RecursiveTransport`
     - :doc:`/api/gallery/transport/plot_recursive_green_function`
   * - Average over many disordered samples
     - :class:`~tbkit.transport.RecursiveTransport`
     - :doc:`/api/gallery/disorder/plot_weak_localization`
   * - Four-terminal (Hall bar) resistance
     - :meth:`~tbkit.transport.Transport.four_terminal_resistance`
     - :doc:`/api/gallery/transport/plot_hall_bar_edge_channels`
   * - Shot noise
     - :meth:`~tbkit.transport.Transport.shot_noise`,
       :meth:`~tbkit.transport.Transport.fano_factor`
     - :doc:`/api/gallery/transport/plot_shot_noise_fano_factor`
   * - Thermopower
     - :meth:`Transport.thermoelectric() <tbkit.transport.Transport.thermoelectric>`,
       :func:`boltzmann.thermoelectric() <tbkit.boltzmann.thermoelectric>`
     - :doc:`/api/gallery/transport/plot_thermoelectric_transport`
   * - Current after a voltage pulse
     - :mod:`tbkit.transient`
     - :doc:`/api/gallery/transport/plot_transient_current`
   * - Potential of a gated device
     - :class:`~tbkit.electrostatics.Poisson`,
       :func:`~tbkit.electrostatics.hartree_poisson`
     - :doc:`/api/gallery/transport/plot_gated_point_contact`
   * - Anomalous or spin Hall conductivity
     - :meth:`~tbkit.kspace.KSpace.hall_conductivity`,
       :meth:`~tbkit.kspace.KSpace.spin_hall_conductivity`
     - :doc:`/api/gallery/hall_effects/plot_anomalous_hall_effect`
   * - Optical conductivity
     - :func:`optics.optical_conductivity() <tbkit.optics.optical_conductivity>`,
       :func:`kpm.optical_conductivity() <tbkit.kpm.optical_conductivity>`
     - :doc:`/api/gallery/optics/plot_graphene_universal_absorption`
   * - Shift current and nonlinear Hall effect
     - :func:`~tbkit.optics.shift_current`,
       :func:`~tbkit.optics.berry_curvature_dipole`
     - :doc:`/api/gallery/optics/plot_bulk_photovoltaic_shift_current`
   * - Screening and plasmons
     - :func:`~tbkit.screening.lindhard`,
       :func:`~tbkit.screening.loss_function`
     - :doc:`/api/gallery/screening/plot_graphene_plasmons`

Interactions and superconductivity
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Hubbard model in mean field
     - :func:`~tbkit.meanfield.hubbard_mean_field`,
       :func:`~tbkit.meanfield.hartree_fock`
     - :doc:`/api/gallery/correlations/plot_hubbard_edge_magnetism`
   * - Magnetic order of a crystal
     - :func:`~tbkit.meanfield.hartree_fock`
     - :doc:`/api/gallery/correlations/plot_altermagnet`
   * - Exact diagonalization of a small cluster
     - :func:`~tbkit.manybody.exact_diagonalization`
     - :doc:`/api/gallery/correlations/plot_exact_diagonalization_vs_mean_field`
   * - Add pairing (Bogoliubov-de Gennes)
     - :func:`~tbkit.bdg.bdg_ham`,
       :func:`~tbkit.bdg.bdg_kspace`
     - :doc:`/api/gallery/superconductivity/plot_bogoliubov_de_gennes_equations`
   * - Solve the gap equation
     - :func:`~tbkit.bdg.s_wave_gap`,
       :func:`~tbkit.bdg.bond_gap`
     - :doc:`/api/gallery/superconductivity/plot_bcs_gap_equation`
   * - Find Majorana modes
     - :func:`~tbkit.bdg.majorana_number`
     - :doc:`/api/gallery/superconductivity/plot_kitaev_chain`

Time, driving and loss
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Propagate a wavepacket
     - :meth:`~tbkit.propagation.Propagation.get_propagation`,
       :func:`~tbkit.kpm.time_evolution`
     - :doc:`/api/gallery/dynamics/plot_bloch_oscillations`
   * - Drive a lattice periodically
     - :class:`~tbkit.floquet.FloquetKSpace`,
       :class:`~tbkit.floquet.DrivenKSpace`,
       :func:`~tbkit.floquet.quasienergies`,
       :func:`~tbkit.floquet.sambe_hamiltonian`
     - :doc:`/api/gallery/floquet/plot_floquet_chern_insulator`
   * - Add gain and loss, or non-reciprocal hoppings
     - :meth:`~tbkit.kspace.KSpace.set_hopping`,
       :meth:`~tbkit.system.System.get_eig`
     - :doc:`/api/gallery/non_hermitian/plot_pt_symmetry`
   * - Generalized Brillouin zone and skin effect
     - :meth:`~tbkit.kspace.KSpace.gbz`,
       :meth:`~tbkit.kspace.KSpace.spectral_winding`
     - :doc:`/api/gallery/non_hermitian/plot_generalized_brillouin_zone`
   * - Find exceptional points
     - :func:`~tbkit.exceptional.find_exceptional_points`
     - :doc:`/api/gallery/non_hermitian/plot_exceptional_point_vorticity`

Files, units and other codes
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - To
     - Use
     - Example
   * - Save and load a model
     - :func:`~tbkit.io.save_model`,
       :func:`~tbkit.io.load_model`
     - :doc:`/api/gallery/models/plot_save_load`
   * - Read Wannier90 output
     - :func:`~tbkit.io.read_wannier90`,
       :func:`~tbkit.io.read_wannier90_tb`
     -
   * - Exchange models with Kwant, PythTB, ASE, ...
     - :mod:`tbkit.interop`
     -
   * - Use tesla, kelvin and siemens
     - :mod:`tbkit.units`
     - :doc:`/api/gallery/magnetic_field/plot_graphene_in_tesla`
   * - Save figures and animations
     - :class:`~tbkit.save.Save`
     -

