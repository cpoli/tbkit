API reference
=============

Every class and function, by topic. To search by task instead, see
:doc:`how_to`. For units, signs and indices, see
:doc:`getting_started/conventions`.

The main classes import from the top level, and the rest from their module:

.. code-block:: python

   from tbkit import Lattice, System, KSpace, Plot
   from tbkit.transport import Transport

Build a model
-------------

The lattice, the Hamiltonian, and ready-made models.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.lattice <reference/lattice>`
     - Finite and periodic lattices
   * - :doc:`tbkit.lattices <reference/lattices>`
     - Honeycomb, kagome, Lieb, quasicrystals, fractals
   * - :doc:`tbkit.system <reference/system>`
     - Finite samples in real space
   * - :doc:`tbkit.kspace <reference/kspace>`
     - Bloch models in reciprocal space
   * - :doc:`tbkit.models <reference/models>`
     - SSH, Haldane, Kane-Mele, BHZ, Weyl and more
   * - :doc:`tbkit.orbital <reference/orbital>`
     - Several orbitals per site and spin, in real space
   * - :doc:`tbkit.slater_koster <reference/slater_koster>`
     - Hoppings between s, p and d orbitals
   * - :doc:`tbkit.graphene <reference/graphene>`
     - Shaped and strained graphene flakes
   * - :doc:`tbkit.neighbours <reference/neighbours>`
     - Hoppings by neighbour order
   * - :doc:`tbkit.values <reference/values>`
     - Hoppings given as functions of positions and parameters
   * - :doc:`tbkit.continuum <reference/continuum>`
     - Lattice models from continuum Hamiltonians
   * - :doc:`tbkit.moire <reference/moire>`
     - Supercells, twisted bilayers, band unfolding
   * - :doc:`tbkit.bridges <reference/bridges>`
     - From a crystal to a finite sample, and back
   * - :doc:`tbkit.fitting <reference/fitting>`
     - Parameters fitted to reference bands

Plot and save
-------------

Figures, animations, model files, other codes.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.plot <reference/plot>`
     - Figures of finite systems
   * - :doc:`tbkit.save <reference/save>`
     - Write figures and animations to files
   * - :doc:`tbkit.io <reference/io>`
     - Save and load models, read Wannier90 files
   * - :doc:`tbkit.interop <reference/interop>`
     - Kwant, PythTB, pybinding, TBmodels, ASE, Z2Pack, qsymm
   * - :doc:`tbkit.units <reference/units>`
     - eV, angstrom, tesla, kelvin, siemens

Spectra and occupations
-----------------------

Densities of states, filling, large systems, localization.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.dos <reference/dos>`
     - Broadened and tetrahedron methods
   * - :doc:`tbkit.occupation <reference/occupation>`
     - Fermi-Dirac distribution and Fermi level
   * - :doc:`tbkit.kpm <reference/kpm>`
     - Spectra and conductivities of very large systems
   * - :doc:`tbkit.localization <reference/localization>`
     - Localization lengths and level statistics
   * - :doc:`tbkit.projected <reference/projected>`
     - Disorder in one band

Topology and symmetry
---------------------

Beyond the invariants of KSpace.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.topology <reference/topology>`
     - Bott index, entanglement spectrum, Weyl points
   * - :doc:`tbkit.higher_order <reference/higher_order>`
     - Nested Wilson loops, quadrupole moment, corner charges
   * - :doc:`tbkit.symmetry <reference/symmetry>`
     - Space-group operations, irreps, symmetry indicators
   * - :doc:`tbkit.wannier <reference/wannier>`
     - Maximally localized Wannier functions
   * - :doc:`tbkit.exceptional <reference/exceptional>`
     - Band touchings of non-Hermitian models

Transport and response
----------------------

Currents, light and screening.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.transport <reference/transport>`
     - Conductance and scattering between leads
   * - :doc:`tbkit.transient <reference/transient>`
     - Currents under time-dependent voltages
   * - :doc:`tbkit.electrostatics <reference/electrostatics>`
     - Self-consistent potential of gated devices
   * - :doc:`tbkit.boltzmann <reference/boltzmann>`
     - Conductivity, thermopower, magnetoresistance of a metal
   * - :doc:`tbkit.optics <reference/optics>`
     - Optical conductivity, shift current, nonlinear Hall effect
   * - :doc:`tbkit.screening <reference/screening>`
     - Lindhard response, plasmons, impurities

Interactions and superconductivity
----------------------------------

Mean field and exact diagonalization.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.meanfield <reference/meanfield>`
     - Hubbard and Hartree-Fock
   * - :doc:`tbkit.manybody <reference/manybody>`
     - Small interacting clusters
   * - :doc:`tbkit.bdg <reference/bdg>`
     - Bogoliubov-de Gennes models

Time and driving
----------------

Dynamics and Floquet theory.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.propagation <reference/propagation>`
     - Time evolution of wavepackets
   * - :doc:`tbkit.floquet <reference/floquet>`
     - Periodically driven models

Internals
---------

For contributors.

.. list-table::
   :widths: 30 70

   * - :doc:`tbkit.error_handling <reference/error_handling>`
     - The checks behind the error messages

.. toctree::
   :hidden:
   :caption: Build a model

   tbkit.lattice <reference/lattice>
   tbkit.lattices <reference/lattices>
   tbkit.system <reference/system>
   tbkit.kspace <reference/kspace>
   tbkit.models <reference/models>
   tbkit.orbital <reference/orbital>
   tbkit.slater_koster <reference/slater_koster>
   tbkit.graphene <reference/graphene>
   tbkit.neighbours <reference/neighbours>
   tbkit.values <reference/values>
   tbkit.continuum <reference/continuum>
   tbkit.moire <reference/moire>
   tbkit.bridges <reference/bridges>
   tbkit.fitting <reference/fitting>

.. toctree::
   :hidden:
   :caption: Plot and save

   tbkit.plot <reference/plot>
   tbkit.save <reference/save>
   tbkit.io <reference/io>
   tbkit.interop <reference/interop>
   tbkit.units <reference/units>

.. toctree::
   :hidden:
   :caption: Spectra and occupations

   tbkit.dos <reference/dos>
   tbkit.occupation <reference/occupation>
   tbkit.kpm <reference/kpm>
   tbkit.localization <reference/localization>
   tbkit.projected <reference/projected>

.. toctree::
   :hidden:
   :caption: Topology and symmetry

   tbkit.topology <reference/topology>
   tbkit.higher_order <reference/higher_order>
   tbkit.symmetry <reference/symmetry>
   tbkit.wannier <reference/wannier>
   tbkit.exceptional <reference/exceptional>

.. toctree::
   :hidden:
   :caption: Transport and response

   tbkit.transport <reference/transport>
   tbkit.transient <reference/transient>
   tbkit.electrostatics <reference/electrostatics>
   tbkit.boltzmann <reference/boltzmann>
   tbkit.optics <reference/optics>
   tbkit.screening <reference/screening>

.. toctree::
   :hidden:
   :caption: Interactions and superconductivity

   tbkit.meanfield <reference/meanfield>
   tbkit.manybody <reference/manybody>
   tbkit.bdg <reference/bdg>

.. toctree::
   :hidden:
   :caption: Time and driving

   tbkit.propagation <reference/propagation>
   tbkit.floquet <reference/floquet>

.. toctree::
   :hidden:
   :caption: Internals

   tbkit.error_handling <reference/error_handling>

.. The reference used to be this one page: send its old anchors
   (tbkit.html#tbkit.kspace.KSpace) to the page of their module.

.. raw:: html

   <script>
   (function () {
     var m = /^#(?:module-)?tbkit\.([a-z_]+)/.exec(location.hash);
     if (m) location.replace('reference/' + m[1] + '.html' + location.hash);
   })();
   </script>
