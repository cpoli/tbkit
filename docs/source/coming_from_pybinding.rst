Coming from pybinding
=====================

If you already write `pybinding <https://docs.pybinding.site>`_ scripts, this
page shows how the same tasks are written in **tbkit**, where the two codes
use different conventions, and one model ported line by line. A model you
already have converts in one line, either way, with :mod:`tbkit.interop`::

    from tbkit.interop import from_pybinding, to_pybinding

    ks = from_pybinding(lattice)              # pybinding Lattice -> tbkit KSpace
    ham, positions = from_pybinding(model)    # pybinding Model (a finite sample) -> matrix
    lattice = to_pybinding(ks)                # tbkit KSpace -> pybinding Lattice

The first line also imports the lattices of pybinding's material repository,
for example ``from_pybinding(graphene.monolayer())``.

The same tasks side by side
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Task
     - pybinding 0.9.5
     - tbkit
   * - A lattice
     - ``pb.Lattice(a1=..., a2=...)``, then ``add_sublattices(('A', [x, y], energy))``
     - :class:`~tbkit.lattice.Lattice` ``(unit_cell, prim_vec)``, a tag and a
       position ``'r0'`` per sublattice
   * - Energies and hoppings
     - Part of the lattice: ``add_hoppings(([0, 0], 'A', 'B', t))``
     - Part of the model: ``set_onsite({'a': delta})`` and ``set_hopping``, on a
       :class:`~tbkit.system.System` or a :class:`~tbkit.kspace.KSpace`
   * - An infinite crystal
     - ``pb.Model(lattice, pb.translational_symmetry())``
     - ``KSpace(lat)``
   * - A band structure
     - ``solver.calc_bands(k1, k2, k3)``
     - ``ks.get_bands(k_points)``; ``ks.plot_bands()`` along a standard path
   * - A finite shape
     - ``pb.rectangle``, ``pb.circle``, ``pb.regular_polygon``, combined by set
       operations
     - ``lat.get_lattice(n1, n2)``, then ``boundary_line``, ``ellipse_in``,
       ``ellipse_out``, or ``remove_sites`` with any condition on ``lat.coor``
   * - Dangling sites
     - ``lattice.min_neighbors = 2``
     - ``lat.remove_dangling()``
   * - Onsite and hopping modifiers
     - ``@pb.onsite_energy_modifier``, ``@pb.hopping_energy_modifier``
     - A function as the value, ``set_onsite({'a': f})`` or ``{'n': 1, 't': g}``;
       its parameters are given to ``sys.get_ham(**params)``
   * - A magnetic field
     - ``graphene.constant_magnetic_field(B)``, or a hopping modifier
     - ``sys.set_magnetic_field(alpha)``, or ``sys.set_peierls_phase(phase)``
   * - Strain and disorder
     - ``@pb.site_position_modifier``, ``@pb.site_state_modifier``
     - Edit ``lat.coor`` and call ``lat.remove_sites`` before the hoppings are
       set
   * - All eigenstates
     - ``pb.solver.lapack(model)``
     - ``sys.get_eig(eigenvec=True)``, then ``sys.en`` and ``sys.rn``
   * - Some eigenstates
     - ``pb.solver.arpack(model, k=20, sigma=0)``
     - ``sys.get_eig_sparse(n_eig=20, sigma=0.)``, or ``sys.get_eig_window`` for
       every state between two energies
   * - Kernel polynomials
     - ``kpm = pb.kpm(model)``, then ``kpm.calc_dos``, ``kpm.calc_ldos``,
       ``kpm.calc_conductivity``
     - :func:`tbkit.kpm.dos`, :func:`tbkit.kpm.ldos`,
       :func:`tbkit.kpm.conductivity`, on ``sys.ham``

Differences of convention
-------------------------

- **Bloch phases.** Both codes take the amplitude
  :math:`\langle i,\mathbf{0}|H|j,\mathbf{R}\rangle` and add its conjugate, so
  hopping lists translate one to one. pybinding's phases are
  :math:`e^{-i\mathbf{k}\cdot\mathbf{R}}` and tbkit's
  :math:`e^{i\mathbf{k}\cdot\mathbf{R}}`: pybinding's :math:`H(\mathbf{k})` is
  tbkit's :math:`H(-\mathbf{k})`. Without time-reversal symmetry, compare
  the bands at opposite k-points.
- **Precision.** pybinding computes in single precision unless the model has
  ``pb.force_double_precision()``, and stores the k-point in single precision
  even then. tbkit always computes in double precision.
- **Units.** pybinding works in nm, eV and tesla. tbkit has no units: energies
  and lengths are those you give. ``set_magnetic_field`` takes the field in flux
  quanta per unit area, and :func:`tbkit.units.flux_density` converts tesla to
  :math:`h/e` per square angstrom (multiply by 100 for coordinates in nm).
- **KPM resolution.** pybinding takes a ``broadening`` in energy and deduces the
  number of moments. tbkit takes the number of moments, ``n_moments``.
- **Order of operations.** pybinding applies the shape and the modifiers when it
  builds the ``Model``. In tbkit each call acts at once: cut the lattice first,
  then set the hoppings, then the field and the disorder.

A graphene quantum dot, ported line by line
-------------------------------------------

Graphene with a staggered potential (:math:`\pm 0.1` eV): its bands at
:math:`\Gamma`, K and a general point, then a dot of radius 3 nm in a field of
50 T, its first levels above the edge states, and the local density of
states at its centre. The dots have the same 1076 sites, and all numbers agree to
:math:`10^{-6}` or better. What remains comes from the single-precision
k-points and from pybinding's older value of :math:`\hbar`.

pybinding (shown, not run when the docs are built):

.. literalinclude:: migration/original/pybinding_dot.py
   :language: python
   :start-at: import numpy as np

tbkit (run, with its assertions, when the docs are built):

.. literalinclude:: migration/pybinding_dot.py
   :language: python
   :start-at: import numpy as np

What tbkit adds, and what it does not do
----------------------------------------

The same lattice also gives quantum transport between leads
(:class:`~tbkit.transport.Transport`), band topology, Hall, optical and
thermoelectric responses, superconductivity and mean field, and non-Hermitian
and driven models (see the :doc:`tutorial` and the :doc:`example gallery
</api/gallery/index>`).

tbkit has no repository of materials, only the named models of
:mod:`tbkit.models`, and no polygon shapes. Build such samples with
pybinding and import the matrix.
