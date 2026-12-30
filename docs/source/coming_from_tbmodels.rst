Coming from TBmodels
====================

If you already write `TBmodels <https://tbmodels.greschd.ch>`_ scripts, this
page shows how the same tasks are written in **tbkit**, where the two codes
use different conventions, and one model ported line by line. A model you
already have converts in one line, either way, with :mod:`tbkit.interop`::

    from tbkit.interop import from_tbmodels, to_tbmodels

    ks = from_tbmodels(model)   # TBmodels Model -> tbkit KSpace
    model = to_tbmodels(ks)     # tbkit KSpace -> TBmodels Model

The import is also the way to read a TBmodels HDF5 file:
``from_tbmodels(tbmodels.io.load('model.hdf5'))``.

The same tasks side by side
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Task
     - TBmodels 1.4
     - tbkit
   * - A model
     - ``Model(on_site=[...], pos=[...], uc=[...], dim=2)``, orbitals in
       reduced coordinates
     - :class:`~tbkit.lattice.Lattice` ``(unit_cell, prim_vec)``, a tag and a
       Cartesian position ``'r0'`` per orbital, then
       ``model = KSpace(lat)`` and ``model.set_onsite({'a': -delta, 'b': delta})``
   * - Hoppings
     - ``model.add_hop(t1, 0, 1, [0, 0])``, one call per hopping
     - ``model.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': t1}, ...])``,
       one list
   * - The Hamiltonian
     - ``model.hamilton(k)``
     - ``model.get_ham(k)``
   * - The bands
     - ``model.eigenval(k_points)``
     - ``model.get_bands(k_points)``; ``model.plot_bands()`` along a standard
       path
   * - Wannier90 files
     - ``Model.from_wannier_files(hr_file=..., win_file=...)``
     - :func:`tbkit.io.read_wannier90`, or :func:`tbkit.io.read_wannier90_tb`
       with the position matrix elements
   * - A supercell
     - ``model.supercell([2, 1])``
     - :func:`tbkit.moire.supercell` ``(model, [[2, 0], [0, 1]])``, which also
       unfolds the bands
   * - Saving
     - ``model.to_hdf5_file``, ``model.to_hr_file``
     - :func:`tbkit.io.save_model`, :func:`tbkit.io.write_wannier90`
   * - Symmetrizing
     - ``model.symmetrize(symmetries, full_group=...)``, with operations of
       ``symmetry-representation``
     - :func:`tbkit.symmetry.symmetrize`, with
       :class:`~tbkit.symmetry.Operation`; :func:`~tbkit.symmetry.find_symmetries`
       finds them
   * - Topological invariants
     - Z2Pack, on ``model.hamilton``
     - ``model.chern_number(0)``, ``model.z2_invariant(bands)``,
       ``model.wannier_flow(bands)``; or Z2Pack too, with
       :func:`tbkit.interop.to_z2pack`

Differences of convention
-------------------------

- **Hoppings.** Both codes take the amplitude
  :math:`\langle i,\mathbf{0}|H|j,\mathbf{R}\rangle` and add its conjugate, so
  hopping lists translate one to one. TBmodels *stores* half of the
  Hamiltonian, though: ``model.hop[(0, 0)]`` holds half of the on-site terms.
  Read a model through :func:`~tbkit.interop.from_tbmodels` rather than from
  ``model.hop``.
- **k-points.** TBmodels takes k in reduced coordinates, tbkit's ``get_ham``
  and ``get_bands`` in Cartesian coordinates: multiply by the matrix whose
  rows are the reciprocal vectors,
  ``k_red @ np.array(reciprocal_vectors(lat.prim_vec))``.
- **Bloch phases.** TBmodels' default (``convention=2``) is tbkit's periodic
  gauge :math:`e^{i\mathbf{k}\cdot\mathbf{R}}`: the matrices are equal, not only
  their eigenvalues. ``convention=1`` includes the orbital positions; tbkit's
  Berry phases add them by default (``positions=True``).
- **Occupation.** TBmodels stores a number of occupied bands (``occ``). tbkit
  takes the bands, or the Fermi level, as an argument of each function.

The Haldane model, ported line by line
--------------------------------------

The Haldane model (:math:`\Delta = 0.2`, :math:`t_1 = -1`, :math:`t_2 = 0.15`,
:math:`\phi = \pi/2`): its bands at :math:`\Gamma`, K, M and a general point,
the Bloch Hamiltonian there, and the bands of a doubled cell. TBmodels and tbkit agree to :math:`10^{-12}`.

TBmodels (shown, not run when the docs are built):

.. literalinclude:: migration/original/tbmodels_haldane.py
   :language: python
   :start-at: import numpy as np

tbkit (run, with its assertions, when the docs are built):

.. literalinclude:: migration/tbmodels_haldane.py
   :language: python
   :start-at: import numpy as np

What tbkit adds, and what it does not do
----------------------------------------

The same model also gives Hall, optical and thermoelectric responses,
superconductivity and mean field, and the same lattice gives real-space models
(disorder, magnetic fields, defects) and quantum transport (see the
:doc:`tutorial` and the :doc:`example gallery </api/gallery/index>`).

tbkit has no counterpart of ``model.fold_model``, ``model.slice_orbitals`` or ``model.construct_kdotp``. Do these with TBmodels
and import the result.
