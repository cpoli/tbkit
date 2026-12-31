Switch to tbkit
===============

Each guide shows the same tasks side by side in both codes, lists the
differences of convention, ports one model line by line, and says what tbkit
does not do.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - You use
     - Import a model
     - Export a model
   * - :doc:`Kwant <coming_from_kwant>`
     - :func:`~tbkit.interop.from_kwant_builder`, :func:`~tbkit.interop.from_kwant`
     - :func:`~tbkit.interop.to_kwant`
   * - :doc:`PythTB <coming_from_pythtb>`
     - :func:`~tbkit.interop.from_pythtb`
     - :func:`~tbkit.interop.to_pythtb`
   * - :doc:`pybinding <coming_from_pybinding>`
     - :func:`~tbkit.interop.from_pybinding`
     - :func:`~tbkit.interop.to_pybinding`
   * - :doc:`TBmodels <coming_from_tbmodels>`
     - :func:`~tbkit.interop.from_tbmodels`
     - :func:`~tbkit.interop.to_tbmodels`
   * - Wannier90
     - :func:`~tbkit.io.read_wannier90`, :func:`~tbkit.io.read_wannier90_tb`
     - :func:`~tbkit.io.write_wannier90`
   * - ASE
     - :func:`~tbkit.interop.lattice_from_ase`
     - :func:`~tbkit.interop.lattice_to_ase`
   * - qsymm
     - :func:`~tbkit.interop.from_qsymm`
     - :func:`~tbkit.interop.to_qsymm`
   * - Z2Pack
     -
     - :func:`~tbkit.interop.to_z2pack`

``from_kwant`` takes a finalized Kwant system and ``from_pybinding`` a lattice or
a model; the pages of :doc:`reference/interop` say what each function returns.

The conversion keeps the model, so you can compare the two codes on your own
system before you switch, or use tbkit for one step only, such as a topological
invariant.

.. toctree::
   :hidden:

   coming_from_kwant
   coming_from_pythtb
   coming_from_pybinding
   coming_from_tbmodels
