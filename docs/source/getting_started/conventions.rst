Conventions
===========

What the numbers mean. The code on this page is run by the test suite.

.. code-block:: python

   import numpy as np
   from tbkit import KSpace, Lattice, System, lattices, models

Units
-----

tbkit has no built-in units. You choose the energy unit with the hoppings and
the length unit with the lattice; the rest follows.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Quantity
     - Unit in tbkit
     - Convert with
   * - Energy
     - that of the hoppings
     -
   * - Length
     - that of the lattice vectors
     -
   * - Wave vector
     - radian / length (the :math:`2\pi` is included)
     -
   * - Magnetic field
     - flux quanta :math:`h/e` per unit area
     - :func:`~tbkit.units.flux_density`, :func:`~tbkit.units.tesla`
   * - Temperature
     - energy (:math:`k_B = 1`)
     - :func:`~tbkit.units.thermal_energy`, :func:`~tbkit.units.kelvin`
   * - Conductance
     - :math:`e^2/h`
     - :func:`~tbkit.units.siemens`
   * - Time
     - :math:`\hbar` / energy
     - :func:`~tbkit.units.seconds`

:mod:`tbkit.units` assumes hoppings in eV and lengths in angstrom.

Sign of the hoppings
--------------------

``'t'`` is the matrix element :math:`H_{ij}` itself. No minus sign is added:
for :math:`H = -t\sum c_i^\dagger c_j`, pass ``-t``.

.. code-block:: python

   pair = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}],
                  prim_vec=[(1., 0.)])
   pair.get_lattice(n1=2)
   dimer = System(pair)
   dimer.set_hopping([{'n': 1, 't': -1.}])
   dimer.get_ham()
   print(dimer.ham.toarray()[0, 1].real)   # -1.0

Two ways to name a hopping
--------------------------

By neighbour order
   ``{'n': 1, 't': -1.}`` sets every nearest-neighbour bond, ``'n': 2`` every
   second-neighbour bond. Add ``'ang'`` (degrees) or ``'tag'`` (such as
   ``'ab'``) to select some of them. Works for
   :class:`~tbkit.system.System` and :class:`~tbkit.kspace.KSpace`.

By cell
   ``{'i': 0, 'j': 1, 'R': (-1, 0), 't': -1.}`` is the hopping between orbital
   ``i`` of the home cell and orbital ``j`` of the cell
   :math:`\mathbf{R} = n_1\mathbf{a}_1 + n_2\mathbf{a}_2`. For
   :class:`~tbkit.kspace.KSpace` only.

Give each bond **once**: its Hermitian conjugate is added for you. Pass
``hermitian=False`` to :meth:`KSpace.set_hopping
<tbkit.kspace.KSpace.set_hopping>` for a non-reciprocal model. The two forms
below give the same Hamiltonian:

.. code-block:: python

   by_order = KSpace(lattices.honeycomb())
   by_order.set_hopping([{'n': 1, 't': -1.}])

   by_cell = KSpace(lattices.honeycomb())
   by_cell.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': -1.},
                        {'i': 0, 'j': 1, 'R': (-1, 0), 't': -1.},
                        {'i': 0, 'j': 1, 'R': (0, -1), 't': -1.}])

   k = np.array([0.3, 0.7])
   print(np.allclose(by_order.get_ham(k), by_cell.get_ham(k)))   # True

Sites, tags and bands
---------------------

- Orbitals, sites, bands and leads are numbered from 0. Orbitals follow the
  order of ``unit_cell``.
- Bands are sorted by increasing energy, so ``bands=[0]`` is the lowest.
- A tag names a sublattice, with 1 to 8 characters: ``'a'``, ``'Mo'``. For a
  pair, write ``'ab'`` when both have one character, and ``('Mo', 'S')``
  otherwise.

Bloch phase
-----------

:math:`H_{ij}(\mathbf{k}) = \sum_\mathbf{R} t_{ij}(\mathbf{R})\,
e^{i\mathbf{k}\cdot\mathbf{R}}`, with the cell vector :math:`\mathbf{R}` and
not the distance between the orbitals. The Hamiltonian is then periodic in
the reciprocal lattice:

.. code-block:: python

   from tbkit.kspace import reciprocal_vectors

   b1, b2 = (np.array(b) for b in reciprocal_vectors(by_order.lat.prim_vec))
   print(np.allclose(by_order.get_ham(k), by_order.get_ham(k + b1)))   # True

Eigenvalues do not depend on this choice. Berry phases and position matrix
elements can: where it matters, the method has a ``positions`` argument that
puts the orbital positions back.

Topology
--------

- The Berry curvature is :math:`\Omega = \partial_x A_y - \partial_y A_x`, with
  :math:`\mathbf{A} = i\langle u|\nabla_\mathbf{k}u\rangle`.
- :meth:`~tbkit.kspace.KSpace.hall_conductivity` equals the Chern number in a
  gap. It is the *negative* of the :math:`\sigma_{xy}` of Ohm's law.

.. code-block:: python

   haldane = models.haldane()
   print(round(haldane.chern_number(bands=[0])))         # 1
   print(round(haldane.hall_conductivity(e_fermi=0.)))   # 1

Transport
---------

- Leads are numbered in the order you attach them.
- ``tr.transmission(energies, lead_in, lead_out)`` takes the incoming lead
  first. ``SMatrix.transmission(lead_out, lead_in)`` follows the order of the
  matrix elements :math:`S_{\text{out},\text{in}}`.

Order of the calls
------------------

A :class:`~tbkit.system.System` is built step by step:

1. ``lat.get_lattice``, then edits of the geometry;
2. ``set_onsite`` and ``set_hopping``;
3. modifiers: disorder, defects, strain, magnetic field;
4. ``get_ham``, then ``get_eig``.

After a change in steps 2 or 3, call ``get_ham`` and ``get_eig`` again. A
:class:`~tbkit.kspace.KSpace` needs only the unit cell and the primitive
vectors, so it skips ``get_lattice``.
