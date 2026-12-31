Quickstart
==========

Five short steps, from a lattice to a topological edge state. Each block
continues the one before it, so you can paste them into one script or
notebook. In a script, add ``plt.show()`` at the end to see the figures.

tbkit has two main objects, and both start from a
:class:`~tbkit.lattice.Lattice`:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - :class:`~tbkit.system.System`
     - :class:`~tbkit.kspace.KSpace`
   * - Describes
     - a finite sample, in real space
     - an infinite crystal, in reciprocal space
   * - Use it for
     - edges, defects, disorder, transport
     - bands, topology, optical and Hall responses
   * - Gives
     - energy levels and states
     - bands :math:`E_n(\mathbf{k})`

1. Build a graphene flake
-------------------------

A lattice is a unit cell and its primitive vectors.
:mod:`tbkit.lattices` has the common ones.

.. plot::
   :include-source:
   :context: reset

   import numpy as np
   import matplotlib.pyplot as plt
   from tbkit import KSpace, Plot, System, lattices

   lat = lattices.honeycomb()
   lat.get_lattice(n1=6, n2=6)    # 6 x 6 unit cells
   lat.remove_dangling()          # drop the sites with a single neighbour

   flake = System(lat)
   flake.set_hopping([{'n': 1, 't': -1.}])   # 'n': 1, nearest neighbours

   fig = Plot(flake).lattice(ms=12, lw=2, plt_hop=True)

2. Solve it
-----------

Build the Hamiltonian, then diagonalize it. The energies are in
``flake.en``, in increasing order.

.. plot::
   :include-source:
   :context: close-figs

   flake.get_ham()
   flake.get_eig(eigenvec=True)

   print(flake.lat.sites)                 # 70
   print(np.allclose(flake.en, -flake.en[::-1]))   # True

   fig = Plot(flake).spectrum()

The spectrum is symmetric about zero because the hoppings only connect the
two sublattices.

3. Compute a band structure
---------------------------

For the infinite crystal, use the same lattice and the same hoppings in a
:class:`~tbkit.kspace.KSpace`.
:func:`~tbkit.kspace.high_symmetry_path` picks the path.

.. plot::
   :include-source:
   :context: close-figs

   from tbkit.kspace import high_symmetry_path

   graphene = KSpace(lattices.honeycomb())
   graphene.set_hopping([{'n': 1, 't': -1.}])

   points, labels = high_symmetry_path(graphene.lat)
   graphene.k_path(points, nk=60)
   fig = graphene.plot_bands(node_labels=labels)

The two bands touch at K: the Dirac point.

4. Get a topological invariant
------------------------------

:mod:`tbkit.models` holds named models, each in one call. The Haldane model
opens a gap at the Dirac points, and its lower band has a Chern number.

.. code-block:: python

   from tbkit import models

   haldane = models.haldane(t1=1., t2=0.1, phi=np.pi/2, M=0.)
   print(haldane.chern_number(bands=[0]))   # 1.0

   trivial = models.haldane(t1=1., t2=0.1, phi=np.pi/2, M=1.)
   print(abs(trivial.chern_number(bands=[0])) < 1e-10)   # True

5. See the edge state
---------------------

A nonzero Chern number means states on the edge of a finite sample.
:func:`~tbkit.bridges.finite_system` cuts one out of the crystal.

.. plot::
   :include-source:
   :context: close-figs

   from tbkit import models
   from tbkit.bridges import finite_system

   haldane = models.haldane(t1=1., t2=0.1, phi=np.pi/2, M=0.)
   sample = finite_system(haldane, (12, 12))
   sample.get_ham()
   sample.get_eig(eigenvec=True)

   state = np.argmin(np.abs(sample.en))      # the level closest to E = 0
   fig = Plot(sample).intensity_disk(sample.intensity[:, state], s=1500.)

Where next
----------

- The :doc:`tutorial </tutorial>` goes through every part of the package.
- :doc:`/how_to` finds the function for a task.
- :doc:`conventions` says what the units and signs are.
- The :doc:`example gallery </api/gallery/index>` has scripts to start from.
