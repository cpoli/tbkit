Troubleshooting
===============

Error messages
--------------

``Run method lat.get_lattice first.``
   A :class:`~tbkit.system.System` needs sites. Call ``lat.get_lattice(n1, n2)``
   before you create it.

``Run method set_hopping first``
   Modifiers (disorder, defects, magnetic field) act on existing bonds. Call
   ``set_hopping`` before them.

``Run method system.get_ham first.``
   Call ``get_ham()`` before ``get_eig()``, and again after each change to
   the model.

``Run method get_eig(eigenvec=True) first``
   Eigenvectors are not computed by default. Call ``get_eig(eigenvec=True)``.

``Use kspace.set_onsite for i == j and R == 0``
   An onsite energy is not a hopping: set it with
   :meth:`~tbkit.kspace.KSpace.set_onsite`.

``"R" must be a tuple of ... integers``
   ``R`` counts unit cells along each primitive vector: ``(1,)`` for a chain,
   ``(1, 0)`` in 2D, ``(1, 0, 0)`` in 3D.

``The hoppings refer to sites that no longer exist.``
   The lattice was edited after ``set_hopping``. Edit the geometry first, then
   set the hoppings.

``No hoppings with parameters ...``
   No bond has this neighbour order, angle and tag. List the ones that exist
   with :meth:`~tbkit.system.System.print_distances`.

Results that look wrong
-----------------------

**My changes have no effect.** ``ham``, ``en`` and ``rn`` are not updated
automatically. Call ``get_ham`` and ``get_eig`` again.

**The Chern number changes with the mesh.** Either the gap is very small and
the mesh needs more points (``nk``), or the chosen bands touch another band and
have no Chern number of their own. Look at the gap with :meth:`~tbkit.kspace.KSpace.plot_bands`, and pass the whole
group of touching bands: ``chern_number(bands=[0, 1])``.

**The Chern number has the opposite sign to a paper.** It depends on the
orientation of the lattice and on the sign of the phases. See
:doc:`conventions`.

**There are states inside the gap of a finite sample.** They are often edge
states. Plot one with :meth:`~tbkit.plot.Plot.intensity_disk`, or remove the
edges with periodic boundaries, ``System(lat, periodic=True)``.

**A flake has zero-energy states I did not expect.** Sites with a single
neighbour can cause them. Remove these sites with
:meth:`~tbkit.lattice.Lattice.remove_dangling`.

My calculation is slow
----------------------

``get_eig`` finds every level with a dense matrix: the time grows as the cube
of the number of sites, and the memory as its square. For a large lattice, ask
for less:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - You need
     - Use
   * - A few levels near an energy
     - :meth:`~tbkit.system.System.get_eig_sparse`
   * - Every level in an energy window
     - :meth:`~tbkit.system.System.get_eig_window`
   * - A density of states or a conductivity
     - :mod:`tbkit.kpm`, with no diagonalization
   * - The time evolution of a state
     - :func:`tbkit.kpm.time_evolution`
   * - The conductance of a long device
     - :class:`~tbkit.transport.RecursiveTransport`
   * - A calculation over many k-points
     - :meth:`~tbkit.kspace.KSpace.set_workers`, which runs it on several threads

.. code-block:: python

   from tbkit import System, lattices

   lat = lattices.square()
   lat.get_lattice(n1=60, n2=60)          # 3600 sites
   large = System(lat)
   large.set_hopping([{'n': 1, 't': -1.}])
   large.get_ham()
   large.get_eig_sparse(n_eig=6, sigma=-4.)
   print(len(large.en))                   # 6

No figure appears
-----------------

The plotting methods return a matplotlib figure. In a script, call
``plt.show()`` or ``fig.savefig('bands.png')``. In a notebook, make the figure
the last line of the cell.

Ask for help
------------

Open an `issue <https://github.com/cpoli/tbkit/issues>`__ with a short script
that shows the problem, the full error message, and ``tbkit.__version__``.
