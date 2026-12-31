Installation
============

tbkit needs Python 3.10 or later. NumPy, SciPy and matplotlib are installed
with it.

.. tab-set::

   .. tab-item:: pip

      .. code-block:: bash

         pip install tbkit

   .. tab-item:: conda

      .. code-block:: bash

         conda install -c conda-forge tbkit

   .. tab-item:: From source

      .. code-block:: bash

         git clone https://github.com/cpoli/tbkit.git
         cd tbkit
         pip install -e .

Check the installation
----------------------

.. code-block:: python

   import tbkit
   from tbkit import models

   print(tbkit.__version__)
   print(models.haldane().chern_number(bands=[0]))   # 1.0

The second line computes the Chern number of the Haldane model.

Optional packages
-----------------

tbkit works without any of these. It imports them only when you call a
function that needs them.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - To
     - Install
     - Used by
   * - Discretize a symbolic k·p Hamiltonian
     - ``pip install "tbkit[continuum]"`` (SymPy)
     - :func:`tbkit.continuum.discretize_symbolic`
   * - Speed up transport with wide leads
     - ``conda install -c conda-forge python-mumps``
     - :class:`~tbkit.transport.Transport`, automatically
   * - Exchange models with ASE, PythTB, TBmodels, Z2Pack, qsymm, pybinding or Kwant
     - that package
     - :mod:`tbkit.interop`

Upgrade
-------

.. code-block:: bash

   pip install --upgrade tbkit

The `changelog <https://github.com/cpoli/tbkit/blob/master/CHANGELOG.md>`__
lists what each release adds, and which results a bug fix changes.

.. note::

   These pages follow the development version. If a function is missing from
   your installation, compare ``tbkit.__version__`` with the changelog.

Next: the :doc:`quickstart`.
