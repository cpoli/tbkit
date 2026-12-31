tbkit.system: Finite samples in real space
==========================================

A :class:`~tbkit.system.System` is a finite lattice with its onsite energies and
hoppings. It builds the sparse Hamiltonian and gives the energy levels, the
states and what follows from them: Green's functions, occupations, local Chern
marker. Call ``set_hopping``, then the modifiers, then ``get_ham``, then
``get_eig``.

.. automodule:: tbkit.system
   :members:
   :undoc-members:
   :show-inheritance:
