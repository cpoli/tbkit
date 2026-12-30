The SSH chain: a first topological insulator
============================================

A chain whose bonds alternate between weak and strong is an insulator. If
it ends on a weak bond, it also has a state at each end, at zero energy.
This module explains why, from the 2x2 Bloch Hamiltonian to the symmetry
that protects these states.

.. notebooklite:: notebooks/ssh.ipynb
   :new_tab: True
   :new_tab_button_text: Open the notebook in the browser

The first start takes a minute, while the browser downloads Python and
tbkit. Your work stays in this browser: download the notebook to keep it.

To work on your own computer instead, download the notebook and open it in
Jupyter:

* :download:`the notebook <notebooks/ssh.ipynb>`
* :download:`the notebook with the solutions <notebooks/ssh_solutions.ipynb>`

**You need** Bloch's theorem, 2x2 matrices and a little NumPy.

**Time:** about two hours.

Exercises
---------

1. **The Bloch Hamiltonian.** Write the 2x2 matrix :math:`H(k)`.
2. **The gap.** Find it for any hoppings, and say when it closes.
3. **The winding number.** Count the turns of :math:`H(k)` around the
   origin, and compare with the Zak phase.
4. **From the bulk to the edge.** Count the states inside the gap of an open
   chain, and compare with the winding number.
5. **The zero mode.** Derive the shape of an edge state by hand.
6. **The symmetry.** Test chiral symmetry, and see which kind of disorder
   moves the edge states.

See also
--------

* :doc:`/api/gallery/topology/plot_ssh_model`: the same chain, and a defect
  between its two phases.
* :doc:`/api/gallery/topology/plot_zak_phase`: the Zak phase and the
  position of the electrons in the cell.
