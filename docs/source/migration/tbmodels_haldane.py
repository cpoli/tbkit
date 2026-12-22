"""The worked model of "Coming from TBmodels", ported line by line to tbkit.

The Haldane model on the honeycomb lattice. The expected numbers are those
TBmodels 1.4 prints for the same model (``original/tbmodels_haldane.py``).
"""
import numpy as np

from tbkit.kspace import KSpace, reciprocal_vectors
from tbkit.lattice import Lattice
from tbkit.moire import supercell

delta, t1, t2 = 0.2, -1., 0.15

a1, a2 = np.array([1., 0.]), np.array([1 / 2, np.sqrt(3) / 2])
lat = Lattice(unit_cell=[{'tag': 'a', 'r0': tuple((a1 + a2) / 3)},       # Cartesian positions
                         {'tag': 'b', 'r0': tuple(2 * (a1 + a2) / 3)}],
              prim_vec=[tuple(a1), tuple(a2)])
model = KSpace(lat)
model.set_onsite({'a': -delta, 'b': delta})
model.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': t1} for R in [(0, 0), (-1, 0), (0, -1)]]
                  + [{'i': 0, 'j': 0, 'R': R, 't': t2 * 1j} for R in [(1, 0), (-1, 1), (0, -1)]]
                  + [{'i': 1, 'j': 1, 'R': R, 't': t2 * 1j} for R in [(-1, 0), (1, -1), (0, 1)]])

B = np.array(reciprocal_vectors(lat.prim_vec))       # rows b1, b2
k = np.array([[0, 0], [2 / 3, 1 / 3], [1 / 2, 0], [0.1, 0.3]]) @ B       # Cartesian coordinates
energies = model.get_bands(k)
ham = model.get_ham(k[3])

# the cell doubled along a1, at (0.2, 0.3) in units of its own reciprocal vectors
double = supercell(model, [[2, 0], [0, 1]])
B2 = np.array(reciprocal_vectors(double.lat.prim_vec))
folded = double.get_bands(np.array([[0.2, 0.3]]) @ B2)[0]

# TBmodels 1.4: model.eigenval(k_red), model.hamilton(k_red[3]), model.supercell([2, 1])
assert np.allclose(energies, [[-3.0066592756746, 3.0066592756746], [-0.579422863406, 0.579422863406],
                              [-1.0198039027186, 1.0198039027186],
                              [-2.1816650646417, 2.1816650646417]], atol=1e-12)
assert np.allclose(ham, [[-0.3763355756877, -1.5 + 1.5388417685876j],
                         [-1.5 - 1.5388417685876j, 0.3763355756877]], atol=1e-12)
assert np.allclose(folded, [-2.1816650646417, -0.6671384052653, 0.6671384052653, 2.1816650646417],
                   atol=1e-12)
print('E =', np.round(energies, 13).tolist())
print('H(k) =', np.round(ham, 13).tolist())
print('E_supercell =', np.round(folded, 13).tolist())
print('C =', round(model.chern_number(0, nk=60), 13))        # with TBmodels, a job for Z2Pack
