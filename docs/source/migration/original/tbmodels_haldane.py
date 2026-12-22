"""TBmodels' half of the worked model of "Coming from TBmodels" (not run in CI).

The Haldane model on the honeycomb lattice, its bands, a supercell and the
Hamiltonian at one k-point. Run it with TBmodels 1.4 installed; it prints the
numbers that the tbkit version (``docs/source/migration/tbmodels_haldane.py``)
asserts.
"""
import numpy as np
import tbmodels

delta, t1, t2 = 0.2, -1., 0.15

model = tbmodels.Model(on_site=[-delta, delta], dim=2, occ=1,
                       pos=[[1 / 3, 1 / 3], [2 / 3, 2 / 3]],      # reduced coordinates
                       uc=[[1, 0], [1 / 2, np.sqrt(3) / 2]])
for R in ([0, 0], [-1, 0], [0, -1]):
    model.add_hop(t1, 0, 1, R)
for R in ([1, 0], [-1, 1], [0, -1]):
    model.add_hop(t2 * 1j, 0, 0, R)
for R in ([-1, 0], [1, -1], [0, 1]):
    model.add_hop(t2 * 1j, 1, 1, R)

k_red = [[0, 0], [2 / 3, 1 / 3], [1 / 2, 0], [0.1, 0.3]]          # reduced coordinates
print('E =', np.round(model.eigenval(k_red), 13).tolist())
print('H(k) =', np.round(model.hamilton(k_red[3]), 13).tolist())
print('E_supercell =', np.round(model.supercell([2, 1]).eigenval([0.2, 0.3]), 13).tolist())
