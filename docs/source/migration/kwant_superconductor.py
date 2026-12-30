"""The second model of "Coming from Kwant", ported line by line to tbkit.

A normal wire, a tunnel barrier and a superconductor (after Kwant's tutorial,
"Superconductors: orbital degrees of freedom, conservation laws and
symmetries"). The expected conductances are those Kwant 1.5 prints for the
same model (``original/kwant_superconductor.py``).
"""
import numpy as np
import scipy.sparse as sp

import tbkit.lattices as lattices
from tbkit.system import System
from tbkit.transport import Transport

tau_x = np.array([[0., 1.], [1., 0.]])
tau_z = np.array([[1., 0.], [0., -1.]])
t, W, L = 1., 10, 10
mu, gap, barrier = 0.4, 0.1, 1.5

lat = lattices.square()
lat.get_lattice(n1=L, n2=W)
syst = System(lat)                   # the wire of one electron: one orbital per site
syst.set_onsite({'a': 4 * t - mu})
syst.set_hopping([{'n': 1, 't': -t}])
syst.get_ham()
x = lat.coor['x']                    # barrier at x = 3, superconductor from x = 4
ham = sp.kron(syst.ham + sp.diags(barrier * np.isclose(x, 3.)), tau_z) \
    + sp.kron(sp.diags(gap * (x > 3.5)), tau_x)     # orbitals 2s and 2s + 1 of the site s

h0 = (4 * t - mu) * np.eye(W) - t * (np.eye(W, k=1) + np.eye(W, k=-1))   # a cell of the wire
hop = np.kron(-t * np.eye(W), tau_z)


def orbitals(column):                # of the sites of a column, by increasing y
    sites = np.flatnonzero(np.isclose(x, column))
    sites = sites[np.argsort(lat.coor['y'][sites])]
    return (2 * sites[:, None] + np.arange(2)).ravel().tolist()


tr = Transport(ham.tocsr())
tr.add_lead(np.kron(h0, tau_z), hop, hop, orbitals(0),
            conservation_law=np.kron(np.eye(W), -tau_z))
tr.add_lead(np.kron(h0, tau_z) + gap * np.kron(np.eye(W), tau_x), hop, hop, orbitals(L - 1))


def conductance(energy):             # N - R_ee + R_he; block 0: electrons, 1: holes
    s = tr.smatrix(energy)
    return (s.submatrix((0, 0), (0, 0)).shape[0]
            - s.transmission((0, 0), (0, 0)) + s.transmission((0, 1), (0, 0)))


energies = [0.02, 0.06, 0.12, 0.2]
G = [conductance(e) for e in energies]

# Kwant 1.5: the same formula with kwant.smatrix(fsyst, energy)
assert np.allclose(G, [0.0726673799341, 0.1082169295213, 0.9583745164116, 0.8218320146729],
                   atol=1e-11)
print('G =', np.round(G, 13).tolist())
