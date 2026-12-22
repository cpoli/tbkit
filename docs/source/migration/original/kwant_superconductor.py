"""Kwant's half of the second model of "Coming from Kwant" (not run in CI).

A normal wire, a tunnel barrier and a superconductor (after Kwant's tutorial,
"Superconductors: orbital degrees of freedom, conservation laws and
symmetries"). Run it with Kwant 1.5 installed; it prints the numbers that the
tbkit version (``docs/source/migration/kwant_superconductor.py``) asserts.
"""
import kwant
import numpy as np
import tinyarray

tau_x = tinyarray.array([[0, 1], [1, 0]])
tau_z = tinyarray.array([[1, 0], [0, -1]])
t, W, L = 1., 10, 10
mu, gap, barrier = 0.4, 0.1, 1.5


def onsite(site):                    # barrier at x = 3, superconductor from x = 4
    x = site.pos[0]
    return (4 * t - mu + barrier * (x == 3)) * tau_z + gap * (x >= 4) * tau_x


lat = kwant.lattice.square(norbs=2)  # electron and hole on every site
syst = kwant.Builder()
syst[(lat(x, y) for x in range(L) for y in range(W))] = onsite
syst[lat.neighbors()] = -t * tau_z

lead0 = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)), conservation_law=-tau_z)
lead0[(lat(0, j) for j in range(W))] = (4 * t - mu) * tau_z
lead0[lat.neighbors()] = -t * tau_z
lead1 = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
lead1[(lat(0, j) for j in range(W))] = (4 * t - mu) * tau_z + gap * tau_x
lead1[lat.neighbors()] = -t * tau_z
syst.attach_lead(lead0)
syst.attach_lead(lead1)
fsyst = syst.finalized()


def conductance(energy):             # N - R_ee + R_he; block 0: electrons, 1: holes
    s = kwant.smatrix(fsyst, energy)
    return (s.submatrix((0, 0), (0, 0)).shape[0]
            - s.transmission((0, 0), (0, 0)) + s.transmission((0, 1), (0, 0)))


energies = [0.02, 0.06, 0.12, 0.2]
print('G =', np.round([conductance(e) for e in energies], 13).tolist())
