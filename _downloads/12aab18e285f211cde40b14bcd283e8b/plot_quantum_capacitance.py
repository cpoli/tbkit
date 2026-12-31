'''
Quantum Capacitance of Graphene
===============================

A gate at the distance :math:`d` of a metal sheet stores the charge of the
geometric capacitance :math:`C_g = \\epsilon\\epsilon_0/d` per unit area. A
two-dimensional crystal has few states to fill: each added electron also
raises the Fermi level by the inverse of the density of states :math:`D`. The
gate voltage pays for both, and the two capacitances are in series (Luryi,
1988),

.. math::

    \\frac1C = \\frac{1}{C_g} + \\frac{1}{C_q}\\, ,\\qquad
    C_q = e^2\\frac{\\partial n}{\\partial\\mu}\\, .

In graphene :math:`D(E) = 2|E|/(\\pi\\hbar^2v^2)` vanishes at the Dirac point:
the capacitance has a dip there, filled by the temperature up to
:math:`C_q = e^2\\,4\\ln2\\,k_BT/(\\pi\\hbar^2v^2)`.

The gate and the dielectric are a *Poisson* grid. The density comes either
from the bands of graphene, or from *hartree_poisson*, which solves for the
potential of every site of a finite torus. Energies are in eV and lengths in
angstrom.
'''

###############################################################################
# Graphene over a gate
# --------------------
# The electrons sit 30 angstrom above the gate, on a dielectric with
# :math:`\epsilon = 4`.
import matplotlib.pyplot as plt
import numpy as np

from tbkit import Poisson, System, Transport, hartree_poisson, units
from tbkit.kspace import KSpace
from tbkit.lattices import honeycomb
from tbkit.occupation import fermi_dirac

t, a_cc, d, eps = 2.7, 1.42, 30., 4.
ks = KSpace(honeycomb(a_cc))
ks.set_hopping([{'n': 1, 't': -t}])
area = abs(np.linalg.det(np.array(ks.lat.prim_vec, dtype='f8')))
hv = 1.5 * t * a_cc
kT = units.thermal_energy(300.)

gate = np.zeros(31, dtype=bool)
gate[0] = True
pois = Poisson((31,), {'back': gate}, spacing=1., epsilon=eps, e2=units.E2_EPS0)
u_sheet = pois.coulomb([[d]])[0, 0]         # potential per electron per unit area
c_geo = 1 / u_sheet
assert np.isclose(c_geo, eps / (units.E2_EPS0 * d))

###############################################################################
# Capacitance against density
# ---------------------------
# With the crystal grounded (:math:`\mu = 0`), a potential energy *V* of its
# electrons moves the bands: the density gives the charge, and the Poisson
# equation the gate voltage behind it.
bands = ks.mesh_bands(600)


def density(v, temperature=kT, en=bands):
    # electrons per unit area, from neutrality, both spins
    return 2 * (fermi_dirac(en + v, 0., temperature).sum() / len(en) - 1) / area


v_sheet = np.linspace(-0.4, 0.4, 161)
n = np.array([density(v) for v in v_sheet])
v_gate = -(v_sheet - u_sheet * n)            # e V_g: positive attracts electrons
c_tot = np.gradient(n, v_gate)
c_q = -np.gradient(n, v_sheet)
assert np.allclose(1 / c_tot[1:-1], (1 / c_geo + 1 / c_q)[1:-1], rtol=5e-3)
middle = len(n) // 2
assert np.isclose(c_q[middle], 4 * np.log(2) * kT / (np.pi * hv ** 2), rtol=0.03)
assert c_tot[middle] < 0.6 * c_geo < 0.8 * c_tot[0]

###############################################################################
# The same, site by site
# ----------------------
# A torus of 12 x 12 cells samples 12 x 12 k-points. At a temperature above its
# level spacing, *hartree_poisson* gives the density of the bands on that mesh.
size, hot = 12, 0.2
lat = honeycomb(a_cc)
lat.get_lattice(size, size)
sys = System(lat, periodic=True)
sys.set_hopping([{'n': 1, 't': -t}])
sys.get_ham()
sites = lat.sites
sheet = np.full((sites, 1), d)
coulomb = pois.coulomb(sheet) / (size ** 2 * area)
lever = pois.gate_potential(sheet, {'back': -1.})
small = ks.mesh_bands(size)
for volts in (0.5, 1.5):
    res = hartree_poisson(Transport(sys.ham), coulomb, external=volts * lever, background=1.,
                          temperature=hot, degeneracy=2.)
    n_torus = (res.density.sum() - sites) / (size ** 2 * area)
    assert np.allclose(res.potential, np.mean(res.potential), rtol=1e-6)
    assert np.isclose(n_torus, density(res.potential[0], hot, small), rtol=1e-6)

###############################################################################
# Figure
# ------
unit = 1.602176634e-19 / 1e-16 * 1e6        # e / (V angstrom^2) in uF / cm^2
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
ax0.plot(v_gate, 1e3 * -v_sheet, 'k', label='with quantum capacitance')
ax0.plot(v_gate, 1e3 * np.sign(v_gate) * hv * np.sqrt(np.pi * c_geo * np.abs(v_gate)), 'r--',
         label=r'$n = C_gV_g/e$, $T = 0$')
ax0.set(xlabel='gate voltage (V)', ylabel='Fermi level (meV)', title='Fermi level of the sheet')
ax0.legend(frameon=False)
ax1.plot(v_gate, unit * c_tot, 'k', label='total')
ax1.plot(v_gate, unit * c_q, 'b', label='quantum')
ax1.axhline(unit * c_geo, color='r', ls='--', label='geometric')
ax1.set(xlabel='gate voltage (V)', ylabel=r'capacitance ($\mu$F/cm$^2$)', ylim=(0, 3 * unit * c_geo),
        title='Two capacitors in series')
ax1.legend(frameon=False)
plt.show()
