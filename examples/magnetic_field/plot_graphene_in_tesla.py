r"""
Graphene in a Magnet: Tesla, eV and Ohm
=======================================

tbkit works in the units of the hoppings, of the lattice and of the flux
quantum. :mod:`tbkit.units` converts to laboratory units when the hoppings
are in eV and the lengths in angstrom. Here, graphene with
:math:`t = 2.7` eV and a bond of 1.42 Å:

* the Landau levels against the field in tesla, compared to
  :math:`E_n = \mathrm{sgn}(n)\,v_F\sqrt{2e\hbar B|n|}`,
* the Hall resistance between two levels, from the density of electrons
  that the gap holds (Streda).
"""
import numpy as np
import matplotlib.pyplot as plt

from tbkit import KSpace, Lattice, units
from tbkit.kspace import magnetic_supercell

T, BOND = 2.7, 1.42                     # eV, angstrom
a = BOND * 3**.5
lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0., BOND)}],
              prim_vec=[(a, 0.), (a / 2, 1.5 * BOND)])
hop = [{'i': 0, 'j': 1, 'R': R, 't': -T} for R in ((0, 0), (0, -1), (1, -1))]
area = a * 1.5 * BOND

# %%
# Fermi velocity
# --------------
# The slope of the Dirac cone, in eV Å and in m/s.

ks = KSpace(lat)
ks.set_hopping(hop)
K = np.array([4 * np.pi / (3 * a), 0.])
dk = 1e-4
slope = ks.get_bands([K + [0., dk]])[0, 1] / dk
assert np.isclose(slope, 1.5 * T * BOND, rtol=1e-6, atol=1e-3)
print(f'v_F = {slope:.3f} eV angstrom = {units.velocity(slope):.3g} m/s')
assert 8e5 < units.velocity(slope) < 9e5

# %%
# Landau levels
# -------------
# A flux 1/q per unit cell is a field of :math:`(h/e)/(qA)`. One wave vector
# is enough: at these fields the levels are flat.

qs = np.array([200, 280, 400, 560])
fields = units.tesla(1 / (qs * area))
levels = []
for q in qs:
    ks_b = magnetic_supercell(lat, hop, p=1, q=int(q))
    en = ks_b.get_bands([(0., 0.)])[0]
    # one level holds two states per flux quantum: one for each valley
    levels.append(en[q - 1:q + 9:2])
levels = np.array(levels)

n = np.arange(5)
theory = slope * np.sqrt(2 * 2 * np.pi * units.flux_density(fields)[:, None] * n)
print('fields (T): ', np.round(fields, 1))
print('E_1 (meV): ', np.round(1e3 * levels[:, 1], 1), ' Dirac:', np.round(1e3 * theory[:, 1], 1))
assert np.allclose(levels[:, 0], 0., atol=1e-6)
assert np.allclose(levels[-1, 1:], theory[-1, 1:], rtol=0.03)
# the correction to the Dirac equation is linear in the field
error = 1 - levels[:, 1] / theory[:, 1]
assert np.all(np.diff(error) < 0)

# %%
# In a magnet of 10 T the first level is at 100 meV, nearly four times
# the thermal energy at room temperature: the reason why the quantum Hall
# effect of graphene survives at 300 K in high fields.

e_10 = slope * np.sqrt(4 * np.pi * units.flux_density(10.))
print(f'10 T: E_1 = {1e3 * e_10:.0f} meV, k_B x 300 K = {1e3 * units.thermal_energy(300.):.0f} meV,'
      f' spin splitting {2e3 * units.zeeman(10.):.2f} meV')
assert 0.0995 < e_10 < 0.101 and e_10 > 3.8 * units.thermal_energy(300.)

# %%
# Hall resistance
# ---------------
# With the Fermi level between :math:`E_n` and :math:`E_{n+1}`, the
# electrons added to neutral graphene are :math:`\nu` per flux quantum, and
# :math:`\sigma_{xy} = \nu e^2/h`. The level at zero is half filled at
# neutrality, which gives the sequence :math:`\nu = 1, 3, 5` per spin.

q = int(qs[-1])
gaps = (levels[-1, :-1] + levels[-1, 1:]) / 2
nu = np.array([np.sum(en < gap) - q for gap in gaps])        # per flux quantum
resistance = 1 / units.siemens(nu, degeneracy=2)
print('nu per spin:', nu, ' R_xy (ohm):', np.round(resistance, 1))
assert np.array_equal(nu, [1, 3, 5, 7])
assert np.isclose(resistance[0], 12906.4, rtol=1e-6, atol=0.1)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
b = np.linspace(0, fields.max(), 200)
for m in range(5):
    ax[0].plot(b, slope * np.sqrt(4 * np.pi * units.flux_density(b) * m), 'k-', lw=0.8,
               label='Dirac equation' if m == 0 else None)
    ax[0].plot(fields, levels[:, m], 'o', color='C0', label='tight binding' if m == 0 else None)
ax[0].set_xlabel('B (T)')
ax[0].set_ylabel('E (eV)')
ax[0].legend()
edges = np.concatenate([levels[-1], [levels[-1, -1] * 1.1]])
ax[1].step(edges[:5], 1e-3 * np.concatenate([resistance, resistance[-1:]]), where='post')
ax[1].set_xlabel('Fermi energy (eV)')
ax[1].set_ylabel(r'$R_{xy}$ (k$\Omega$)')
ax[1].set_title(f'B = {fields[-1]:.0f} T')
fig.tight_layout()
plt.show()
