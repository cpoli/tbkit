"""The worked model of "Coming from pybinding", ported line by line to tbkit.

A circular graphene quantum dot with a staggered potential, in a magnetic
field. The expected numbers are those pybinding 0.9.5 prints for the same
model (``original/pybinding_dot.py``).
"""
import numpy as np

from tbkit import units
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice
from tbkit.system import System

a, a_cc, t, delta = 0.24595, 0.142, -2.8, 0.1       # nm, nm, eV, eV
radius, B = 3., 50.                                 # nm, tesla

lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0, -a_cc / 2)}, {'tag': 'b', 'r0': (0, a_cc / 2)}],
              prim_vec=[(a, 0), (a / 2, a / 2 * np.sqrt(3))])

# the crystal
bulk = KSpace(lat)
bulk.set_onsite({'a': delta, 'b': -delta})
bulk.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': t} for R in [(0, 0), (1, -1), (0, -1)]])
k = np.array([[0, 0], [4 * np.pi / (3 * a), 0], [3., 5.]])       # 1/nm
bands = bulk.get_bands(k)

# the dot: enough cells to cover it, centred on the origin of pybinding's
n = 61
lat.get_lattice(n, n)
lat.shift_x(-(n // 2) * 1.5 * a)
lat.shift_y(-(n // 2) * a / 2 * np.sqrt(3))
lat.ellipse_in(radius, radius, 0, 0)
dot = System(lat)
dot.set_onsite({'a': delta, 'b': -delta})
dot.set_hopping([{'n': 1, 't': t}])
dot.set_magnetic_field(100 * units.flux_density(B))     # after the hoppings; h/e per nm^2
dot.get_ham()
dot.get_eig(eigenvec=True)
above = dot.en.real[dot.en.real > 0.15][:5]
centre = np.argmin(np.hypot(lat.coor['x'], lat.coor['y'] - a_cc / 2))
gauss = np.exp(-0.5 * ((dot.en.real + 0.1) / 0.05)**2) / (0.05 * np.sqrt(2 * np.pi))
ldos = abs(dot.rn[centre])**2 @ gauss

# pybinding 0.9.5: solver.eigenvalues, dot.system.num_sites, solver.calc_spatial_ldos
assert np.allclose(bands, [[-8.400595217007, 8.400595217007], [-0.1, 0.1],
                           [-7.021663471111, 7.021663471111]], atol=1e-6, rtol=0)     # k in single precision
assert lat.sites == 1076
assert np.allclose(above, [0.159429579289, 0.253732441855, 0.306485681626, 0.372711474546, 0.380796792464],
                   atol=1e-7, rtol=0)
assert abs(ldos - 0.008002899336) < 1e-7
print('E =', np.round(bands, 12).tolist())
print('sites =', lat.sites)
print('levels =', np.round(above, 12).tolist())
print('LDOS =', round(float(ldos), 12))
