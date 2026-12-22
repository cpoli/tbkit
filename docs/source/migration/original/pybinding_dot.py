"""pybinding's half of the worked model of "Coming from pybinding" (not run in CI).

A circular graphene quantum dot with a staggered potential, in a magnetic
field. Run it with pybinding 0.9.5 installed; it prints the numbers that the
tbkit version (``docs/source/migration/pybinding_dot.py``) asserts.
"""
import numpy as np
import pybinding as pb

a, a_cc, t, delta = 0.24595, 0.142, -2.8, 0.1       # nm, nm, eV, eV
radius, B = 3., 50.                                 # nm, tesla

lattice = pb.Lattice(a1=[a, 0], a2=[a / 2, a / 2 * np.sqrt(3)])
lattice.add_sublattices(('A', [0, -a_cc / 2], delta), ('B', [0, a_cc / 2], -delta))
lattice.add_hoppings(([0, 0], 'A', 'B', t), ([1, -1], 'A', 'B', t), ([0, -1], 'A', 'B', t))

# the crystal
bulk = pb.Model(lattice, pb.translational_symmetry(), pb.force_double_precision())
k = np.array([[0, 0], [4 * np.pi / (3 * a), 0], [3., 5.]])       # 1/nm
bands = []
for kpt in k:
    solver = pb.solver.lapack(bulk)
    solver.set_wave_vector(kpt)
    bands.append(solver.eigenvalues.tolist())


# the dot
@pb.hopping_energy_modifier(is_double=True, is_complex=True)
def magnetic_field(energy, x1, y1, x2, y2):
    phi0 = pb.constants.phi0 * 1e18     # h/e in T nm^2
    return energy * np.exp(1j * np.pi * B / phi0 * (x1 * y2 - x2 * y1))


dot = pb.Model(lattice, pb.circle(radius), magnetic_field)
solver = pb.solver.lapack(dot)
levels = solver.eigenvalues
above = levels[levels > 0.15][:5]                    # above the edge states at +-delta
centre = dot.system.find_nearest([0, a_cc / 2], 'B')
ldos = solver.calc_spatial_ldos(energy=-0.1, broadening=0.05).data[centre]

print('E =', np.round(bands, 12).tolist())
print('sites =', dot.system.num_sites)
print('levels =', np.round(above, 12).tolist())
print('LDOS =', round(float(ldos), 12))
