'''
Tests of tbkit.units, against the constants of SciPy.
'''
import numpy as np
import pytest
import scipy.constants as c

from tbkit import units, Lattice, System


def close(a, b, tol=1e-7):
    return np.allclose(a, b, rtol=tol, atol=0.)


def test_constants():
    # tolerance: SciPy's older releases have earlier CODATA values
    assert close(units.HBAR_EV, c.hbar / c.e)
    assert close(units.MU_B, c.e * c.hbar / (2 * c.m_e) / c.e)
    assert close(units.HBAR2_2M, c.hbar**2 / (2 * c.m_e) / c.e / c.angstrom**2)
    assert close(units.E2_EPS0, c.e / c.epsilon_0 / c.angstrom)
    assert close(1 / units.CONDUCTANCE_QUANTUM, 25812.80745)
    # Bohr radius and Rydberg from the two, in angstrom and eV
    e2 = units.E2_EPS0 / (4 * np.pi)
    assert close(2 * units.HBAR2_2M / e2, 0.529177210544)
    assert close(e2**2 / (4 * units.HBAR2_2M), 13.605693123)


def test_conversions():
    b = np.array([0., 1., 45.])
    assert np.allclose(units.tesla(units.flux_density(b)), b)
    assert np.allclose(units.kelvin(units.thermal_energy(b)), b)
    assert close(units.thermal_energy(300), 0.025851999)
    assert close(units.zeeman(10.), 5.7883818e-4)
    assert close(units.zeeman(10., g=-0.44), -0.22 * 5.7883818e-4)
    assert close(units.siemens(1., degeneracy=2), 7.748091729e-5)
    assert close(units.volt_per_kelvin(1.), 8.617333262e-5)
    assert close(units.seconds(1.), 6.582119569e-16)
    # a free electron at k = 1 / angstrom
    assert close(units.velocity(2 * units.HBAR2_2M), c.hbar / c.m_e * 1e10)
    assert isinstance(units.tesla(1), float)


def test_field():
    # one flux quantum through a plaquette of 10 angstrom is 4136 tesla
    lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(10., 0.), (0., 10.)])
    lat.get_lattice(n1=2, n2=2)
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.set_magnetic_field(units.flux_density(units.FLUX_QUANTUM / 100 / 2))
    # half a quantum: the levels of the plaquette are +-sqrt(2)
    sys.get_ham()
    sys.get_eig()
    assert np.allclose(np.sort(sys.en), [-2**.5, -2**.5, 2**.5, 2**.5])


def test_errors():
    for f in (units.flux_density, units.tesla, units.zeeman, units.thermal_energy, units.kelvin,
              units.siemens, units.velocity, units.seconds, units.volt_per_kelvin):
        with pytest.raises(TypeError):
            f('1')
    with pytest.raises(TypeError):
        units.zeeman(1., g='a')
    with pytest.raises(TypeError):
        units.siemens(1., degeneracy=1j)
