'''
Tests of tbkit.boltzmann: semiclassical transport.
'''
import numpy as np
import pytest

from tbkit import KSpace, Lattice, boltzmann, dos, lattices, optics
from tbkit.kspace import PAULI


def square(onsite=0., spin=False):
    ks = KSpace(lattices.square(), spin=spin)
    ks.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': -1.} for R in ((1, 0), (0, 1))])
    ks.set_onsite({'a': onsite})
    return ks


def cubic(tz=1.):
    ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0, 0, 0)}],
                        prim_vec=[(1, 0, 0), (0, 1, 0), (0, 0, 1)]))
    ks.set_hopping([{'i': 0, 'j': 0, 'R': R, 't': -t}
                    for R, t in (((1, 0, 0), 1.), ((0, 1, 0), 1.), ((0, 0, 1), tz))])
    return ks


def rashba(alpha):
    # -2 (cos kx + cos ky) + alpha (sigma_x sin ky - sigma_y sin kx)
    ks = KSpace(lattices.square(), spin=True)
    ks.set_hopping([{'i': 0, 'j': 0, 'R': (1, 0), 't': -np.eye(2) + 0.5j * alpha * PAULI['y']},
                    {'i': 0, 'j': 0, 'R': (0, 1), 't': -np.eye(2) - 0.5j * alpha * PAULI['x']}])
    return ks


@pytest.mark.parametrize('ks', [square(), cubic(0.7)])
def test_surface_average_is_the_tetrahedron_dos(ks):
    nk = 12
    en = ks.mesh_bands(nk).reshape((nk,) * ks.dim + (1,))
    level = -1.37
    count = boltzmann._mesh_average(ks, en, np.ones_like(en), np.array([level]))[0, 0]
    ref = dos.tetrahedron_dos(en, level + np.array([-1e-4, 0., 1e-4]))[1][1] / nk ** ks.dim
    assert np.isclose(count, ref, rtol=1e-6)


def test_transport_distribution():
    ks = square()
    # 2 pi n tau / m at the bottom of the band, m = 1/2
    filling = (ks.mesh_bands(1000) < -3.95).mean()
    sigma = boltzmann.transport_distribution(ks, -3.95, nk=300)
    assert np.isclose(sigma[0, 0] / (4 * np.pi * filling), 1, rtol=1e-6, atol=0.03)
    assert np.allclose(sigma, sigma[0, 0] * np.eye(2), atol=1e-3)
    # outside the band, and the shape of the energies
    out = boltzmann.transport_distribution(ks, [[-5., 5.]], nk=(10, 12))
    assert out.shape == (1, 2, 2, 2) and np.all(out == 0)


def test_flat_simplex_at_a_van_hove_point():
    # E = 1 follows two sides of a triangle of this mesh, flat to rounding
    ks = KSpace(lattices.honeycomb())
    ks.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': -1.} for R in ((0, 0), (-1, 0), (0, -1))])
    sigma = boltzmann.transport_distribution(ks, [0.98, 1., 1.02], nk=120)[:, 0, 0]
    assert sigma[0] < sigma[1] < sigma[2]


def test_thermoelectric():
    ks, mu, temp = square(), -2.5, 0.05
    sigma, seebeck, kappa = boltzmann.thermoelectric(ks, mu, temp, tau=3., nk=200)
    d = 0.1
    s = boltzmann.transport_distribution(ks, [mu - d, mu, mu + d], nk=200)[:, 0, 0]
    assert np.isclose(sigma[0, 0] / (3 * s[1]), 1, rtol=1e-6, atol=0.01)
    assert np.isclose(seebeck[0, 0] / (-np.pi**2 / 3 * temp * (s[2] - s[0]) / (2 * d) / s[1]), 1, rtol=1e-6, atol=0.05)
    assert np.isclose(kappa[0, 0] / (np.pi**2 / 3 * temp * sigma[0, 0]), 1, rtol=1e-6, atol=0.02)
    # the Drude conductivity of the Kubo formula
    drude = optics.optical_conductivity(ks, 0., mu, temp, eta=1 / 3., nk=150).real
    assert np.isclose(boltzmann.thermoelectric(ks, mu, temp, tau=3., nk=150)[0][0, 0] / drude, 1, rtol=1e-6, atol=2e-3)


def test_hall_coefficient():
    ks = square()
    filling = (ks.mesh_bands(1000) < -3.8).mean()
    electrons = boltzmann.hall_coefficient(ks, -3.8, nk=100)
    assert np.isclose(electrons * filling, -1, rtol=1e-6, atol=0.02)
    assert np.isclose(boltzmann.hall_coefficient(ks, 3.8, nk=100), -electrons, rtol=1e-6)
    assert np.isclose(boltzmann.hall_coefficient(ks, 0., temperature=0.1, nk=40), 0., atol=1e-8)


def test_hall_coefficient_3d():
    ks = cubic()
    filling = (ks.mesh_bands(120) < -5.).mean()
    r_z = boltzmann.hall_coefficient(ks, -5., nk=30)
    assert np.isclose(r_z * filling, -1, rtol=1e-6, atol=0.05)
    # isotropic for a cubic crystal
    assert np.isclose(boltzmann.hall_coefficient(ks, -5., nk=30, field=(1, 2, -1)) / r_z, 1, rtol=1e-6, atol=0.01)


def test_magnetoconductivity():
    ks = square(4.)
    b = np.array([-0.1, 0., 0.1])
    sigma = boltzmann.magnetoconductivity(ks, 0.2, b, tau=2., nk=40)
    # zero field: the transport distribution, up to the interpolation of v
    ref = 2 * boltzmann.transport_distribution(ks, 0.2, nk=40)
    assert np.allclose(sigma[1], ref, rtol=0.03, atol=1e-2)
    # Onsager, and one isotropic pocket: no magnetoresistance
    assert np.allclose(sigma[0], sigma[2].T, atol=5e-3)
    rho = np.linalg.inv(sigma)
    assert np.isclose(rho[2, 0, 0] / rho[1, 0, 0], 1, rtol=1e-6, atol=0.02)
    assert np.isclose(rho[2, 1, 0] / 0.1 / boltzmann.hall_coefficient(ks, 0.2, nk=40), 1, rtol=1e-6, atol=0.02)
    # a number, a single sign, and no Fermi surface
    one = boltzmann.magnetoconductivity(ks, 0.2, -0.1, tau=2., nk=40)
    assert one.shape == (2, 2) and np.allclose(one, sigma[0], atol=1e-3)
    assert np.all(boltzmann.magnetoconductivity(ks, -1., [0., 0.1], nk=8) == 0)


def test_magnetoconductivity_open_orbits():
    # a field in the plane opens the orbits of a layered metal
    ks = cubic(0.15)
    rho = [np.linalg.inv(boltzmann.magnetoconductivity(ks, -2., [0., 0.2], nk=10, step=0.04, field=f))[:, 2, 2]
           for f in ((0, 0, 1), (1, 0, 0))]
    assert np.isclose(rho[0][1] / rho[0][0], 1, rtol=1e-6, atol=0.02)
    assert rho[1][1] / rho[1][0] > 2.5


def test_edelstein():
    alpha = 0.2
    chi = boltzmann.edelstein_susceptibility(rashba(alpha), -3.5, tau=2., nk=200)
    ref = 2 * 0.5 * alpha / (4 * np.pi)
    assert np.isclose(chi[0, 1] / ref, 1, rtol=1e-6, atol=0.03) and np.isclose(chi[1, 0] / ref, -1, rtol=1e-6, atol=0.03)
    assert np.allclose(chi[2], 0, atol=1e-10)
    # any operators: here -(sigma_y/2) only, at a temperature
    warm = boltzmann.edelstein_susceptibility(rashba(alpha), -3.5, temperature=0.05, nk=100,
                                              operators=[-PAULI['y'] / 2])
    assert warm.shape == (1, 2) and np.isclose(warm[0, 0] / (ref / 2), 1, rtol=1e-6, atol=0.05)


def test_edelstein_needs_broken_inversion():
    chi = boltzmann.edelstein_susceptibility(square(spin=True), -3., nk=20)
    assert np.allclose(chi, 0, atol=1e-12)


def test_errors():
    chain = KSpace(lattices.chain())
    chain.set_hopping([{'i': 0, 'j': 0, 'R': (1,), 't': -1.}])
    with pytest.raises(ValueError):
        boltzmann.transport_distribution(chain, 0.)
    lossy = square()
    lossy.set_onsite({'a': -0.1j})
    with pytest.raises(ValueError):
        boltzmann.transport_distribution(lossy, 0.)
    ks = square()
    for field in ((0, 0, 0), (0, 1), (0, 0, 1j)):
        with pytest.raises(ValueError):
            boltzmann.hall_coefficient(ks, -1., field=field)
    with pytest.raises(ValueError):
        boltzmann.hall_coefficient(ks, -5., nk=10)  # an insulator
    for op in (np.eye(2), 1j * np.eye(1)):
        with pytest.raises(ValueError):
            boltzmann.edelstein_susceptibility(ks, -1., nk=10, operators=[op])


class TestStateDependentTau:

    def test_constant_function(self):
        # a function that returns a constant gives the numbers of that constant
        def tau(k, en, vel):
            return np.full(en.shape, 1.7)
        ks = rashba(0.4)
        for func, args in ((boltzmann.transport_distribution, ([-3., 1.],)), (boltzmann.hall_coefficient, (-3.,)),
                           (boltzmann.magnetoconductivity, (-3., [0., 0.02, -0.1])),
                           (boltzmann.edelstein_susceptibility, (-3.,))):
            assert np.allclose(func(ks, *args, nk=16, tau=tau), func(ks, *args, nk=16, tau=1.7), atol=1e-12)

    def test_energy_dependent(self):
        # tau(E) factors out of the transport distribution
        ks, levels = square(), np.array([-2.5, -1.])
        ref = boltzmann.transport_distribution(ks, levels, 60)
        got = boltzmann.transport_distribution(ks, levels, 60, tau=lambda k, en, vel: 5. + en)
        assert np.allclose(got, ref * (5 + levels)[:, None, None], rtol=2e-3, atol=0.05)
        # the thermopower follows: d ln(sigma)/dE gains 1/(5 + mu)
        t = 0.02
        plain, scaled = (boltzmann.thermoelectric(ks, -2.5, t, tau, nk=60)[1][0, 0]
                         for tau in (1., lambda k, en, vel: 5. + en))
        assert np.isclose((scaled - plain) / (-np.pi ** 2 / 3 * t / 2.5), 1, rtol=1e-6, atol=0.02)

    def test_hot_spots(self):
        # tau(k) that depends on the direction only: compare with integrals over a circle, k_F = 0.4,
        # where Lambda' = tau v - lam tau dLambda/dphi is solved in Fourier space
        ks, kf = square(), 0.4
        mu = -4 + kf ** 2 - kf ** 4 / 16
        def tau(k, en, vel):
            return (1 + 0.5 * np.cos(4 * np.arctan2(np.sin(k[:, 1]), np.sin(k[:, 0]))))[:, None]
        n = 256
        phi = 2 * np.pi * np.arange(n) / n
        t = 1 + 0.5 * np.cos(4 * phi)
        v = np.stack([np.cos(phi), np.sin(phi)])
        freq = np.fft.fftfreq(n, 1 / n)
        deriv = np.fft.ifft(1j * freq[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0).real
        plain = boltzmann.magnetoconductivity(ks, mu, 0., nk=160)[0, 0]
        for b in (0., 0.05, 0.2):
            omega = 4 * np.pi * b  # cyclotron frequency, mass 1/2
            path = np.stack([np.linalg.solve(np.diag(1 / t) + s * omega * deriv, v.T) for s in (1, -1)])
            ref = 2 * np.einsum('an,snb->sab', v, path) / n * plain
            got = boltzmann.magnetoconductivity(ks, mu, b, tau, nk=160, step=0.02)
            assert min(np.abs(got - r).max() for r in ref) < 0.03 * plain
        # the weak-field limit: <tau^2> = 1.125 times the Hall coefficient 1/n
        ratio = [boltzmann.hall_coefficient(ks, mu, nk=160, tau=x) for x in (tau, 1.)]
        assert np.isclose(ratio[0] / ratio[1], 1.125, rtol=1e-6, atol=0.01)
        weak = boltzmann.magnetoconductivity(ks, mu, 1e-3, tau, nk=160, step=0.02)
        assert np.isclose(abs(np.linalg.inv(weak)[0, 1] / 1e-3 / ratio[0]), 1, rtol=1e-6, atol=0.03)

    def test_errors(self):
        ks = square()
        for tau in (0., -1.):
            with pytest.raises(ValueError):
                boltzmann.transport_distribution(ks, -1., 8, tau=tau)
        with pytest.raises(TypeError):
            boltzmann.transport_distribution(ks, -1., 8, tau='a')
        for tau in (lambda k, en, vel: en, lambda k, en, vel: en[0], lambda k, en, vel: 1j * en,
                    lambda k, en, vel: np.nan * en):
            with pytest.raises(ValueError):
                boltzmann.transport_distribution(ks, -1., 8, tau=tau)
        with pytest.raises(ValueError, match='magnetic field'):
            boltzmann.hall_coefficient(ks, -1., nk=8, tau=lambda k, en, vel: vel)


class TestImpurities:

    def test_one_orbital(self):
        # 1/tau = 2 pi gamma rho(E), and no vertex correction
        ks, levels = square(), np.array([-3., -1.])
        en = ks.mesh_bands(60).reshape(60, 60, 1)
        rho = boltzmann._mesh_average(ks, en, np.ones_like(en), levels)[:, 0]
        ref = boltzmann.transport_distribution(ks, levels, 60) / (2 * np.pi * 0.01 * rho)[:, None, None]
        ref = ref * np.eye(2)
        for vertex in (True, False):
            tau = boltzmann.impurity_scattering(ks, levels, 0.01, 60, vertex)
            assert np.allclose(boltzmann.transport_distribution(ks, levels, 60, tau) * np.eye(2), ref, rtol=0.02)

    def test_edelstein_vertex(self):
        # both Rashba subbands occupied: the ladder doubles the spin (m = 1/2, tau = 1/(2 pi gamma N_0))
        alpha, gamma = 0.2, 0.01
        ks = rashba(alpha)
        tau_0 = 1 / (2 * np.pi * gamma * 0.5 / (2 * np.pi))
        bare, full = (boltzmann.edelstein_susceptibility(
            ks, -3.8, tau=boltzmann.impurity_scattering(ks, -3.8, gamma, 200, vertex), nk=200)[0, 1]
            for vertex in (False, True))
        ref = tau_0 * 0.5 * alpha / (4 * np.pi)
        assert np.isclose(bare / ref, 1, rtol=1e-6, atol=0.06)
        assert np.isclose(full / bare, 2, rtol=1e-6, atol=1e-3)

    def test_collision_integral(self):
        # the mean free paths solve the linearized Boltzmann equation, with a different strength per site
        ks = KSpace(lattices.honeycomb())
        ks.set_onsite({'a': 0.4, 'b': -0.4})
        ks.set_hopping([{'n': 1, 't': -1.}, {'n': 2, 't': 0.15}])
        level, nk, gamma = 1.3, 24, np.array([0.02, 0.])
        kpts = ks.mesh_grid((nk, nk))[1]
        ops = np.array([np.diag([1., 0.])])
        en, vel, w = boltzmann._bands(ks, kpts, ops)
        path = boltzmann.impurity_scattering(ks, level, gamma, nk)(kpts, en, vel)
        mesh = en.reshape(nk, nk, 2)
        def average(x):
            return boltzmann._mesh_average(ks, mesh, x, np.array([level]))[0]
        rate = 2 * np.pi * 0.02 * w[..., 0] * average(w)[0]
        gain = 2 * np.pi * 0.02 * w * average(w * path)
        assert np.allclose(rate[..., None] * path - gain, vel, atol=1e-8)
        assert np.allclose(average(path), 0., atol=1e-8 * np.abs(path).max())

    def test_thermal(self):
        ks = square()
        grid = np.linspace(-3.4, -2.6, 9)
        s = boltzmann.thermoelectric(ks, -3., 0.02, boltzmann.impurity_scattering(ks, grid, 0.01, 40), nk=40)[0]
        cold = boltzmann.transport_distribution(ks, -3., 40, boltzmann.impurity_scattering(ks, -3., 0.01, 40))
        assert np.allclose(np.diag(s), np.diag(cold), rtol=0.02)

    def test_errors(self):
        ks = square()
        for energies in ([], [1., 0.], [[1.]]):
            with pytest.raises(ValueError):
                boltzmann.impurity_scattering(ks, energies, 1., 8)
        for strength in (0., -1., [1., 1.], [np.inf]):
            with pytest.raises(ValueError):
                boltzmann.impurity_scattering(ks, -1., strength, 8)
        with pytest.raises(ValueError, match='No states'):
            boltzmann.impurity_scattering(ks, [-1., 9.], 1., 8)
