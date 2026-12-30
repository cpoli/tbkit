"""
Poisson equation of gated devices, equilibrium density, Hartree-Poisson.
"""
import unittest
from unittest import mock

import numpy as np

from tbkit.electrostatics import (
    Poisson,
    _BiasFilling,
    equilibrium_density,
    hartree_poisson,
)
from tbkit.manybody import exact_diagonalization
from tbkit.occupation import fermi_dirac
from tbkit.transport import Transport, _LayeredGreen


def capacitor(n=11, **kwargs):
    left, right = np.zeros(n, bool), np.zeros(n, bool)
    left[0] = right[-1] = True
    return Poisson((n,), {'left': left, 'right': right}, **kwargs)


def chain(n, leads=True, onsite=0.):
    ham = np.diag(np.full(n - 1, -1.), 1)
    ham = ham + ham.T + np.diag(np.full(n, onsite))
    tr = Transport(ham)
    if leads:
        for site in (0, n - 1):
            tr.add_lead([[0.]], [[-1.]], -np.eye(1), [site])
    return tr


class TestPoisson(unittest.TestCase):

    def test_two_dielectrics(self):
        # a plate capacitor filled with two dielectrics in series
        eps = np.where(np.arange(11) < 5, 2., 6.)
        p = capacitor(epsilon=eps, spacing=0.5, e2=3.)
        v = p.potential({'left': 1.})
        charge = p.gate_charge(v)
        # layers (2.25 at eps 2, 2.75 at eps 6)
        c = 1 / (2.25 / 2 + 2.75 / 6) / 3.
        self.assertAlmostEqual(charge['left'], c, places=12)
        self.assertAlmostEqual(sum(charge.values()), 0., places=12)

    def test_sheet(self):
        # a sheet of charge between grounded plates: V = e2 n d1 d2 / (d1 + d2)
        p = capacitor(spacing=0.5, e2=3.)
        u = p.coulomb([[1.], [2.25]])
        self.assertAlmostEqual(u[0, 0], 3. * 1. * 4. / 5., places=12)
        self.assertAlmostEqual(u[0, 1], 3. * 1. * 2.75 / 5., places=12)
        # lever arms: linear, and equal to the induced charge (reciprocity)
        lever = p.gate_potential([[1.]], {'left': 1.})[0]
        self.assertAlmostEqual(lever, 0.8, places=12)
        v = p.potential(positions=[[1.]], density=[1.])
        self.assertAlmostEqual(-p.gate_charge(v)['left'], lever, places=12)

    def test_3d_coulomb(self):
        # far from the gate of a large box, the potential of a point is e2 / 4 pi r
        n = 31
        walls = np.ones((n, n, n), bool)
        walls[1:-1, 1:-1, 1:-1] = False
        p = Poisson((n, n, n), {'box': walls}, e2=4 * np.pi)
        u = p.coulomb([[15., 15., 15.], [20., 15., 15.], [15., 23., 15.]])
        # the grounded box takes off about 0.87 / (half width) near the centre of a cube
        self.assertAlmostEqual(u[0, 1] - u[0, 2], 1 / 5 - 1 / 8, delta=0.005)

    def test_periodic(self):
        gate = np.zeros((6, 5), bool)
        gate[:, 0] = True
        p = Poisson((6, 5), {'g': gate}, periodic=(True, False))
        u = p.coulomb([[0., 2.], [1., 2.], [5., 2.], [5.5, 2.]])
        self.assertAlmostEqual(u[0, 1], u[0, 2], places=12)
        self.assertAlmostEqual(u[3, 3], (u[0, 0] + u[0, 1]) / 2, places=12)

    def test_validation(self):
        mask = np.zeros((4, 4), bool)
        mask[0] = True
        full = np.ones((4, 4), bool)
        for shape, gates, kwargs, error in (
                ([4, 4], {'g': mask}, {}, TypeError),
                ((4, 4), {}, {}, TypeError),
                ((4, 4), {'g': mask[0]}, {}, ValueError),
                ((4, 4), {'g': mask, 'h': mask}, {}, ValueError),
                ((4, 4), {'g': full}, {}, ValueError),
                ((4, 4), {'g': mask}, {'spacing': -1.}, ValueError),
                ((4, 4), {'g': mask}, {'epsilon': np.ones(3)}, ValueError),
                ((4, 4), {'g': mask}, {'epsilon': 0.}, ValueError)):
            with self.assertRaises(error):
                Poisson(shape, gates, **kwargs)
        p = Poisson((4, 4), {'g': mask})
        with self.assertRaises(ValueError):
            p.potential({'h': 1.})
        with self.assertRaises(TypeError):
            p.potential([1.])
        with self.assertRaises(ValueError):
            p.coulomb([[5., 1.]])
        with self.assertRaises(ValueError):
            p.coulomb([5., 1.])
        with self.assertRaises(ValueError):
            p.potential(positions=[[1., 1.]], density=[1., 2.])


class TestFactorizations(unittest.TestCase):

    def test_dense_layers_and_superlu(self):
        # the block factorization and SuperLU give the same potentials, on
        # axes that are open, periodic, or periodic of two nodes
        rng = np.random.default_rng(0)
        gate = np.zeros((9, 40), bool)
        gate[2:4, 5:20] = gate[8, 3] = True
        pos = rng.uniform([0, 0], [8, 39], (6, 2))
        for shape, per in (((9, 40), False), ((9, 40), (False, True)), ((9, 40), (True, True)), ((40, 9), (True, False))):
            mask = gate if shape == (9, 40) else gate.T
            points = pos if shape == (9, 40) else pos[:, ::-1]
            args = dict(epsilon=rng.uniform(1, 5, shape), periodic=per)
            layers = Poisson(shape, {'g': mask}, **args)
            with mock.patch('tbkit.electrostatics._LAYER', 0):
                lu = Poisson(shape, {'g': mask}, **args)
            self.assertNotEqual(type(layers._factor), type(lu._factor))
            u = layers.coulomb(points)
            np.testing.assert_allclose(u, lu.coulomb(points), atol=1e-10)
            v = [p.potential({'g': 0.7}, points, np.arange(6.)) for p in (layers, lu)]
            np.testing.assert_allclose(v[0], v[1], atol=1e-10)

    def test_electrons_on_a_gate(self):
        # a metal screens them completely
        u = capacitor().coulomb([[0.], [10.]])
        self.assertEqual(u.shape, (2, 2))
        np.testing.assert_allclose(u, 0., atol=1e-12)


class TestLayeredGreen(unittest.TestCase):

    def test_against_the_inverse(self):
        # leads across two layers, and a part without a bond to the rest
        n = 45
        rng = np.random.default_rng(1)
        ham = np.diag(rng.uniform(-1, 1, n)) + np.diag(np.where(np.arange(n - 1) == 39, 0., -1.), 1)
        ham = (ham + np.triu(ham, 1).T).astype(complex)
        ham[3, 4] *= 1j
        ham[4, 3] *= -1j
        tr = Transport(ham)
        tr.add_lead([[0.]], [[-1.]], -np.eye(1), [0])
        tr.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), [7, 8])
        tr.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), [20, 22])
        green = _LayeredGreen(tr)
        self.assertGreater(max(len(p) for p in green.parts), 1)
        z, pot = np.array([0.3 + 0.2j, -1. + 0.01j]), rng.uniform(-1, 1, n)
        sigma = green.self_energies(z)
        full = []
        for i, e in enumerate(z):
            mat = e * np.eye(n) - ham - np.diag(pot)
            for s, (_, _, _, sites) in zip(sigma, tr.leads):
                np.subtract.at(mat, np.ix_(sites, sites), s[i])
            full.append(np.linalg.inv(mat))
        np.testing.assert_allclose(green.diagonal(z, sigma, pot), [np.diag(g) for g in full], atol=1e-10)
        source = rng.normal(size=(2, 2, 3)) + 0j
        np.testing.assert_allclose(green.solve(z, sigma, pot, 1, source),
                                   [g[:, [7, 8]] @ s for g, s in zip(full, source)], atol=1e-10)

    def test_bias_of_a_lead_across_layers(self):
        # the biased lead enters two layers: the signs of both parts of its states matter
        rng = np.random.default_rng(2)
        n = 45
        ham = np.diag(rng.uniform(-1, 1, n)) + np.diag(np.full(n - 1, -1.), 1) + np.diag(np.full(n - 1, -1.), -1)
        tr = Transport(ham)
        tr.add_lead([[0.]], [[-1.]], -np.eye(1), [0])
        tr.add_lead(np.zeros((2, 2)), -np.eye(2), -np.eye(2), [7, 8])
        green, pot = _LayeredGreen(tr), rng.uniform(-0.5, 0.5, n)
        self.assertEqual(len(green.parts[1]), 2)
        filling = _BiasFilling(green, tr, np.array([0., 0.4]), 0., 0., 6)
        l, en, weights = filling.parts[0][:3]
        dev = Transport(ham + np.diag(pot))
        dev.leads, dev._laws = tr.leads, tr._laws
        exact = sum(w * np.sum(np.abs(dev._scattering(float(e), [l])[1][:n]) ** 2, axis=1)
                    for e, w in zip(en, weights))
        np.testing.assert_allclose(filling.density(pot), exact, atol=1e-10)


class TestDensity(unittest.TestCase):

    def test_closed(self):
        # no lead: the Fermi function of the matrix
        tr = chain(6, leads=False)
        en, vec = np.linalg.eigh(tr.ham)
        for mu, temp in ((0.3, 0.), (0.3, 0.02), (-5., 0.3), (5., 0.)):
            exact = np.abs(vec) ** 2 @ fermi_dirac(en, mu, temp)
            np.testing.assert_allclose(equilibrium_density(tr, mu, temp), exact, atol=1e-8)

    def test_open(self):
        # an infinite chain at half filling, and with a bound state below the band
        np.testing.assert_allclose(equilibrium_density(chain(5)), 0.5, atol=1e-6)
        tr = chain(41)
        ham = tr.ham.copy()
        ham[20, 20] = -4.
        tr.__init__(ham)
        for site in (0, 40):
            tr.add_lead([[0.]], [[-1.]], -np.eye(1), [site])
        # only the bound state is occupied: psi = exp(-|x| / xi), energy -sqrt(16 + 4)
        n = equilibrium_density(tr, -3.)
        x = (np.sqrt(20.) - 4.) / 2
        weight = (1 - x ** 2) / (1 + x ** 2)
        self.assertAlmostEqual(n[20], weight, places=7)
        self.assertAlmostEqual(n.sum(), 1., places=7)


class TestHartreePoisson(unittest.TestCase):

    def test_first_order_in_the_interaction(self):
        # two dimers coupled by charge only: no exchange, so that the Hartree
        # density is exact to first order in the interaction
        ham = np.zeros((4, 4))
        ham[0, 1] = ham[1, 0] = ham[2, 3] = ham[3, 2] = -1.
        ham[0, 0], ham[3, 3] = 0.4, -0.3
        shape = np.zeros((4, 4))
        shape[0, 2] = shape[2, 0] = 1.
        shape[1, 3] = shape[3, 1] = 0.5
        shape[0, 3] = shape[3, 0] = 0.7
        errors, shifts = [], []
        free = equilibrium_density(Transport(ham))
        for g in (0.04, 0.02):
            res = hartree_poisson(Transport(ham), g * shape, tol=1e-11)
            exact = exact_diagonalization(ham, 2, V=g * shape).densities()[0]
            errors.append(np.abs(res.density - exact).max())
            shifts.append(np.abs(exact - free).max())
        self.assertLess(errors[1], 0.02 * shifts[1])
        self.assertAlmostEqual(errors[0] / errors[1], 4., delta=0.3)

    def test_quantum_capacitance(self):
        # a uniform ring: the density of states is in series with the gate
        n, temp, u0 = 24, 0.2, 2.
        ham = -np.roll(np.eye(n), 1, 0) - np.roll(np.eye(n), -1, 0)
        en = np.linalg.eigvalsh(ham)
        gate = [hartree_poisson(Transport(ham), u0 * np.eye(n), -v, background=0.5, mu=-0.4, temperature=temp,
                                tol=1e-11) for v in (0.99, 1.01)]
        dn = (gate[1].density[0] - gate[0].density[0]) / 0.02
        v = (gate[0].potential[0] + gate[1].potential[0]) / 2
        f = fermi_dirac(en, -0.4 - v, temp)
        dos = np.mean(f * (1 - f)) / temp
        self.assertAlmostEqual(1 / dn, u0 + 1 / dos, places=3)

    def test_bias(self):
        # the ends of a biased screened chain: at zero interaction the density is
        # the mean of the two leads', and the self-consistent one is less polarized
        tr = chain(9)
        free = hartree_poisson(tr, np.zeros((9, 9)), mu=[0.2, -0.2], n_bias=30)
        np.testing.assert_allclose(free.density, 0.5, atol=1e-6)
        self.assertEqual(free.iterations, 1)
        step = np.where(np.arange(9) < 4, 0.6, 0.)
        for temp in (0., 0.02):
            bare = hartree_poisson(tr, np.zeros((9, 9)), step, mu=[0.2, -0.2], temperature=temp, n_bias=60)
            res = hartree_poisson(tr, 3 * np.eye(9), step, 0.5, mu=[0.2, -0.2], temperature=temp, n_bias=60,
                                  mixing=0.8)
            self.assertLess(np.abs(res.density - 0.5).max(), 0.8 * np.abs(bare.density - 0.5).max())
            np.testing.assert_allclose(res.potential, step + 3 * (res.density - 0.5), atol=1e-7)
            np.testing.assert_allclose(res.transport.ham, tr.ham + np.diag(res.potential))

    def test_bound_state_of_a_lead(self):
        # a dimerized lead ends with a state at E = 0, where its self-energy
        # diverges: the middle node of an odd quadrature falls on it
        tr = chain(5, leads=False)
        tr.add_lead([[0., -0.5], [-0.5, 0.]], [[0., 0.], [-1., 0.]], [[-1., 0.]], [0])
        tr.add_lead([[0.]], [[-1.]], -np.eye(1), [4])
        odd, even = (hartree_poisson(tr, np.zeros((5, 5)), mu=[-0.2, 0.2], n_bias=n).density for n in (41, 60))
        np.testing.assert_allclose(odd, even, atol=1e-8)
        self.assertGreater(np.abs(odd - equilibrium_density(tr, -0.2)).max(), 1e-3)

    def test_potential_out_of_the_window(self):
        # a deep well takes states below the first contour
        tr, well = chain(5), np.array([0., 0., -9., 0., 0.])
        ham = tr.ham + np.diag(well)
        deep = Transport(ham)
        deep.leads, deep._laws = tr.leads, tr._laws
        res = hartree_poisson(tr, 0.5 * np.eye(5), 0.5 * well, 0.5, mu=-0.3, potential=np.zeros(5))
        self.assertLess(np.abs(res.density - equilibrium_density(res.transport, -0.3)).max(), 1e-7)
        res = hartree_poisson(tr, np.zeros((5, 5)), well, mu=-0.3, potential=np.zeros(5))
        np.testing.assert_allclose(res.density, equilibrium_density(deep, -0.3), atol=1e-7)

    def test_validation(self):
        tr = chain(4)
        eye = np.eye(4)
        with self.assertRaises(RuntimeError):
            hartree_poisson(tr, eye, temperature=0.1, max_iter=1)
        for kwargs in ({'coulomb': np.eye(3)}, {'coulomb': eye, 'external': np.ones(3)},
                       {'coulomb': eye, 'mu': [0., 0., 0.]}):
            with self.assertRaises(ValueError):
                hartree_poisson(tr, **kwargs)
        with self.assertRaises(TypeError):
            equilibrium_density(tr.ham)


if __name__ == '__main__':
    unittest.main()
