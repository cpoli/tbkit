"""
Transfer-matrix Lyapunov exponents and localization lengths of strips.
"""
import unittest

import numpy as np

import tbkit.lattices as lattices
from tbkit.kspace import ribbon
from tbkit.localization import level_spacing_ratio, lyapunov_exponents, scaling_fit
from tbkit.transport import lead_from_kspace

SQUARE = [{'i': 0, 'j': 0, 'R': (1, 0), 't': 1.}, {'i': 0, 'j': 0, 'R': (0, 1), 't': 1.}]


class TestCleanStrips(unittest.TestCase):
    def test_chain_outside_the_band(self):
        res = lyapunov_exponents([[0.]], [[1.]], 3., n_slices=2000, seed=0)
        self.assertLess(abs(res.exponents[0, 0] - np.arccosh(1.5)), 1e-10)
        self.assertLess(abs(res.localization_length[0] - 1 / np.arccosh(1.5)), 1e-9)

    def test_second_neighbours(self):
        # roots of t2 z^4 + t1 z^3 - E z^2 + t1 z + t2 = 0
        t1, t2, e = 1., 0.3, 3.5
        logs = np.log(np.abs(np.roots([t2, t1, -e, t1, t2])))
        exact = np.sort(logs[logs > 0])[::-1]
        res = lyapunov_exponents(0., [[[t1]], [[t2]]], e, n_slices=2000, seed=0)
        self.assertTrue(np.allclose(res.exponents[0], exact, atol=1e-9))

    def test_ribbon_channels(self):
        # open ribbon of 3 cells: channels 2 cos(n pi / 4), each with arccosh(|E - eps_n| / 2)
        h0, v = lead_from_kspace(ribbon(lattices.square(), SQUARE, 3, direction=1))
        eps = 2 * np.cos(np.arange(1, 4) * np.pi / 4)
        res = lyapunov_exponents(h0, v, 5., n_slices=1000, seed=0)
        self.assertTrue(np.allclose(res.exponents[0], np.sort(np.arccosh((5. - eps) / 2))[::-1], atol=1e-9))


class TestDisorderedStrips(unittest.TestCase):
    def test_thouless_weak_disorder(self):
        # 1 / lambda = W^2 / (24 (4 - E^2)) to second order in W
        energies = np.array([0.5, 1.])
        res = lyapunov_exponents([[0.]], [[1.]], energies, disorder=1., n_slices=10 ** 5, seed=1)
        ref = 1 / (24 * (4 - energies ** 2))
        self.assertTrue(np.all(np.abs(res.exponents[:, 0] - ref) < 3 * res.error + 0.02 * ref))
        self.assertTrue(np.all(res.error < 0.05 * ref))
        self.assertTrue(np.allclose(res.length_error, res.error * res.localization_length ** 2))

    def test_energies_share_the_strip(self):
        together = lyapunov_exponents(0., [[[1.]], [[0.3]]], [0.1, 1.3], disorder=2., n_slices=4000, seed=3)
        for n, e in enumerate((0.1, 1.3)):
            alone = lyapunov_exponents(0., [[[1.]], [[0.3]]], e, disorder=2., n_slices=4000, seed=3)
            self.assertTrue(np.allclose(together.exponents[n], alone.exponents[0], rtol=1e-12))
            self.assertAlmostEqual(together.error[n], alone.error[0], places=12)

    def test_real_and_complex_arithmetic(self):
        # a phase on every coupling along the strip is a gauge choice; the real
        # start basis and the disorder are the same draws for both
        h0 = np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)
        args = {'energies': 0.3, 'disorder': 3., 'n_slices': 4000, 'seed': 2}
        real = lyapunov_exponents(h0, np.eye(4), **args)
        phase = lyapunov_exponents(h0, 1j * np.eye(4), **args)
        self.assertTrue(np.allclose(real[0], phase[0], rtol=0.05))

    def test_qr_every(self):
        once = lyapunov_exponents(0., 1., 0.3, disorder=2., n_slices=4000, seed=4)
        every4 = lyapunov_exponents(0., 1., 0.3, disorder=2., n_slices=4000, seed=4, qr_every=4, n_warmup=0)
        self.assertGreater(once.exponents[0, 0], 0.)
        self.assertLess(abs(once.exponents[0, 0] - every4.exponents[0, 0]), 4 * (once.error[0] + every4.error[0]))


class TestChecks(unittest.TestCase):
    def test_arguments(self):
        self.assertRaises(ValueError, lyapunov_exponents, [[0., 1.], [0., 0.]], np.eye(2), 0.)
        self.assertRaises(ValueError, lyapunov_exponents, [[0.]], np.eye(2), 0.)
        self.assertRaises(ValueError, lyapunov_exponents, np.zeros((2, 2)), [[1., 1.], [1., 1.]], 0.)
        self.assertRaises(TypeError, lyapunov_exponents, [[0.]], [[1.]], 1j)
        self.assertRaises(ValueError, lyapunov_exponents, [[0.]], [[1.]], 0., disorder=-1.)
        self.assertRaises(TypeError, lyapunov_exponents, [[0.]], [[1.]], 0., n_chunks=2.)
        self.assertRaises(ValueError, lyapunov_exponents, [[0.]], [[1.]], 0., n_chunks=1)
        self.assertRaises(ValueError, lyapunov_exponents, [[0.]], [[1.]], 0., n_slices=10, qr_every=2, n_chunks=6)


class TestScalingFit(unittest.TestCase):
    sizes = np.array([4., 6., 8., 12., 16.])
    disorder = np.linspace(15., 18., 9)

    def data(self, coef, y=0., w_c=16.5, nu=1.57):
        # known scaling function, in x = (W - W_c) M^(1/nu) and M^y
        x = (self.disorder - w_c) * self.sizes[:, None] ** (1 / nu)
        return sum(self.sizes[:, None] ** (i * y) * np.polyval(row[::-1], x) for i, row in enumerate(coef))

    def fit(self, values, errors, **kwargs):
        return scaling_fit(self.sizes[:, None], self.disorder, values, errors, seed=1, **kwargs)

    def test_exact_data(self):
        coef = [[0.576, -0.05, 0.002, 1e-4]]
        fit = self.fit(self.data(coef), 1e-3, n_bootstrap=2)
        self.assertTrue(np.allclose([fit.w_c, fit.nu], [16.5, 1.57], atol=1e-7))
        self.assertTrue(np.allclose(fit.coefficients, coef, atol=1e-7))
        self.assertTrue(np.isnan(fit.y))
        self.assertEqual(fit.dof, 45 - 6)
        self.assertLess(abs(fit.goodness - 1), 1e-10)

    def test_exact_data_with_irrelevant_variable(self):
        coef = [[0.576, -0.05, 0.002], [0.4, 0.02, 0.001]]
        exact = self.data(coef, y=-2.)
        fit = self.fit(exact, 1e-3, order=2, order_irrelevant=1, n_bootstrap=2)
        self.assertTrue(np.allclose([fit.w_c, fit.nu, fit.y], [16.5, 1.57, -2.], atol=1e-5))
        self.assertTrue(np.allclose(fit.coefficients, coef, atol=1e-5))
        self.assertTrue(np.allclose(fit.evaluate(self.sizes[:, None], self.disorder), exact, atol=1e-8))
        self.assertTrue(np.allclose(fit.evaluate(self.sizes[:, None], self.disorder, corrections=False),
                                    self.data(coef[:1]), atol=1e-5))

    def test_nonlinear_scaling_variable(self):
        # x = u(W) M^(1/nu) with u = (W - W_c) + 0.1 (W - W_c)^2
        w_c, nu = 16.5, 1.57
        u = self.disorder - w_c + 0.1 * (self.disorder - w_c) ** 2
        exact = np.polyval([0.002, -0.05, 0.576], u * self.sizes[:, None] ** (1 / nu))
        fit = self.fit(exact, 1e-3, order=2, order_disorder=2, n_bootstrap=2)
        self.assertTrue(np.allclose([fit.w_c, fit.nu], [w_c, nu], atol=1e-6))
        self.assertTrue(np.allclose(fit.disorder_coefficients, [1., 0.1], atol=1e-6))
        self.assertTrue(np.allclose(fit.evaluate(self.sizes[:, None], self.disorder), exact, atol=1e-8))
        self.assertEqual(fit.dof, 45 - 6)
        linear = self.fit(exact, 1e-3, order=2, n_bootstrap=2)
        self.assertGreater(linear.chi2, 10.)
        self.assertTrue(np.array_equal(linear.disorder_coefficients, [1.]))
        with self.assertRaises(ValueError):
            self.fit(exact, 1e-3, order_disorder=0)

    def test_intervals_cover_the_truth(self):
        # 40 data sets: about 95% of the intervals hold W_c and nu, and
        # chi2 is about dof when the errors are right
        exact = self.data([[0.576, -0.05, 0.002]])
        rng = np.random.default_rng(3)
        fits = [self.fit(exact + 0.005 * rng.standard_normal(exact.shape), 0.005, order=2, n_bootstrap=60)
                for _ in range(40)]
        for name, truth in (('w_c_interval', 16.5), ('nu_interval', 1.57)):
            low, high = np.array([getattr(f, name) for f in fits]).T
            self.assertGreaterEqual(np.count_nonzero((low < truth) & (truth < high)), 34)
            self.assertTrue(np.all(low < high))
        self.assertLess(abs(np.mean([f.chi2 / f.dof for f in fits]) - 1), 0.12)
        self.assertGreater(np.mean([f.goodness for f in fits]), 0.3)

    def test_irrelevant_interval_and_goodness(self):
        exact = self.data([[0.576, -0.05], [0.8, 0.]], y=-2.)
        noisy = exact + 0.002 * np.random.default_rng(0).standard_normal(exact.shape)
        good = self.fit(noisy, 0.002, order=1, order_irrelevant=1, n_bootstrap=40)
        self.assertTrue(good.y_interval[0] < -2. < good.y_interval[1])
        self.assertTrue(good.w_c_interval[0] < 16.5 < good.w_c_interval[1])
        self.assertGreater(good.goodness, 0.01)
        # the same data without the corrections are rejected
        self.assertLess(self.fit(noisy, 0.002, order=1, n_bootstrap=2).goodness, 1e-6)


class TestLevelSpacingRatio(unittest.TestCase):
    def test_by_hand(self):
        # spacings 1, 2, 1, 4: ratios 1/2, 1/2, 1/4, in any order of the levels
        self.assertLess(abs(level_spacing_ratio([8., 0., 1., 4., 3.], window=1.) - 5 / 12), 1e-12)

    def test_degenerate_levels(self):
        self.assertLess(abs(level_spacing_ratio([0., 0., 0., 1.], window=1.)), 1e-12)

    def test_random_matrices_and_poisson(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((200, 60, 60))
        goe = level_spacing_ratio(np.linalg.eigvalsh(a + a.transpose(0, 2, 1)))
        self.assertEqual(goe.shape, (200,))
        self.assertLess(abs(goe.mean() - 0.5307), 0.015)
        poisson = level_spacing_ratio(rng.random((200, 200)))
        self.assertLess(abs(poisson.mean() - (2 * np.log(2) - 1)), 0.01)


if __name__ == '__main__':
    unittest.main()
