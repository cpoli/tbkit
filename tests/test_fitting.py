"""
Fits of model parameters to reference bands.
"""
import unittest

import numpy as np

import tbkit.lattices as lattices
from tbkit.fitting import _band_derivatives, _least_squares, fit_bands
from tbkit.floquet import FloquetKSpace
from tbkit.kspace import KSpace, PAULI
from tbkit.slater_koster import sk_kspace

TRUE = {'t': -2.8, 't2': 0.1, 't3': -0.2}
START = {'t': -2., 't2': 0., 't3': 0.}
K = np.random.default_rng(0).uniform(-3., 3., (60, 2))


def graphene(**params):
    ks = KSpace(lattices.honeycomb())
    ks.set_hopping([{'n': 1, 't': lambda si, sj, t: t}, {'n': 2, 't': lambda si, sj, t2: t2},
                    {'n': 3, 't': lambda si, sj, t3=0.: t3}])
    ks.set_params(**params)
    return ks


def overlapping(e0, t, s):
    ks = KSpace(lattices.honeycomb())
    ks.set_onsite({'a': e0, 'b': e0})
    ks.set_hopping([{'n': 1, 't': t}])
    ks.set_overlap([{'n': 1, 't': s}])
    return ks


def numerical(at, x, k, h=1e-5):
    steps = h * np.eye(len(x))
    return np.stack([(at(x + s)._eigs(k) - at(x - s)._eigs(k)) / (2 * h) for s in steps], axis=-1)


class TestRecovery(unittest.TestCase):
    def test_displaced_start(self):
        model = graphene(t=1.)
        fit = fit_bands(model, START, K, graphene(**TRUE).get_bands(K))
        for name, val in TRUE.items():
            self.assertLess(abs(fit.params[name] - val), 1e-8)
        self.assertTrue(fit.converged)
        self.assertLess(fit.rms.max(), 1e-8)
        self.assertEqual(fit.dof, 117)
        self.assertEqual(model.params, {'t': 1.})  # the input is untouched
        self.assertEqual(fit.model.params, fit.params)
        fit.model.set_hopping([{'n': 1, 't': 1.}])
        self.assertEqual(model._hop_const, [])

    def test_fixed_parameter(self):
        fit = fit_bands(graphene(t2=0.1, t3=-0.2), {'t': -2}, K, graphene(**TRUE).get_bands(K))
        self.assertLess(abs(fit.params['t'] + 2.8), 1e-8)
        self.assertEqual(fit.model.params['t2'], 0.1)

    def test_overlap_builder(self):
        true = {'e0': 0.3, 't': -3., 's': 0.12}
        fit = fit_bands(overlapping, {'e0': 0., 't': -2.5, 's': 0.05}, K, overlapping(**true).get_bands(K))
        for name, val in true.items():
            self.assertLess(abs(fit.params[name] - val), 1e-8)

    def test_slater_koster_subset_of_bands(self):
        def model(e_p, pps, ppp):
            return sk_kspace(lattices.honeycomb(), {'a': ['px', 'py'], 'b': ['px', 'py']},
                             {1: {'pp_sigma': pps, 'pp_pi': ppp}}, onsite={'a': e_p, 'b': e_p})
        true = {'e_p': 0.5, 'pps': 4., 'ppp': -1.}
        ref = model(**true).get_bands(K)[:, [0, 1]]
        fit = fit_bands(model, {'e_p': 0.2, 'pps': 3.5, 'ppp': -0.7}, K, ref, bands=[0, 1])
        for name, val in true.items():
            self.assertLess(abs(fit.params[name] - val), 1e-7)
        self.assertEqual(fit.rms.shape, (2,))


class TestStatistics(unittest.TestCase):
    def test_noise_within_the_covariance(self):
        # normalized deviations over many noisy references: unit variance
        exact, sigma = graphene(**TRUE).get_bands(K), 0.02
        rng, pulls = np.random.default_rng(1), []
        for _ in range(60):
            fit = fit_bands(graphene(), TRUE, K, np.sort(exact + sigma * rng.normal(size=exact.shape), axis=1))
            pulls.append([(fit.params[n] - TRUE[n]) / fit.errors[n] for n in TRUE])
            self.assertTrue(np.allclose(np.sqrt(np.diag(fit.covariance)), list(fit.errors.values())))
        self.assertTrue(np.allclose(np.std(pulls, axis=0), 1., rtol=1e-6, atol=0.35))

    def test_weights(self):
        ref = graphene(**TRUE).get_bands(K)
        ref[:5] += 1.  # outliers
        w = np.ones((len(K), 1))
        w[:5] = 0.
        fit = fit_bands(graphene(), START, K, ref, weights=w)
        self.assertLess(abs(fit.params['t'] + 2.8), 1e-8)
        self.assertEqual(fit.dof, 107)
        self.assertGreater(fit.rms.min(), 0.1)  # not weighted
        self.assertGreater(abs(fit_bands(graphene(), START, K, ref).params['t2'] - 0.1), 1e-3)

    def test_undetermined_parameters(self):
        # only t + u matters, and v not at all
        ks = KSpace(lattices.honeycomb())
        ks.set_hopping([{'n': 1, 't': lambda si, sj, t, u, v: t + u + 0. * v}])
        ks.set_params(u=0., v=0.)
        ref = graphene(t=-2.8, t2=0.).get_bands(K)
        for start in ({'t': -2., 'u': 0.}, {'t': -2., 'v': 0.}):
            fit = fit_bands(ks, start, K, ref)
            self.assertTrue(np.isinf(fit.covariance).all())
            self.assertLess(fit.rms.max(), 1e-8)

    def test_no_degrees_of_freedom(self):
        fit = fit_bands(graphene(t2=0., t3=0.), {'t': -2.}, K[:1], graphene(t=-2.8, t2=0.).get_bands(K[:1])[:, :1],
                        bands=[0])
        self.assertEqual(fit.dof, 0)
        self.assertEqual(fit.errors['t'], np.inf)

    def test_covariance_of_a_line(self):
        x = np.linspace(0., 1., 20)
        y = 1. + 2e3 * x + np.random.default_rng(2).normal(size=20)
        a = np.stack([np.ones(20), x], axis=1)
        p, cov, chi2, dof, converged = _least_squares(lambda q: a @ q - y, lambda q: a, np.zeros(2), 20)
        exact, exact_cov = np.polyfit(x, y, 1, cov=True)
        self.assertTrue(np.allclose(p, exact[::-1]))
        self.assertTrue(np.allclose(cov, exact_cov[::-1, ::-1]))
        self.assertTrue(converged and dof == 18 and chi2 > 0)


class TestDerivatives(unittest.TestCase):
    def check(self, at, x, k):
        self.assertLess(np.abs(_band_derivatives(at, x, k)[1] - numerical(at, x, k)).max(), 1e-6)

    def test_hoppings(self):
        self.check(lambda x: graphene(t=x[0], t2=x[1], t3=x[2]), np.array([-2.8, 0.1, -0.2]), K)

    def test_overlap(self):
        self.check(lambda x: overlapping(*x), np.array([0.3, -3., 0.12]), K)

    def test_nonlinear_parameter(self):
        def at(x):
            ks = KSpace(lattices.honeycomb())
            ks.set_hopping([{'n': 1, 't': x[0] * np.exp(-x[1])}])
            return ks
        self.check(at, np.array([-2.8, 0.4]), K)

    def test_kramers_pairs(self):
        # every level is doubly degenerate, and stays so
        def at(x):
            ks = KSpace(lattices.honeycomb(), spin=True)
            ks.set_hopping([{'n': 1, 't': x[0]}, {'n': 2, 't': x[1]}])
            return ks
        self.check(at, np.array([-2.8, 0.1]), K)

    def test_split_level(self):
        # a Zeeman field from zero splits each level by +-b
        def at(x):
            ks = KSpace(lattices.square(), spin=True)
            ks.set_onsite({'a': x[0] * PAULI['x']})
            ks.set_hopping([{'n': 1, 't': 1.}])
            return ks
        self.assertTrue(np.allclose(_band_derivatives(at, np.zeros(1), K)[1][:, :, 0], [-1., 1.]))
        fit = fit_bands(lambda b: at([b]), {'b': 0.}, K, at([0.3]).get_bands(K))
        self.assertLess(abs(fit.params['b'] - 0.3), 1e-8)


def lossy(t=-2.8, loss=0.4, s=0.):
    ks = KSpace(lattices.honeycomb())
    ks.set_onsite({'a': -1j * loss, 'b': 0.3})
    ks.set_hopping([{'n': 1, 't': t}])
    if s:
        ks.set_overlap([{'n': 1, 't': s}])
    return ks


class TestBounds(unittest.TestCase):
    def test_limits(self):
        ref = graphene(**TRUE).get_bands(K)
        free = fit_bands(graphene(t=1.), START, K, ref, bounds={'t': (-4., 0.), 't3': (-np.inf, 1.)})
        for name, val in TRUE.items():
            self.assertLess(abs(free.params[name] - val), 1e-6)
        stopped = fit_bands(graphene(t=1.), START, K, ref, bounds={'t': (-2.5, 0.)})
        self.assertLess(abs(stopped.params['t'] + 2.5), 1e-6)
        self.assertGreater(stopped.chi2, 1e-3)


class TestFollow(unittest.TestCase):
    """Two bands e1 + 2 t1 cos k and e2 + 2 t2 cos k that cross without coupling."""
    k = np.linspace(0.05, 3., 41)[:, None]

    def crossing(self, e=0., t1=-1., t2=0.5, s=0.):
        ks = KSpace(lattices.chain(), spin=True)
        ks.set_onsite({'a': e * PAULI['z']})
        ks.set_hopping([{'n': 1, 't': np.diag([t1, t2])}])
        if s:
            ks.set_overlap([{'n': 1, 't': s * np.eye(2)}])
        return ks

    def exact(self, e, t1, t2, s=0.):
        c = 2 * np.cos(self.k)
        return np.hstack([e + t1 * c, -e + t2 * c]) / (1 + s * c)

    def test_crossing(self):
        for s in (0., 0.1):
            true = {'e': 0.2, 't1': -0.9, 't2': 0.6}
            ref = self.exact(s=s, **true)
            self.assertTrue((np.diff(ref) > 0).any() and (np.diff(ref) < 0).any())
            fit = fit_bands(lambda **p: self.crossing(s=s, **p), {'e': 0.1, 't1': -1., 't2': 0.5}, self.k, ref,
                            follow=True)
            for name, val in true.items():
                self.assertLess(abs(fit.params[name] - val), 1e-8)
        # one of the two bands is enough for its own parameters
        fit = fit_bands(lambda t1: self.crossing(0.2, t1, 0.6), {'t1': -1.}, self.k, ref[:, :1] * (
            1 + 0.2 * np.cos(self.k)), bands=[0], follow=True)
        self.assertLess(abs(fit.params['t1'] + 0.9), 1e-8)

    def test_exact_crossing_on_the_path(self):
        # both orbitals are mixed by a constant rotation; the bands meet at k = pi/2, a k-point of the path
        rot = np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])

        def model(t1, t2):
            ks = KSpace(lattices.chain(), spin=True)
            ks.set_hopping([{'n': 1, 't': rot @ np.diag([t1, t2]) @ rot.T}])
            return ks
        k = np.linspace(0., np.pi, 21)[:, None]
        ref = 2 * np.cos(k) * [-0.9, 0.6]
        fit = fit_bands(model, {'t1': -1., 't2': 0.5}, k, ref, follow=True)
        self.assertLess(abs(fit.params['t1'] + 0.9) + abs(fit.params['t2'] - 0.6), 1e-8)
        self.assertLess(fit.rms.max(), 1e-8)


class TestNonHermitian(unittest.TestCase):
    def test_recovery(self):
        rng = np.random.default_rng(3)
        for s in (0., 0.1):
            ref = rng.permuted(lossy(s=s).get_bands(K), axis=1)
            fit = fit_bands(lambda t, loss: lossy(t, loss, s), {'t': -2.5, 'loss': 0.2}, K, ref)
            self.assertLess(abs(fit.params['t'] + 2.8) + abs(fit.params['loss'] - 0.4), 1e-8)
            self.assertEqual(fit.dof, 238)
            self.assertLess(fit.rms.max(), 1e-8)

    def test_fewer_bands(self):
        en = lossy().get_bands(K)
        upper = np.take_along_axis(en, en.real.argmax(axis=1)[:, None], axis=1)
        fit = fit_bands(lossy, {'t': -2.5, 'loss': 0.2}, K, upper)
        self.assertLess(abs(fit.params['t'] + 2.8) + abs(fit.params['loss'] - 0.4), 1e-8)

    def test_derivatives(self):
        def at(x):
            return lossy(*x)
        x = np.array([-2.8, 0.4, 0.1])
        en, slopes = _band_derivatives(at, x, K)
        h = 1e-5
        for n, step in enumerate(h * np.eye(3)):
            up, down = at(x + step)._eigs(K), at(x - step)._eigs(K)
            near = [np.take_along_axis(e, np.abs(en[:, :, None] - e[:, None]).argmin(axis=2), axis=1)
                    for e in (up, down)]
            self.assertLess(np.abs((near[0] - near[1]) / (2 * h) - slopes[:, :, n]).max(), 1e-6)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.ks, self.ref = graphene(**TRUE), graphene(**TRUE).get_bands(K)

    def refused(self, error, model=None, params=START, k=K, ref=None, **kwargs):
        with self.assertRaises(error):
            fit_bands(self.ks if model is None else model, params, k, self.ref if ref is None else ref, **kwargs)

    def test_model_and_params(self):
        self.refused(TypeError, model=3)
        self.refused(TypeError, model=lambda t, t2, t3: None)
        for params in ([1.], {1: 1.}, {'t': 'a'}):
            self.refused(TypeError, params=params)
        for params in ({}, {'t': np.nan}, {'tt': 1.}):
            self.refused(ValueError, params=params)
        ks = KSpace(lattices.honeycomb())
        ks.set_hopping([{'n': 1, 't': lambda si, sj, **p: p['t']}])
        self.assertLess(abs(fit_bands(ks, {'t': -2.}, K, ks_bands(-2.8)).params['t'] + 2.8), 1e-8)

    def test_bounds(self):
        for bounds in ([1.], {'t': 1.}, {'t': ('a', 1.)}):
            self.refused(TypeError, bounds=bounds)
        for bounds in ({'x': (0., 1.)}, {'t': (0., 1.)}, {'t': (-1., -3.)}, {'t': (np.nan, 0.)}):
            self.refused(ValueError, bounds=bounds)

    def test_non_hermitian_and_driven(self):
        ref = lossy().get_bands(K)
        self.refused(ValueError, model=lossy, params={'t': 1.}, ref=ref, bands=[0, 1])
        self.refused(ValueError, model=lossy, params={'t': 1.}, ref=ref, follow=True)
        self.refused(ValueError, model=lossy, params={'t': 1.}, ref=np.ones((60, 3)))
        self.refused(TypeError, follow=1)

        def driven(t):
            return FloquetKSpace(graphene(t=t, t2=0.), lambda s: (np.cos(s), np.sin(s)), 2 * np.pi)
        self.refused(ValueError, model=driven, params={'t': 1.})

    def test_reference(self):
        self.refused(ValueError, k=K[:, :1])
        for ref in (self.ref[:-1], self.ref[:, 0], self.ref + 0j, self.ref * np.nan, self.ref[:, ::-1],
                    self.ref[:, :1]):
            self.refused(ValueError, ref=ref)
        self.refused(ValueError, bands=[1, 0])
        for w in (np.ones(3), -np.ones(2), np.zeros(2), np.array([1., np.inf]), np.ones(2) * 1j,
                  np.ones((1, 60, 2))):
            self.refused(ValueError, weights=w)


def ks_bands(t):
    return graphene(t=t, t2=0.).get_bands(K)


if __name__ == '__main__':
    unittest.main()
