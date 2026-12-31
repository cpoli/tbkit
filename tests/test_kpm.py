"""
Kernel polynomial method: exact identities against diagonalization, and
stochastic traces; the Kubo-Bastin Hall conductivity on a torus; Chebyshev
time evolution, the spectral function A(k, E) and the optical conductivity.
"""
import os
import unittest
from unittest import mock

import numpy as np
import scipy.linalg as LA
import scipy.sparse as sparse
from scipy.integrate import trapezoid

import tbkit.kpm as kpm
import tbkit.lattices as lattices
import tbkit.moire as moire
import tbkit.optics as optics
from tbkit.kspace import KSpace
from tbkit.propagation import Propagation
from tbkit.system import System
from tests.test_hall import anisotropic_haldane, haldane, torus_kubo
from tests.test_optics import graphene as gapped_graphene, rice_mele


def disordered_square(n=8, w=1., seed=3):
    np.random.seed(seed)
    lat = lattices.square()
    lat.get_lattice(n, n)
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.set_onsite({'a': 0.})
    sys.set_onsite_dis(w)
    sys.get_ham()
    return sys


def smoothed_deltas(sys, n_moments, e_grid, kernel='jackson'):
    '''delta_K(E - E_a) for every eigenvalue, from the same truncated series.'''
    en, vec = LA.eigh(sys.ham.toarray())
    _, _, coef, a, b = kpm._setup(sys.ham, n_moments, kernel, None, e_grid)
    tm = np.cos(np.arange(n_moments)[:, None] * np.arccos((en - b) / a)[None, :])
    return coef.T @ tm, en, vec


class TestKernels(unittest.TestCase):

    def test_kernels(self):
        g = kpm.jackson_kernel(64)
        self.assertAlmostEqual(g[0], 1.)
        self.assertTrue(np.all(np.diff(g) < 0) and g[-1] > 0)
        gl = kpm.lorentz_kernel(64, lam=4.)
        self.assertAlmostEqual(gl[0], 1.)
        self.assertRaises(ValueError, kpm.jackson_kernel, 0)
        self.assertRaises(ValueError, kpm.lorentz_kernel, 8, -1.)

    def test_bounds(self):
        sys = disordered_square()
        lo, hi = kpm.spectral_bounds(sys.ham)
        en = LA.eigvalsh(sys.ham.toarray())
        self.assertLessEqual(lo, en.min())
        self.assertGreaterEqual(hi, en.max())


class TestThreads(unittest.TestCase):
    '''Row blocks shared among threads: results independent of the threads.'''

    def tearDown(self):
        kpm.set_workers(min(4, os.cpu_count() or 1))

    def run_all(self, sys, ham_c, vx, vy):
        return [kpm.dos(sys.ham, 64, 3, seed=1)[1], kpm.ldos(sys.ham, 5, 64)[1],
                kpm.dos(ham_c, 64, 3, seed=1)[1],
                kpm.hall_conductivity(ham_c, vx, vy, n_moments=32, n_random=2, seed=1)[1],
                kpm.time_evolution(sys.ham, np.eye(sys.ham.shape[0])[0], [1., 2.])[1]]

    def test_workers_and_blocks(self):
        sys = disordered_square()
        hal = haldane(M=0.3)
        ham_c = hal.finite_ham(4, periodic=True, sparse=True)
        vx, vy = hal.finite_velocity(4, periodic=True, sparse=True)
        ref = self.run_all(sys, ham_c, vx, vy)  # a single row block
        with mock.patch.object(kpm, '_BLOCK_WORK', 64), mock.patch.object(kpm, '_BLOCK_NNZ', 16):
            kpm.set_workers(1)
            serial = self.run_all(sys, ham_c, vx, vy)
            kpm.set_workers(3)
            threaded = self.run_all(sys, ham_c, vx, vy)
        for got, one, whole in zip(threaded, serial, ref):
            self.assertTrue(np.array_equal(got, one))  # same blocks, same sums, any number of threads
            self.assertTrue(np.allclose(got, whole, rtol=1e-10, atol=1e-12))  # other blocks: rounding only

    def test_single_moment(self):
        sys = disordered_square(3)
        op = kpm._Operator(sys.ham)
        vec = np.ones((9, 1))
        self.assertEqual(len(list(kpm._chebyshev(op, vec, 1))), 1)
        self.assertTrue(np.array_equal(kpm._chebyshev_sum(op, vec, np.array([2.])), 2 * vec))

    def test_checks(self):
        self.assertRaises(ValueError, kpm.set_workers, 0)
        self.assertRaises(TypeError, kpm.set_workers, 2.)


class TestDOS(unittest.TestCase):

    def test_exact_trace_identity(self):
        # with the exact trace, the KPM DOS is exactly the sum of the
        # kernel-broadened deltas of the eigenvalues
        sys = disordered_square()
        for kernel in ('jackson', 'lorentz'):
            e_grid, rho = kpm.dos(sys.ham, 64, None, kernel=kernel)
            deltas, _, _ = smoothed_deltas(sys, 64, e_grid, kernel)
            self.assertTrue(np.allclose(rho, deltas.sum(axis=1)))
        self.assertAlmostEqual(trapezoid(rho, e_grid) / sys.lat.sites, 1., places=2)

    def test_dos_from_levels(self):
        sys = disordered_square()
        e_grid, rho = kpm.dos(sys.ham, 64, None)
        levels = LA.eigvalsh(sys.ham.toarray())
        ref = kpm.dos_from_levels(levels, 64, kpm.spectral_bounds(sys.ham), e_grid)
        self.assertTrue(np.allclose(rho, ref))
        self.assertRaises(ValueError, kpm.dos_from_levels, [100.], 64, (-1., 1.), [0.])
        self.assertRaises(ValueError, kpm.dos_from_levels, [], 64, (-1., 1.), [0.])

    def test_stochastic_trace(self):
        sys = disordered_square(16)
        e_grid = np.linspace(-3., 3., 31)
        _, exact = kpm.dos(sys.ham, 64, None, e_grid=e_grid)
        _, est = kpm.dos(sys.ham, 64, 50, e_grid=e_grid, seed=0)
        self.assertLess(np.max(np.abs(est - exact)) / exact.max(), 0.05)
        _, est2 = kpm.dos(sys.ham, 64, 50, e_grid=e_grid, seed=0)
        self.assertTrue(np.array_equal(est, est2))  # seeded

    def test_chain_dos(self):
        # a long chain: rho(E)/N -> 1/(pi sqrt(4 - E^2))
        lat = lattices.chain()
        lat.get_lattice(20000)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
        sys.get_ham()
        e_grid = np.array([-1., 0., 1.2])
        _, rho = kpm.dos(sys.ham, 512, 20, e_grid=e_grid, seed=1)
        self.assertTrue(np.allclose(rho / 20000, 1. / (np.pi * np.sqrt(4 - e_grid**2)), rtol=0.02))

    def test_ldos(self):
        sys = disordered_square()
        e_grid, rho = kpm.ldos(sys.ham, 5, 64)
        deltas, _, vec = smoothed_deltas(sys, 64, e_grid)
        self.assertTrue(np.allclose(rho, deltas @ np.abs(vec[5]) ** 2))
        self.assertRaises(ValueError, kpm.ldos, sys.ham, 64)
        self.assertRaises(TypeError, kpm.ldos, sys.ham, 1.)

    def test_checks(self):
        sys = disordered_square(3)
        self.assertRaises(ValueError, kpm.dos, sys.ham, 8, None, None, 'gauss')
        self.assertRaises(ValueError, kpm.dos, sys.ham, 8, None, [100.])
        self.assertRaises(ValueError, kpm.dos, sys.ham, 8, 0)
        sys.set_onsite_def({0: 1j})
        sys.get_ham()
        self.assertRaises(ValueError, kpm.dos, sys.ham)


class TestConductivity(unittest.TestCase):

    def test_exact_trace_identity(self):
        # Kubo-Greenwood with the exact trace equals
        # pi/N sum_ab |v_ab|^2 delta_K(E - E_a) delta_K(E - E_b)
        sys = disordered_square()
        x = sys.lat.coor['x']
        e_grid = np.linspace(-3., 3., 13)
        _, sigma = kpm.conductivity(sys.ham, x, 48, None, e_grid=e_grid)
        deltas, _, vec = smoothed_deltas(sys, 48, e_grid)
        ham = sys.ham.toarray()
        vel = 1j * (ham * x[None, :] - x[:, None] * ham)
        v_ab = vec.conj().T @ vel @ vec
        exact = np.pi / sys.lat.sites * np.einsum('ea,ab,eb->e', deltas, np.abs(v_ab)**2, deltas)
        self.assertTrue(np.allclose(sigma, exact))
        self.assertTrue(np.all(sigma > -1e-12))
        _, sigma_r = kpm.conductivity(sys.ham, x, 48, 20, e_grid=e_grid, seed=2, area=64.)
        self.assertLess(np.max(np.abs(sigma_r - sigma)) / sigma.max(), 0.2)
        self.assertRaises(ValueError, kpm.conductivity, sys.ham, x[:3])
        self.assertRaises(ValueError, kpm.conductivity, sys.ham, x, 8, None, None, 'jackson', None,
                                None, -1.)

    def test_disorder_lowers_conductivity(self):
        x = disordered_square(12, 0.5).lat.coor['x']
        e = [0.5]
        weak = kpm.conductivity(disordered_square(12, 0.5).ham, x, 64, None, e_grid=e)[1][0]
        strong = kpm.conductivity(disordered_square(12, 6.).ham, x, 64, None, e_grid=e)[1][0]
        self.assertGreater(weak, strong)



class TestKPMHall(unittest.TestCase):

    def test_matches_exact_diagonalization_on_a_torus(self):
        # n x n torus: the exact Kubo formula (eigenstates of finite_ham,
        # velocities of finite_velocity) is hall_conductivity on the n x n
        # k-mesh; KPM with the exact trace converges to it (up to the
        # kernel's energy resolution), at T = 0 and T > 0
        hal = haldane(M=0.3)
        n = 6
        ham = hal.finite_ham(n, periodic=True, sparse=True)
        vx, vy = hal.finite_velocity(n, periodic=True, sparse=True)
        area = n * n * abs(np.linalg.det(np.array(hal.lat.prim_vec)))
        e_f = np.array([-3., -1.2, -0.5, 0., 0.4, 1.2, 2.5])
        exact = torus_kubo(hal, n, e_f)
        self.assertTrue(np.allclose(exact, hal.hall_conductivity(e_f, nk=n), atol=1e-10))
        _, sigma = kpm.hall_conductivity(ham, vx, vy, 400, None, e_grid=e_f, area=area)
        self.assertLess(np.max(np.abs(sigma - exact)), 3e-3)
        _, sigma_t = kpm.hall_conductivity(ham, vx, vy, 400, None, e_grid=e_f, area=area, temperature=0.05)
        exact_t = hal.hall_conductivity(e_f, temperature=0.05, nk=n)
        self.assertLess(np.max(np.abs(sigma_t - exact_t)), 6e-3)
        # random-phase trace, dense velocities, default grid and area
        e_grid, sigma_r = kpm.hall_conductivity(ham, vx.toarray(), vy.toarray(), 128, 30, seed=1)
        self.assertEqual(len(e_grid), 1001)
        self.assertTrue(np.all(np.isfinite(sigma_r)))

    def test_hall_part_without_c3_symmetry(self):
        # Without a C3 axis, Bastin's sigma_xy has a large symmetric
        # Fermi-surface part in the bands (about -10 here, with the exact
        # trace); the antisymmetric part returned converges to the Berry
        # curvature Kubo formula, between the levels of the torus
        hal = anisotropic_haldane()
        n = 6
        ham = hal.finite_ham(n, periodic=True, sparse=True)
        vx, vy = hal.finite_velocity(n, periodic=True, sparse=True)
        area = n * n * abs(np.linalg.det(np.array(hal.lat.prim_vec)))
        en = LA.eigvalsh(ham.toarray())
        e_f = ((en[1:] + en[:-1]) / 2)[np.diff(en) > 0.15][::3]
        _, sigma = kpm.hall_conductivity(ham, vx, vy, 800, None, e_grid=e_f, area=area)
        self.assertTrue(np.allclose(sigma, torus_kubo(hal, n, e_f), atol=1e-3))
        self.assertGreater(np.max(np.abs(sigma)), 0.05)  # a nontrivial check

    def test_haldane_torus_plateau(self):
        # a Haldane torus of 20 x 20 cells: the Chern number in the gap,
        # both phases, from a few random vectors
        for M, chern in ((0.3, 1.), (1.5, 0.)):
            hal = haldane(M=M)
            n = 20
            ham = hal.finite_ham(n, periodic=True, sparse=True)
            vx, vy = hal.finite_velocity(n, periodic=True, sparse=True)
            area = n * n * abs(np.linalg.det(np.array(hal.lat.prim_vec)))
            _, sigma = kpm.hall_conductivity(ham, vx, vy, 256, 5, e_grid=[0.], area=area, seed=0)
            self.assertAlmostEqual(sigma[0], chern, delta=0.05)

    def test_finite_velocity(self):
        hal = haldane(M=0.3)
        ham = hal.finite_ham(3)
        vx, vy = hal.finite_velocity(3)
        # open sample: v = i[H, r] with the site coordinates
        tau = hal.orbital_positions()
        a = np.array(hal.lat.prim_vec)
        cells = np.array([(n1, n2) for n2 in range(3) for n1 in range(3)])
        r = np.repeat(cells @ a, 2, axis=0) + np.tile(tau, (9, 1))
        self.assertTrue(np.allclose(vx, 1j * (ham @ np.diag(r[:, 0]) - np.diag(r[:, 0]) @ ham)))
        self.assertTrue(np.allclose(vy, 1j * (ham @ np.diag(r[:, 1]) - np.diag(r[:, 1]) @ ham)))
        # sparse and dense agree, with and without periodic boundaries
        for periodic in (False, True):
            self.assertTrue(np.allclose(hal.finite_ham(4, periodic, sparse=True).toarray(),
                                                 hal.finite_ham(4, periodic)))
            for v_s, v_d in zip(hal.finite_velocity(4, periodic, True), hal.finite_velocity(4, periodic)):
                self.assertTrue(np.allclose(v_s.toarray(), v_d))
        self.assertRaises(TypeError, hal.finite_ham, 3, False, 1)
        self.assertRaises(TypeError, hal.finite_velocity, 3, False, 1)
        self.assertRaises(TypeError, hal.finite_velocity, 3, 1)
        self.assertRaises(ValueError, hal.finite_velocity, (3,))

    def test_checks(self):
        hal = haldane(M=0.3)
        ham = hal.finite_ham(3, periodic=True, sparse=True)
        vx, vy = hal.finite_velocity(3, periodic=True, sparse=True)
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, vx[:4, :4], vy)
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, vx, np.eye(2))
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, 1j * vx, vy)
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, vx, vy, 8, None, None, 'jackson', None,
                                None, -1.)
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, vx, vy, 8, None, [0.], 'jackson', None,
                                None, None, -0.1)
        self.assertRaises(ValueError, kpm.hall_conductivity, ham, vx, vy, 8, None, [0.], 'lorentzian')
        # the Lorentz kernel works too
        _, sigma = kpm.hall_conductivity(ham, vx, vy, 64, None, e_grid=[0.], kernel='lorentz')
        self.assertTrue(np.isfinite(sigma[0]))


def graphene(t=1.):
    gra = KSpace(lattices.honeycomb())
    gra.set_hopping([{'i': 0, 'j': 1, 'R': R, 't': t} for R in [(0, 0), (-1, 0), (0, -1)]])
    return gra


def reciprocal(ks):
    a = np.array(ks.lat.prim_vec)[:, :2]
    return 2 * np.pi * np.linalg.inv(a).T


class TestTimeEvolution(unittest.TestCase):

    def test_matches_exponential(self):
        sys = disordered_square()
        psi0 = np.zeros(sys.lat.sites, 'c16')
        psi0[27] = 1.
        times = np.array([0., 0.3, 2., 7.5, 7.5, 20.])
        psi = kpm.time_evolution(sys.ham, psi0, times)
        ham = sys.ham.toarray()
        exact = np.array([LA.expm(-1j * ham * t) @ psi0 for t in times]).T
        self.assertTrue(np.allclose(psi, exact, atol=1e-12))
        self.assertTrue(np.allclose(np.linalg.norm(psi, axis=0), 1.))
        # backwards in time too
        back = kpm.time_evolution(sys.ham, psi[:, -1], [-20.])
        self.assertTrue(np.allclose(back[:, 0], psi0, atol=1e-12))

    def test_ballistic_spread(self):
        # a site state on a chain: psi_n(t) = (-i)^n J_n(2 t tau), <x^2> = 2 t^2 tau^2
        n, t = 401, 1.
        ham = sparse.diags([np.full(n - 1, t), np.full(n - 1, t)], [-1, 1], format='csr')
        psi0 = np.zeros(n, 'c16')
        psi0[n // 2] = 1.
        tau = np.linspace(0., 60., 7)
        psi = kpm.time_evolution(ham, psi0, tau)
        x = np.arange(n) - n // 2
        x2 = (np.abs(psi) ** 2 * x[:, None] ** 2).sum(axis=0)
        self.assertTrue(np.allclose(x2, 2 * t ** 2 * tau ** 2))

    def test_crank_nicolson(self):
        sys = disordered_square(6)
        psi0 = np.zeros(sys.lat.sites, 'c16')
        psi0[14] = 1.
        cheb, crank = Propagation(sys.lat), Propagation(sys.lat)
        cheb.get_propagation(sys.ham, psi0, steps=50, dz=0.01, method='chebyshev')
        crank.get_propagation(sys.ham, psi0, steps=50, dz=0.01)
        self.assertLess(np.abs(cheb.prop - crank.prop).max(), 1e-4)
        normed = Propagation(sys.lat)
        normed.get_propagation(sys.ham, psi0, steps=50, dz=0.01, norm=True, method='chebyshev')
        self.assertTrue(np.allclose(normed.prop, cheb.prop))
        self.assertRaises(ValueError, cheb.get_propagation, sys.ham, psi0, 5, 0.1, False, 'euler')

    def test_checks(self):
        sys = disordered_square(3)
        psi0 = np.ones(9, 'c16')
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0[:4], [1.])
        self.assertRaises(TypeError, kpm.time_evolution, sys.ham, list(psi0), [1.])
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0, [2., 1.])
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0, [])
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0, [np.inf])
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0, [1.], None, 0.)
        sys.set_onsite_def({0: 1j})
        sys.get_ham()
        self.assertRaises(ValueError, kpm.time_evolution, sys.ham, psi0, [1.])


class TestSpectralFunction(unittest.TestCase):

    def test_matches_unfolding(self):
        # a disordered 6 x 6 supercell of graphene at Gamma is the 6 x 6
        # torus: on its k-mesh, A(k, E) is the unfolded spectrum broadened
        # by the same Chebyshev series
        gra = graphene()
        n = 6
        sc = moire.supercell(gra, [[n, 0], [0, n]])
        sc.onsite = np.random.default_rng(1).uniform(-0.5, 0.5, sc.norb)
        ham = sparse.csr_matrix(sc._bloch_ham(np.zeros((1, 2)))[0])
        pos = sc.cells.repeat(2, axis=0)[:, :2] + np.tile(gra.orbital_positions()[:, :2], (n * n, 1))
        k = np.array([[0., 0.], [1 / 3, 1 / 3], [0.5, 0.], [1 / 3, 1 / 6]]) @ reciprocal(gra)
        # an even and an odd number of moments (the moments come in pairs)
        for tags, m in ((np.tile([0, 1], n * n), 96), (np.tile(['a', 'b'], n * n), 95)):
            e_grid, spec = kpm.spectral_function(ham, pos, k, tags, m)
            en, weights = moire.unfold(sc, k)
            bounds = kpm.spectral_bounds(ham)
            exact = np.array([weights[i] @ np.array([kpm.dos_from_levels([e], m, bounds, e_grid)
                                                                for e in en[i]]) for i in range(len(k))])
            self.assertTrue(np.allclose(spec, exact, atol=1e-10))
        self.assertTrue(np.allclose(trapezoid(spec, e_grid, axis=1), 2., atol=1e-3))

    def test_chain(self):
        # one orbital per cell, 1D k: peaks at E = 2 cos k
        n = 60
        ham = sparse.diags([np.ones(n - 1), np.ones(n - 1), [1.], [1.]], [-1, 1, n - 1, 1 - n], format='csr')
        k = 2 * np.pi * np.array([5, 12]) / n
        e_grid, spec = kpm.spectral_function(ham, np.arange(n), k, n_moments=256)
        self.assertTrue(np.allclose(e_grid[np.argmax(spec, axis=1)], 2 * np.cos(k), atol=0.02))
        self.assertRaises(ValueError, kpm.spectral_function, ham, np.arange(n), np.zeros((2, 2)))
        self.assertRaises(ValueError, kpm.spectral_function, ham, np.arange(3), k)
        self.assertRaises(ValueError, kpm.spectral_function, ham, np.arange(n), k, [0, 1])


class TestOpticalConductivity(unittest.TestCase):

    def test_exact_trace_identity(self):
        # with the exact trace, the Chebyshev-broadened Kubo-Greenwood
        # formula from the eigenstates: pi/(Omega w) int [f(E) - f(E+w)]
        # sum_ab |v_ab|^2 delta_K(E - E_a) delta_K(E + w - E_b)
        gra = graphene()
        n, m = 6, 64
        ham = gra.finite_ham(n, periodic=True)
        ham = ham + np.diag(np.random.default_rng(0).uniform(-0.5, 0.5, len(ham)))
        vx, _ = gra.finite_velocity(n, periodic=True)
        en, vec = LA.eigh(ham)
        v2 = np.abs(vec.conj().T @ vx @ vec) ** 2
        lo, hi = kpm.spectral_bounds(ham)
        a, b = (hi - lo) / 1.98, (hi + lo) / 2

        def deltas(e):
            tm = np.cos(np.arange(m)[:, None] * np.arccos((en - b) / a)[None, :])
            return kpm._coefficients((e - b) / a, m, 'jackson', a).T @ tm

        def fermi(e, temp):
            return 1. / (np.exp(e / temp) + 1.)

        for temp in (0., 0.1):
            w = np.array([0.4, 1.3, 2.9])
            sigma = kpm.optical_conductivity(sparse.csr_matrix(ham), vx, w, temperature=temp,
                                                     n_moments=m, n_random=None, area=float(n * n))
            for wi, si in zip(w, sigma):
                if temp == 0:
                    e = np.linspace(max(b - 0.995 * a, -wi), min(0., b + 0.995 * a - wi), 20001)
                    occ = np.ones_like(e)
                else:
                    e = np.linspace(b - 0.995 * a, b + 0.995 * a - wi, 20001)
                    occ = fermi(e, temp) - fermi(e + wi, temp)
                joint = np.einsum('ea,ab,eb->e', deltas(e), v2, deltas(e + wi))
                exact = 2 * np.pi ** 2 / (n * n * wi) * trapezoid(occ * joint, e)
                self.assertLess(abs(si / exact - 1.), 1e-3)
        # no transition above the bandwidth
        self.assertEqual(kpm.optical_conductivity(sparse.csr_matrix(ham), vx, 20., n_moments=m,
                                                          n_random=None)[0], 0.)

    def test_universal_absorption(self):
        # clean graphene torus of 45,000 sites: pi/4 e^2/h for kernel width << w << t,
        # and the Brillouin-zone Kubo formula of tbkit.optics
        gra = graphene()
        n = 150
        ham = gra.finite_ham(n, periodic=True, sparse=True)
        vx, _ = gra.finite_velocity(n, periodic=True, sparse=True)
        w = np.array([0.3, 0.5, 1., 1.5, 2.5])
        sigma = kpm.optical_conductivity(ham, vx, w, n_moments=192, n_random=16, seed=0,
                                                 area=n * n * optics.cell_area(gra))
        self.assertLess(abs(sigma[:2].mean() / (np.pi / 4) - 1.), 0.03)
        bz = optics.optical_conductivity(gra, w, eta=0.04, nk=400).real
        self.assertTrue(np.allclose(sigma, bz, rtol=0.08))

    def test_hall_and_reactive_parts(self):
        # Haldane torus (C = 1) with the exact trace: below the gap the
        # Hall component Re sigma_yx -> C and the reactive Im sigma_xx < 0,
        # both the Brillouin-zone Kubo formula of tbkit.optics on the same
        # k-mesh (insensitive there to the broadening: Lorentzian or kernel)
        hal = haldane(M=0.3)
        n = 12
        ham = hal.finite_ham(n, periodic=True, sparse=True)
        vx, vy = hal.finite_velocity(n, periodic=True, sparse=True)
        area = n * n * optics.cell_area(hal)
        w = np.array([0.1, 0.4, 0.8])
        for temp in (0., 0.05):
            yx = kpm.optical_conductivity(ham, vy, w, temperature=temp, n_moments=256, n_random=None,
                                          area=area, vel_b=vx, part='complex')
            xx = kpm.optical_conductivity(ham, vx, w, temperature=temp, n_moments=256, n_random=None,
                                          area=area, part='imag')
            bz_yx = optics.optical_conductivity(hal, w, temperature=temp, eta=0.01, nk=n, component='yx')
            bz_xx = optics.optical_conductivity(hal, w, temperature=temp, eta=0.01, nk=n).imag
            self.assertTrue(np.allclose(yx.real, bz_yx.real, atol=0.01))
            self.assertTrue(np.allclose(np.abs(yx.imag), 0., atol=1e-3))
            self.assertTrue(np.allclose(xx, bz_xx, rtol=0.02, atol=0.))  # the kernel broadening, ~1%
            self.assertTrue(np.all(xx < 0))
        self.assertLess(abs(yx[0].real - hal.chern_number([0])), 0.01)
        # the real part alone, with or without the principal value
        self.assertTrue(np.allclose(
            kpm.optical_conductivity(ham, vy, w, temperature=temp, n_moments=256, n_random=None,
                                     area=area, vel_b=vx), yx.real))
        xx_c = kpm.optical_conductivity(ham, vx, [0.4, 30.], n_moments=64, n_random=None, part='complex')
        self.assertTrue(np.allclose(
            xx_c.real, kpm.optical_conductivity(ham, vx, [0.4, 30.], n_moments=64, n_random=None)))
        # above every transition: no absorption, an inductive (positive) Im
        self.assertEqual(xx_c[1].real, 0.)
        self.assertGreater(xx_c[1].imag, 0.)

    def test_checks(self):
        gra = graphene()
        ham = gra.finite_ham(3, periodic=True, sparse=True)
        vx, _ = gra.finite_velocity(3, periodic=True, sparse=True)
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., vel_b=vx[:4, :4])
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., vel_b=1j * vx)
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., part='abs')
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx[:4, :4], 1.)
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, 1j * vx, 1.)
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, [0., 1.])
        self.assertRaises(TypeError, kpm.optical_conductivity, ham, vx, 'a')
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., 10.)
        self.assertRaises(TypeError, kpm.optical_conductivity, ham, vx, 1., 'a')
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., 0., -1.)
        self.assertRaises(ValueError, kpm.optical_conductivity, ham, vx, 1., 0., 0., 8, None,
                                'jackson', None, None, -1.)


def velocity_gauge_sum(ham, derivatives, component, w1, w2, eta, e_fermi=0., area=None):
    r'''
    sigma^abc(w1, w2) as the sum over eigenstates of the density matrix to
    second order in the vector potential (velocity gauge, charge -e), before
    the occupations are moved onto single states as in
    kpm.nonlinear_optical_conductivity: rho_1 = [h^c, f] / (w2 + i eta - E_nm),
    rho_2 = ([h^b, rho_1] + [h^bc, f] / 2) / (w3 + 2 i eta - E_nm), and
    j^a = -Tr[rho_2 h^a + rho_1 h^ab + f h^abc / 2] / area.
    '''
    en, vec = LA.eigh(ham)
    f = (en < e_fermi).astype(float)
    h = {k: vec.conj().T @ v @ vec for k, v in derivatives.items()}
    fmn = f[None, :] - f[:, None]  # f_m - f_n at [n, m]
    enm = en[:, None] - en[None, :]

    def key(*letters):
        return ''.join(sorted(letters))

    def kernel(a, b, c, o1, o2):
        rho1 = h[c] * fmn / (o2 + 1j * eta - enm)
        rho2 = (h[b] @ rho1 - rho1 @ h[b] + h[key(b, c)] * fmn / 2) / (o1 + o2 + 2j * eta - enm)
        return (np.sum(rho2 * h[a].T) + np.sum(rho1 * h[key(a, b)].T)
                + np.sum(f * np.diag(h[key(a, b, c)]).real) / 2)

    a, b, c = component
    if area is None:
        area = len(ham)
    # -1/area for the current, A_b A_c = -E_b E_c/(w1 w2), symmetrized in (b, w1) <-> (c, w2)
    return (kernel(a, b, c, w1, w2) + kernel(a, c, b, w2, w1)) / (2 * area * w1 * w2)


class TestNonlinearOpticalConductivity(unittest.TestCase):

    def setUp(self):
        self.hbn = gapped_graphene(mass=0.4)
        self.ham = self.hbn.finite_ham(3, periodic=True, sparse=True)
        self.w1, self.w2 = np.array([1.5, 1., 2.2]), np.array([-1.5, 1., 0.7])

    def test_sum_over_states(self):
        # the Chebyshev series tends to the sum over eigenstates with
        # Lorentzian broadening, with an error ~ (pi a / M eta)^2 (0.17 here):
        # shift current (w, -w), second harmonic (w, w), sum frequency
        der = self.hbn.finite_derivatives(3, 'yyy', periodic=True, sparse=True)
        dense = {k: v.toarray() for k, v in der.items()}
        exact = np.array([velocity_gauge_sum(self.ham.toarray(), dense, 'yyy', w1, w2, 0.5)
                                for w1, w2 in zip(self.w1, self.w2)])
        sigma = kpm.nonlinear_optical_conductivity(self.ham, der, self.w1, self.w2, 'yyy', eta=0.5,
                                                   n_moments=128, n_random=None)
        self.assertTrue(np.allclose(sigma / exact, 1, rtol=1e-6, atol=0.06))
        self.assertGreater(abs(exact[1].imag), 0.05)
        # a dense matrix, at a low temperature in the gap: the same
        warm = kpm.nonlinear_optical_conductivity(self.ham.toarray(), dense, 1.5, -1.5, 'yyy', eta=0.5,
                                                  temperature=0.02, n_moments=128, n_random=None)
        self.assertLess(abs(warm[0] / sigma[0] - 1), 1e-3)

    def test_symmetries(self):
        # gapped graphene (C3v, mirror x -> -x): sigma^yxx = sigma^xxy = sigma^xyx = -sigma^yyy,
        # sigma^xxx = 0, for every pair of frequencies
        sig = {}
        for comp in ('yyy', 'yxx', 'xxy', 'xyx', 'xxx'):
            der = self.hbn.finite_derivatives(3, comp, periodic=True, sparse=True)
            sig[comp] = kpm.nonlinear_optical_conductivity(self.ham, der, self.w1, self.w2, comp, eta=0.5,
                                                           n_moments=48, n_random=None)
        self.assertGreater(np.abs(sig['yyy']).min(), 1e-3)
        for comp in ('yxx', 'xxy', 'xyx'):
            self.assertTrue(np.allclose(sig[comp], -sig['yyy'], atol=1e-10))
        self.assertTrue(np.allclose(sig['xxx'], 0., atol=1e-10))
        # inversion symmetry (gapless graphene): no second-order response
        gra = gapped_graphene()
        der = gra.finite_derivatives(3, 'yyy', periodic=True, sparse=True)
        zero = kpm.nonlinear_optical_conductivity(gra.finite_ham(3, periodic=True, sparse=True), der,
                                                  self.w1, self.w2, 'yyy', eta=0.5, n_moments=48, n_random=None)
        self.assertTrue(np.allclose(zero, 0., atol=1e-10))

    def test_length_gauge(self):
        # in the tight-binding basis the velocity gauge is exact: as eta -> 0,
        # sigma^xxx(w, -w) is the length-gauge shift conductivity of
        # optics.shift_current (validated against Rice-Mele's closed form in
        # test_optics), per unit cell, with its sign
        rm = rice_mele(1., 0.4, 0.3)
        n = 400
        ham = rm.finite_ham((n, 1), periodic=True)
        der = rm.finite_derivatives((n, 1), 'xxx', periodic=True)
        for eta, tol in ((0.04, 0.035), (0.02, 0.015)):
            sigma = velocity_gauge_sum(ham, der, 'xxx', 1.5, -1.5, eta, area=n)
            shift = optics.shift_current(rm, 1.5, eta=eta, nk=(20000, 1))
            self.assertLess(abs(sigma.real / shift - 1), tol)
            self.assertLess(abs(sigma.imag), 1e-12)

    def test_random_trace(self):
        hbn = self.hbn
        ham = hbn.finite_ham(8, periodic=True, sparse=True)
        der = hbn.finite_derivatives(8, 'yyy', periodic=True, sparse=True)
        args = (ham, der, self.w1[1:], self.w2[1:], 'yyy')
        exact = kpm.nonlinear_optical_conductivity(*args, eta=0.5, n_moments=48, n_random=None)
        # the random trace is noisy, about 20% for R N ~ 10^4 (R vectors, N
        # orbitals), falling as 1/sqrt(R N): here R N = 41,000
        noisy = kpm.nonlinear_optical_conductivity(*args, eta=0.5, n_moments=48, n_random=320, seed=0)
        self.assertTrue(np.allclose(noisy / exact, 1, rtol=1e-6, atol=0.15))
        cell = abs(np.linalg.det(np.array(hbn.lat.prim_vec)))
        per_area = kpm.nonlinear_optical_conductivity(*args, eta=0.5, n_moments=48, n_random=None,
                                                      area=64 * cell, kernel='lorentz')
        self.assertEqual(per_area.shape, (2,))

    def test_probing(self):
        # the vectors resolve the identity between near orbitals: less noise
        # than independent ones, none once there is one colour per orbital
        ham = self.hbn.finite_ham(8, periodic=True, sparse=True)
        der = self.hbn.finite_derivatives(8, 'yyy', periodic=True, sparse=True)

        def sigma(**kwargs):
            return kpm.nonlinear_optical_conductivity(ham, der, self.w1[1:], self.w2[1:], 'yyy', eta=0.5,
                                                      n_moments=32, **kwargs)
        exact = sigma(n_random=None)
        self.assertTrue(np.allclose(sigma(n_random=128, seed=1), exact, atol=1e-10))
        rms = [np.sqrt(np.mean([np.abs(sigma(n_random=48, seed=s, probing=p) / exact - 1) ** 2 for s in range(8)]))
               for p in (True, False)]
        self.assertLess(rms[0], 0.7 * rms[1])

    def test_colours(self):
        # a ring of 12: with 4 colours, equal ones are more than 2 bonds apart
        ring = np.roll(np.eye(12), 1, axis=0)
        ring = sparse.csr_matrix(ring + ring.T)
        colours = kpm._distant_colours(ring, 4)
        for d in (1, 2):
            self.assertTrue(np.all(colours != np.roll(colours, d)))
        # two orbitals out of reach of each other may share a colour
        self.assertTrue(np.array_equal(kpm._distant_colours(sparse.csr_matrix((2, 2)), 1), [0, 0]))

    def test_finite_derivatives(self):
        hal = haldane(M=0.3)
        der = hal.finite_derivatives(3, 'xyy')
        self.assertEqual(list(der), ['x', 'y', 'xy', 'yy', 'xyy'])
        # open sample: each derivative is i[., r_alpha] of the previous one
        ham = hal.finite_ham(3)
        tau = hal.orbital_positions()
        cells = np.array([(n1, n2) for n2 in range(3) for n1 in range(3)])
        r = np.repeat(cells @ np.array(hal.lat.prim_vec), 2, axis=0) + np.tile(tau, (9, 1))
        x, y = np.diag(r[:, 0]), np.diag(r[:, 1])
        self.assertTrue(np.allclose(der['x'], 1j * (ham @ x - x @ ham)))
        self.assertTrue(np.allclose(der['xy'], 1j * (der['x'] @ y - y @ der['x'])))
        self.assertTrue(np.allclose(der['yy'], 1j * (der['y'] @ y - y @ der['y'])))
        self.assertTrue(np.allclose(der['xyy'], 1j * (der['xy'] @ y - y @ der['xy'])))
        # on a torus too, as finite_velocity, sparse or dense
        tor = hal.finite_derivatives(4, 'xx', periodic=True, sparse=True)
        self.assertTrue(np.allclose(tor['x'].toarray(), hal.finite_velocity(4, periodic=True)[0]))
        self.assertTrue(np.allclose(tor['xx'].toarray(), hal.finite_derivatives(4, 'xx', True)['xx']))
        self.assertRaises(ValueError, hal.finite_derivatives, 3, 'xz')
        self.assertRaises(ValueError, hal.finite_derivatives, 3, '')
        self.assertRaises(TypeError, hal.finite_derivatives, 3, 1)
        self.assertRaises(TypeError, hal.finite_derivatives, 3, 'x', 1)

    def test_checks(self):
        der = self.hbn.finite_derivatives(3, 'yyy', periodic=True, sparse=True)
        f = kpm.nonlinear_optical_conductivity
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yy')
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyw')
        self.assertRaises(TypeError, f, self.ham, der, 1., 1., 3)
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'xyy')
        self.assertRaises(TypeError, f, self.ham, list(der.values()), 1., 1., 'yyy')
        self.assertRaises(ValueError, f, self.ham, dict(der, y=der['y'][:4, :4]), 1., 1., 'yyy')
        self.assertRaises(ValueError, f, self.ham, dict(der, y=1j * der['y']), 1., 1., 'yyy')
        self.assertRaises(ValueError, f, self.ham, der, 0., 1., 'yyy')
        self.assertRaises(ValueError, f, self.ham, der, 1., [1., 0.], 'yyy')
        self.assertRaises(TypeError, f, self.ham, der, 'a', 1., 'yyy')
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyy', 10.)
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyy', 0., -1.)
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyy', 0., 0., 0.)
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyy', area=-1.)
        self.assertRaises(TypeError, f, self.ham, der, 1., 1., 'yyy', probing=1)
        self.assertRaises(ValueError, f, self.ham, der, 1., 1., 'yyy', n_random=0)


if __name__ == '__main__':
    unittest.main()
