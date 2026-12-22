'''
Tests of tbkit.models: each named model gives, in each phase, the
invariant its gallery example asserts.
'''
import unittest

import numpy as np

import tbkit.error_handling as eh
from tbkit import models
from tbkit.bdg import majorana_number
from tbkit.higher_order import bbh_model
from tbkit.bridges import finite_model, finite_system
from tbkit.kspace import PAULI, reciprocal_vectors
from tbkit.topology import find_weyl_points

INVERSION = np.kron(np.diag([1., -1.]), np.eye(2))  # s even, p odd (with spin)


def valleys(ks):
    b1, b2 = (np.array(v) for v in reciprocal_vectors(ks.lat.prim_vec))
    return (b1 - b2) / 3, (b2 - b1) / 3


class TestOneDimension(unittest.TestCase):
    def test_ssh(self):
        for v, w, zak in [(0.5, 1., np.pi), (1., 0.5, 0.)]:
            ks = models.ssh(v, w)
            self.assertLess(abs(abs(ks.berry_phase(0, positions=False)) - zak), 1e-10)
            gap = np.min(np.diff(ks.mesh_bands(200), axis=1))
            self.assertLess(abs(gap - 2 * abs(v - w)), 1e-10)

    def test_rice_mele(self):
        ks = models.rice_mele(t=1., delta=0.2, Delta=0.3)
        self.assertTrue(np.allclose(np.linalg.eigvalsh(ks.get_ham([np.pi])),
                                    [-np.hypot(0.3, 0.4), np.hypot(0.3, 0.4)]))
        self.assertTrue(np.allclose(models.rice_mele(1., 0.2).get_ham([0.7]),
                                    models.ssh(1.2, 0.8).get_ham([0.7])))

    def test_pump(self):
        self.assertLess(abs(abs(models.rice_mele_pump().chern_number([0], nk=40)) - 1.), 1e-6)
        self.assertLess(abs(models.rice_mele_pump(offset=1.2).chern_number([0], nk=40)), 1e-6)

    def test_kitaev_chain(self):
        for mu, number in [(0., -1), (1.5, -1), (-1.5, -1), (2.5, 1), (-3., 1)]:
            self.assertEqual(majorana_number(models.kitaev_chain(t=1., delta=0.6, mu=mu)), number)
        k, t, delta, mu = 0.7, 1., 0.6, 0.5
        e = np.sqrt((2 * t * np.cos(k) - mu) ** 2 + 4 * delta ** 2 * np.sin(k) ** 2)
        self.assertTrue(np.allclose(np.linalg.eigvalsh(models.kitaev_chain(t, delta, mu).get_ham([k])),
                                    [-e, e]))


class TestTwoDimensions(unittest.TestCase):
    def test_haldane(self):
        m_c = 3 * np.sqrt(3) * 0.1
        for phi, M, chern in [(np.pi / 2, 0., 1), (-np.pi / 2, 0., -1), (np.pi / 2, 1.2 * m_c, 0),
                              (np.pi / 2, -0.8 * m_c, 1), (np.pi / 3, 0.2, 1)]:
            ks = models.haldane(t2=0.1, phi=phi, M=M)
            self.assertLess(abs(ks.chern_number([0], nk=30) - chern), 1e-6)
        ks = models.haldane(t2=0.2, M=0.3)
        K, Kp = valleys(ks)
        for k, gap in [(K, 2 * abs(0.3 + 3 * np.sqrt(3) * 0.2)), (Kp, 2 * abs(0.3 - 3 * np.sqrt(3) * 0.2))]:
            self.assertLess(abs(np.ptp(np.linalg.eigvalsh(ks.get_ham(k))) - gap), 1e-10)

    def test_qi_wu_zhang(self):
        for m, chern in [(-3., 0), (-1., 1), (1., -1), (3., 0)]:
            self.assertLess(abs(models.qi_wu_zhang(m).chern_number([0], nk=30) - chern), 1e-6)
        k = np.array([0.3, -1.1])
        h = (np.sin(k[0]) * PAULI['x'] + np.sin(k[1]) * PAULI['y']
             + (0.5 + np.cos(k).sum()) * PAULI['z'])
        self.assertTrue(np.allclose(models.qi_wu_zhang(0.5).get_ham(k), h))

    def test_kane_mele(self):
        m_c = 3 * np.sqrt(3) * 0.06
        for lambda_v, nu in [(0., 1), (0.5 * m_c, 1), (1.5 * m_c, 0)]:
            self.assertEqual(models.kane_mele(lambda_v=lambda_v).z2_invariant([0, 1], nk=40, nk_perp=31), nu)
        rashba = models.kane_mele(lambda_v=0.1, lambda_r=0.05)
        self.assertEqual(rashba.z2_invariant([0, 1], nk=40, nk_perp=31), 1)
        self.assertLess(abs(rashba.chern_number([0, 1], nk=20)), 1e-6)
        self.assertGreater(np.abs(rashba.get_ham((0.3, 0.2)) - models.kane_mele(lambda_v=0.1).get_ham((0.3, 0.2))).max(), 0.01)

    def test_bhz(self):
        for M in (-1., 1., 3., 5., 7., 9.):
            nu = int(0 < M < 4 or 4 < M < 8)
            ks = models.bhz(M=M)
            self.assertEqual(ks.parity_z2(INVERSION, [0, 1]), nu)
            self.assertEqual(ks.z2_invariant([0, 1], nk=40, nk_perp=31), nu)
        # epsilon(k) shifts both orbitals equally: the invariant is unchanged
        self.assertEqual(models.bhz(M=1., C=0.3, D=0.5).z2_invariant([0, 1], nk=40, nk_perp=31), 1)
        k, A, B, C, D, M = np.array([0.4, -0.9]), 0.7, 1.2, 0.3, 0.2, 1.5
        s = 2 - np.cos(k).sum()
        dz, eps = M - 2 * B * s, C - 2 * D * s
        up = eps * np.eye(2) + A * np.sin(k[0]) * PAULI['x'] + A * np.sin(k[1]) * PAULI['y'] + dz * PAULI['z']
        down = eps * np.eye(2) - A * np.sin(k[0]) * PAULI['x'] + A * np.sin(k[1]) * PAULI['y'] + dz * PAULI['z']
        h = models.bhz(A, B, C, D, M).get_ham(k)  # (s up, s down, p up, p down)
        self.assertTrue(np.allclose(h[np.ix_([0, 2], [0, 2])], up))
        self.assertTrue(np.allclose(h[np.ix_([1, 3], [1, 3])], down))
        self.assertTrue(np.allclose(h[np.ix_([0, 2], [1, 3])], 0.))

    def test_tmd_three_band(self):
        # Liu et al., PRB 88, 085433 (2013), Eq. (4)-(11)
        p = models.TMD_PARAMETERS['MoS2']
        ks = models.tmd_three_band()
        a = p['a']
        r3 = np.sqrt(3)
        for k in (np.array([0.31, -0.57]), np.array([-0.9, 0.2])):
            al, be = k[0] * a / 2, r3 * k[1] * a / 2
            c, s = np.cos, np.sin
            h0 = 2 * p['t0'] * (c(2 * al) + 2 * c(al) * c(be)) + p['eps1']
            h1 = -2 * r3 * p['t2'] * s(al) * s(be) + 2j * p['t1'] * (s(2 * al) + s(al) * c(be))
            h2 = 2 * p['t2'] * (c(2 * al) - c(al) * c(be)) + 2j * r3 * p['t1'] * c(al) * s(be)
            h11 = 2 * p['t11'] * c(2 * al) + (p['t11'] + 3 * p['t22']) * c(al) * c(be) + p['eps2']
            h22 = 2 * p['t22'] * c(2 * al) + (3 * p['t11'] + p['t22']) * c(al) * c(be) + p['eps2']
            h12 = r3 * (p['t22'] - p['t11']) * s(al) * s(be) + 4j * p['t12'] * s(al) * (c(al) - c(be))
            h = np.array([[h0, h1, h2], [np.conj(h1), h11, h12], [np.conj(h2), np.conj(h12), h22]])
            self.assertTrue(np.allclose(ks.get_ham(k), h, atol=1e-12))
        K, Kp = valleys(ks)
        en = np.linalg.eigvalsh(ks.get_ham(K))
        self.assertLess(abs(en[1] - (p['eps1'] - 3 * p['t0'])), 1e-10)  # pure d_z2
        self.assertLess(abs(en[1] - en[0] - 1.663), 1e-3)
        self.assertLess(abs(np.min(np.diff(ks.mesh_bands(60), axis=1)[:, 0]) - (en[1] - en[0])), 1e-10)
        self.assertLess(abs(ks.chern_number([0], nk=30)), 1e-6)
        # valley Hall: the curvature peaks at K (fractions (1/3, -1/3), mesh
        # point (10, 20)) and K' (20, 10), with opposite signs. The plaquettes
        # (9, 19) / (19, 9) on the other side of each valley tie to rounding,
        # so compare values rather than argmin/argmax indices.
        curv = ks.berry_curvature([0], nk=30)
        self.assertLess(abs(curv[10, 20] - curv.min()), 1e-12)
        self.assertLess(abs(curv[20, 10] - curv.max()), 1e-12)
        self.assertLess(curv[10, 20], 0.)
        self.assertLess(abs(curv[10, 20] + curv[20, 10]), 1e-12)
        # spin-orbit: valence band split by 2 lam at K, spin-valley locked
        for q in models.TMD_PARAMETERS.values():
            spinful = models.tmd_three_band(**q, spin=True)
            sz = spinful.spin_operator('z')
            for k, sign in [(K * p['a'] / q['a'], -1), (Kp * p['a'] / q['a'], 1)]:
                e, v = np.linalg.eigh(spinful.get_ham(k))
                self.assertLess(abs(e[1] - e[0] - 2 * q['lam']), 1e-10)
                self.assertLess(abs(np.vdot(v[:, 1], sz @ v[:, 1]).real - sign), 1e-10)
        self.assertEqual(models.tmd_three_band(spin=True).z2_invariant([0, 1], nk=30, nk_perp=21), 0)

    def test_tmd_third_neighbours(self):
        # Eq. (13)-(22) of the same paper
        self.assertEqual(set(models.TMD_PARAMETERS_TNN), set(models.TMD_PARAMETERS))
        c, s, q = np.cos, np.sin, np.sqrt(3)
        for name, p in models.TMD_PARAMETERS_TNN.items():
            ks = models.tmd_three_band(**p)
            t0, t1, t2, t11, t12, t22 = (p[n] for n in ('t0', 't1', 't2', 't11', 't12', 't22'))
            r0, r1, r2, r11, r12 = (p[n] for n in ('r0', 'r1', 'r2', 'r11', 'r12'))
            u0, u1, u2, u11, u12, u22 = (p[n] for n in ('u0', 'u1', 'u2', 'u11', 'u12', 'u22'))
            for k in (np.array([0.31, -0.57]), np.array([-0.9, 0.2])):
                x, y = k[0] * p['a'] / 2, q * k[1] * p['a'] / 2
                h0 = p['eps1'] + 2 * t0 * (2 * c(x) * c(y) + c(2 * x)) \
                    + 2 * r0 * (2 * c(3 * x) * c(y) + c(2 * y)) + 2 * u0 * (2 * c(2 * x) * c(2 * y) + c(4 * x))
                h1 = -2 * q * t2 * s(x) * s(y) + 2 * (r1 + r2) * s(3 * x) * s(y) - 2 * q * u2 * s(2 * x) * s(2 * y) \
                    + 1j * (2 * t1 * s(x) * (2 * c(x) + c(y)) + 2 * (r1 - r2) * s(3 * x) * c(y)
                            + 2 * u1 * s(2 * x) * (2 * c(2 * x) + c(2 * y)))
                h2 = 2 * t2 * (c(2 * x) - c(x) * c(y)) - 2 / q * (r1 + r2) * (c(3 * x) * c(y) - c(2 * y)) \
                    + 2 * u2 * (c(4 * x) - c(2 * x) * c(2 * y)) \
                    + 1j * (2 * q * t1 * c(x) * s(y) + 2 / q * s(y) * (r1 - r2) * (c(3 * x) + 2 * c(y))
                            + 2 * q * u1 * c(2 * x) * s(2 * y))
                h11 = p['eps2'] + (t11 + 3 * t22) * c(x) * c(y) + 2 * t11 * c(2 * x) + 4 * r11 * c(3 * x) * c(y) \
                    + 2 * (r11 + q * r12) * c(2 * y) + (u11 + 3 * u22) * c(2 * x) * c(2 * y) + 2 * u11 * c(4 * x)
                h12 = q * (t22 - t11) * s(x) * s(y) + 4 * r12 * s(3 * x) * s(y) \
                    + q * (u22 - u11) * s(2 * x) * s(2 * y) \
                    + 4j * (t12 * s(x) * (c(x) - c(y)) + u12 * s(2 * x) * (c(2 * x) - c(2 * y)))
                h22 = p['eps2'] + (3 * t11 + t22) * c(x) * c(y) + 2 * t22 * c(2 * x) \
                    + 2 * r11 * (2 * c(3 * x) * c(y) + c(2 * y)) + 2 / q * r12 * (4 * c(3 * x) * c(y) - c(2 * y)) \
                    + (3 * u11 + u22) * c(2 * x) * c(2 * y) + 2 * u22 * c(4 * x)
                h = np.array([[h0, h1, h2], [np.conj(h1), h11, h12], [np.conj(h2), np.conj(h12), h22]])
                self.assertTrue(np.allclose(ks.get_ham(k), h, atol=1e-12))
            # both fits give the same band edges at K
            near = models.tmd_three_band(**models.TMD_PARAMETERS[name])
            K = np.array([4 * np.pi / 3 / p['a'], 0.])
            self.assertLess(np.abs(np.linalg.eigvalsh(ks.get_ham(K)) - np.linalg.eigvalsh(near.get_ham(K))).max(),
                            7e-3)

    def test_flat_bands(self):
        bands = models.kagome(t=0.7).mesh_bands(12).reshape(-1, 3)
        self.assertTrue(np.allclose(bands[:, 0], -1.4))
        ks = models.kagome(phi=0.2)
        self.assertEqual([round(ks.chern_number([b], nk=20)) for b in range(3)], [-1, 0, 1])
        k = np.random.default_rng(0).uniform(-2., 2., (9, 2))
        root = np.sqrt(0.0625 + 4 * (np.cos(k) ** 2).sum(axis=1))
        self.assertTrue(np.allclose(models.lieb(delta=0.5).get_bands(k),
                                    np.stack([0.25 - root, 0 * root, 0.25 + root], axis=1)))

    def test_ssh_2d_and_bbh(self):
        k = np.random.default_rng(0).uniform(-2., 2., (9, 2))
        ax, ay = np.abs(0.5 + np.exp(1j * k)).T
        en = np.sort(np.stack([ax + ay, ax - ay, ay - ax, -ax - ay], axis=1), axis=1)
        self.assertTrue(np.allclose(models.ssh_2d().get_bands(k), en))
        for v, phase in ((0.5, np.pi), (1.5, 0.)):
            for direction in (0, 1):
                # the centres are measured from the middle of the cell, at (1/4, 1/4)
                zak = models.ssh_2d(v).berry_phase(0, direction=direction, k_perp=0.2) - np.pi / 2
                self.assertLess(abs(np.exp(1j * zak) - np.exp(1j * phase)), 1e-8)
        self.assertTrue(np.allclose(models.bbh(0.3).get_bands(k), bbh_model(0.3).get_bands(k)))

    def test_graphene(self):
        ks = models.graphene()
        K = np.array([[4 * np.pi / 3 / 2.46, 0.]])
        self.assertLess(np.abs(ks.get_bands(K)).max(), 1e-10)
        low, high = ks.get_bands(np.zeros((1, 2)))[0]
        self.assertLess(abs(low - (-0.36 - 6 * 0.12 - 3 * 2.78 - 3 * 0.068) / (1 + 0.006 + 3 * 0.109)), 1e-10)
        self.assertGreater(high, -low)
        plain = models.graphene(0., -2.7, 0., 0., 0., 0., 0.)
        self.assertTrue(np.allclose(plain.get_bands(np.zeros((1, 2))), [[-8.1, 8.1]]))

    def test_finite_system(self):
        # one definition for both pipelines
        hal = models.haldane(M=0.1)
        system = finite_system(hal, (6, 6), periodic=True)
        system.get_ham()
        self.assertTrue(np.allclose(np.linalg.eigvalsh(system.ham.toarray()), np.sort(hal.mesh_bands(6).ravel())))
        ham, pos, tags = finite_model(models.kane_mele(), (4, 4))
        self.assertEqual(ham.shape, (64, 64))


class TestThreeDimensions(unittest.TestCase):
    def test_topological_insulator_3d(self):
        phases = {-2.: (0, 0, 0, 0), 2.: (1, 0, 0, 0), 6.: (0, 1, 1, 1), 10.: (1, 1, 1, 1), 14.: (0, 0, 0, 0)}
        for M, indices in phases.items():
            ks = models.topological_insulator_3d(M)
            self.assertEqual(ks.parity_z2(INVERSION, [0, 1]), indices[0])
            self.assertEqual(ks.z2_indices_3d([0, 1], nk=30, nk_perp=21), indices)
        # B rescales the phase boundaries
        self.assertEqual(models.topological_insulator_3d(M=3., B=0.5, A=0.8).parity_z2(INVERSION, [0, 1]), 0)

    def test_weyl_semimetal(self):
        for k0 in (np.pi / 2, 1.):
            points = find_weyl_points(models.weyl_semimetal(k0), bands=0)
            order = np.argsort(points.k[:, 2])
            self.assertTrue(np.allclose(points.k[order], [[0., 0., -k0], [0., 0., k0]], atol=1e-8))
            self.assertEqual(points.chirality[order].tolist(), [-1, 1])
        ks = models.weyl_semimetal()
        self.assertLess(abs(ks.chern_number([0], nk=20, k_fixed=0.) + 1.), 1e-6)
        self.assertLess(abs(ks.chern_number([0], nk=20, k_fixed=0.4)), 1e-6)


class TestErrors(unittest.TestCase):
    def test_parameters(self):
        for fn, name in [(models.ssh, 'v'), (models.rice_mele, 'Delta'), (models.rice_mele_pump, 'offset'),
                         (models.kitaev_chain, 'mu'), (models.haldane, 'phi'), (models.kane_mele, 'lambda_r'),
                         (models.bhz, 'D'), (models.tmd_three_band, 't12'), (models.tmd_three_band, 'u22'),
                         (models.kagome, 'phi'), (models.lieb, 't'), (models.ssh_2d, 'w'), (models.bbh, 'lam'),
                         (models.graphene, 's3'),
                         (models.topological_insulator_3d, 'B')]:
            self.assertRaises(TypeError, fn, **{name: 1j})
        self.assertRaises(TypeError, models.qi_wu_zhang, 'm')
        self.assertRaises(TypeError, models.weyl_semimetal, None)
        self.assertRaises(ValueError, models.tmd_three_band, a=-1.)
        self.assertRaises(TypeError, models.tmd_three_band, spin=1)

    def test_real_numbers(self):
        eh.real_numbers({'x': 1, 'y': 2.})
        self.assertRaises(TypeError, eh.real_numbers, {'x': 1, 'y': 'b'})


if __name__ == '__main__':
    unittest.main()
