"""
Landauer transport: surface Green's functions, self-energies, transmission.
"""
import unittest

import numpy as np

import tbkit.lattices as lattices
from tbkit.kspace import KSpace, ribbon
from tbkit.lattice import Lattice
from tbkit.system import System
from tbkit.transport import Transport, lead_from_kspace, surface_green

ONE = np.ones((1, 1))
SQUARE = [{'i': 0, 'j': 0, 'R': (1, 0), 't': 1.}, {'i': 0, 'j': 0, 'R': (0, 1), 't': 1.}]


def chain_device(n=10, impurity=None):
    lat = lattices.chain()
    lat.get_lattice(n)
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.set_onsite({'a': 0.})
    if impurity is not None:
        sys.set_onsite_def(impurity)
    sys.get_ham()
    tr = Transport(sys.ham)
    tr.add_lead([[0.]], [[1.]], ONE, [0])
    tr.add_lead([[0.]], [[1.]], ONE, [n - 1])
    return tr


def ribbon_device(width, length, constriction=None):
    '''A square-lattice strip between two leads of the same width.'''
    lat = lattices.square()
    lat.get_lattice(length, width)
    if constriction is not None:
        x0, keep = constriction
        drop = [i for i in range(lat.sites)
                   if np.isclose(lat.coor['x'][i], x0, rtol=1e-6) and not keep[0] <= lat.coor['y'][i] <= keep[1]]
        lat.remove_sites(drop)
    sys = System(lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.get_ham()
    rib = ribbon(lattices.square(), SQUARE, width=width, direction=1)
    tr = Transport(sys.ham)
    for x, direction in ((0., -1), (length - 1., 1)):
        sites = [i for i in range(lat.sites) if np.isclose(lat.coor['x'][i], x, rtol=1e-6)]
        h0, v = lead_from_kspace(rib, direction)
        tr.add_lead(h0, v, np.eye(width), sites)
    return tr


class TestSurfaceGreen(unittest.TestCase):

    def test_chain(self):
        # semi-infinite chain: g = (E - i sqrt(4 - E^2)) / 2 in the band
        for e in (-1.3, 0., 0.5, 1.9):
            g = surface_green([[0.]], [[1.]], e)[0, 0]
            self.assertAlmostEqual(g, (e - 1j*np.sqrt(4 - e**2)) / 2, places=6)
        # a two-orbital lead (a dimerized chain) with a singular coupling:
        # compare with a long finite chain's end Green's function
        h0 = [[0., 1.], [1., 0.]]
        v = [[0., 0.], [0.5, 0.]]
        e, eta = 0.3, 1e-2
        n = 400
        ham = np.kron(np.eye(n), h0) + np.kron(np.eye(n, k=1), v) + np.kron(np.eye(n, k=-1), np.array(v).T)
        g_end = np.linalg.inv((e + 1j*eta) * np.eye(2*n) - ham)[:2, :2]
        self.assertTrue(np.allclose(surface_green(h0, v, e, eta), g_end, atol=1e-8))
        # outside the band: real, the root that decays
        g = surface_green([[0.]], [[1.]], 3.)[0, 0]
        self.assertAlmostEqual(g, (3 - np.sqrt(5)) / 2, places=6)

    def test_checks(self):
        self.assertRaises(RuntimeError, surface_green, [[0.]], [[1.]], 0.5, 1e-9, 1e-12, 2)
        self.assertRaises(ValueError, surface_green, [[0., 1.]], [[1.]], 0.)
        self.assertRaises(ValueError, surface_green, [[0.]], [[1., 0.], [0., 1.]], 0.)


class TestTransmission(unittest.TestCase):

    def test_perfect_chain(self):
        es = np.linspace(-1.9, 1.9, 7)
        self.assertTrue(np.allclose(chain_device().transmission(es), 1., atol=1e-6))
        self.assertTrue(np.allclose(chain_device().transmission([2.5, -3.]), 0., atol=1e-6))

    def test_impurity(self):
        # T = v^2 / (v^2 + eps^2), v = 2 sin k the velocity at E = 2 cos k
        tr = chain_device(impurity={5: 0.8})
        es = np.array([-1.5, 0.3, 1.2])
        v = 2 * np.sin(np.arccos(es / 2))
        self.assertTrue(np.allclose(tr.transmission(es), v**2 / (v**2 + 0.64), atol=1e-6))
        self.assertTrue(np.allclose(tr.transmission(es, 1, 0), tr.transmission(es, 0, 1)))

    def test_quantized_channels(self):
        # a clean strip transmits one quantum per open transverse mode
        width = 6
        es = np.linspace(-3.8, 3.8, 9)
        modes = [sum(abs(e - 2*np.cos(n*np.pi/(width+1))) < 2 for n in range(1, width+1)) for e in es]
        self.assertTrue(np.allclose(ribbon_device(width, 8).transmission(es), modes, atol=1e-6))
        # a constriction can only lower it
        qpc = ribbon_device(width, 8, constriction=(4., (2., 3.)))
        self.assertTrue(np.all(qpc.transmission(es) <= np.array(modes) + 1e-6))
        self.assertLessEqual(qpc.transmission([0.1])[0], 2. + 1e-6)

    def test_green_and_self_energy(self):
        tr = chain_device(4)
        sigma = tr.self_energy(0, 0.5)
        self.assertAlmostEqual(sigma[0, 0], surface_green([[0.]], [[1.]], 0.5)[0, 0])
        self.assertEqual(np.count_nonzero(sigma), 1)
        # the device plus leads is an infinite perfect chain: G_00 = -i / v
        g = tr.get_green(0.5)
        self.assertAlmostEqual(g[0, 0], -1j / np.sqrt(4 - 0.25), places=6)

    def test_broadened_paths_are_sparse(self):
        # with an explicit eta, the Caroli transmissions, eigenvalues and bond
        # currents come from the sparse columns of G on the lead sites: the
        # same numbers as from the dense G, without building the dense device
        tr = ribbon_device(3, 6, constriction=(3., (1., 2.)))
        tr.add_lead([[0.]], [[1.]], ONE, [5])  # a third lead, sharing a site with the second
        e, eta = 0.7, 1e-3
        t_mat = tr.transmission_matrix(e, eta)
        t_n = tr.transmission_eigenvalues(e, 0, 1, eta)
        t_e = tr.transmission([e, -0.4], 0, 2, eta)
        bonds = tr.bond_currents(e, 1, eta)
        self.assertIsNone(tr._dense)
        g = tr.get_green(e, eta)
        gam = []
        for lead in range(3):
            sig = tr.self_energy(lead, e, eta)
            gam.append(1j * (sig - sig.conj().T))
        ref = np.array([[np.trace(gam[p] @ g @ gam[q] @ g.conj().T).real if p != q else 0.
                         for q in range(3)] for p in range(3)])
        self.assertTrue(np.allclose(t_mat, ref, atol=1e-10))
        self.assertAlmostEqual(t_e[0], ref[2, 0], places=10)
        self.assertAlmostEqual(np.sum(t_n), ref[1, 0], places=10)
        a = g @ gam[1] @ g.conj().T
        h = tr.ham
        self.assertTrue(np.allclose(bonds, -2 * np.imag(h * a.T) * (h != 0) * (1 - np.eye(len(h))),
                                    atol=1e-10))

    def test_lead_from_kspace(self):
        chain = KSpace(lattices.chain())
        chain.set_hopping([{'i': 0, 'j': 0, 'R': (1,), 't': 2.}])
        chain.set_onsite({'a': 0.3})
        h0, v = lead_from_kspace(chain)
        self.assertTrue(np.allclose(h0, [[0.3]]) and np.allclose(v, [[2.]]))
        _, v_left = lead_from_kspace(chain, -1)
        self.assertTrue(np.allclose(v_left, [[2.]]))
        long = KSpace(lattices.chain())
        long.set_hopping([{'i': 0, 'j': 0, 'R': (2,), 't': 1.}])
        self.assertRaises(ValueError, lead_from_kspace, long)
        self.assertRaises(ValueError, lead_from_kspace, chain, 0)
        self.assertRaises(ValueError, lead_from_kspace, KSpace(lattices.square()))

    def test_attach_lead(self):
        # same leads as the hand-built couplings of ribbon_device
        width, length = 4, 6
        lat = lattices.square()
        lat.get_lattice(length, width)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
        sys.get_ham()
        rib = ribbon(lattices.square(), SQUARE, width=width, direction=1)
        tr = Transport(sys.ham)
        tr.attach_lead(sys, rib, -1)
        tr.attach_lead(sys, rib, 1)
        ref = ribbon_device(width, length)
        for (h0, v, tau, sites), (h0_r, v_r, tau_r, sites_r) in zip(tr.leads, ref.leads):
            order = np.argsort(sites)
            self.assertEqual(list(np.array(sites)[order]), sorted(sites_r))
            self.assertTrue(np.allclose(tau[order], tau_r[np.argsort(sites_r)]))
            self.assertTrue(np.allclose(h0, h0_r) and np.allclose(v, v_r))
        energies = np.linspace(-3.5, 3.5, 9)
        self.assertTrue(np.allclose(tr.transmission(energies), ref.transmission(energies)))
        # a narrow lead on part of a wider device, its cell shifted by a lattice
        # vector: only the matching sites of the outermost column couple
        narrow = ribbon(lattices.square(), SQUARE, width=2, direction=1)
        narrow.lat.unit_cell = [{'tag': 'a', 'r0': (-3., 1.)}, {'tag': 'a', 'r0': (-3., 2.)}]
        tr2 = Transport(sys.ham)
        tr2.attach_lead(sys, narrow, 1)
        sites = tr2.leads[0][3]
        self.assertEqual(sorted((lat.coor['x'][s], lat.coor['y'][s]) for s in sites),
                         [(length - 1., 1.), (length - 1., 2.)])

    def test_attach_lead_extend(self):
        # a strip with sites missing at both ends: extend puts them back with the
        # strip's hoppings, so the device and the transmission are the full strip's
        width, length = 4, 6
        rib = ribbon(lattices.square(), SQUARE, width=width, direction=1)

        def strip(missing=()):
            lat = lattices.square()
            lat.get_lattice(length, width)
            lat.coor = lat.coor[[(x, y) not in missing for x, y in zip(lat.coor['x'], lat.coor['y'])]]
            lat.sites = len(lat.coor)
            sys = System(lat)
            sys.set_hopping([{'n': 1, 't': 1.}])
            sys.get_ham()
            return sys

        full = strip()
        ref = Transport(full.ham)
        ref.attach_lead(full, rib, -1)
        ref.attach_lead(full, rib, 1)
        missing = {(0., 3.), (5., 0.), (5., 1.), (4., 0.)}
        sys = strip(missing)
        tr = Transport(sys.ham)
        ham, pos = tr.attach_lead(sys, rib, -1, extend=True)
        self.assertEqual(ham.shape, (sys.lat.sites + 1,) * 2)
        self.assertTrue(np.allclose(pos[-1], (0., 3.)))
        sites_left = tr.leads[0][3]
        ham, pos = tr.attach_lead(sys, rib, 1, extend=True)
        self.assertEqual(tr.leads[0][3], sites_left)
        self.assertEqual({tuple(p) for p in pos[sys.lat.sites:]}, missing)
        ref_pos = np.stack([full.lat.coor['x'], full.lat.coor['y']], axis=1)
        order = [int(np.flatnonzero(np.all(np.isclose(ref_pos, p), axis=1))[0]) for p in pos]
        self.assertTrue(np.allclose(ham.toarray(), full.ham.toarray()[np.ix_(order, order)]))
        self.assertTrue(np.allclose(tr.ham, ham.toarray()))
        energies = np.linspace(-3.5, 3.5, 9)
        self.assertTrue(np.allclose(tr.transmission(energies), ref.transmission(energies)))
        # nothing missing: the device is unchanged
        tr2 = Transport(full.ham)
        ham, pos = tr2.attach_lead(full, rib, 1, extend=True)
        self.assertTrue(np.allclose(ham.toarray(), full.ham.toarray()))
        self.assertEqual(len(pos), full.lat.sites)
        self.assertIsNone(tr2.attach_lead(full, rib, -1))
        # a lead wider than the device is not closed off by it; extend not a bool
        wide = ribbon(lattices.square(), SQUARE, width=width + 1, direction=1)
        tr3 = Transport(full.ham)
        self.assertRaises(ValueError, tr3.attach_lead, full, wide, 1, None, True)
        self.assertRaises(TypeError, tr3.attach_lead, full, rib, 1, None, 1)
        self.assertEqual((tr3.leads, tr3._ham.shape), ([], (full.lat.sites,) * 2))

    def test_attach_lead_checks(self):
        lat = lattices.square()
        lat.get_lattice(3, 2)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
        sys.get_ham()
        rib = ribbon(lattices.square(), SQUARE, width=2, direction=1)
        tr = Transport(sys.ham)
        self.assertRaises(TypeError, tr.attach_lead, None, rib)
        self.assertRaises(ValueError, Transport(np.zeros((2, 2))).attach_lead, sys, rib)
        self.assertRaises(ValueError, tr.attach_lead, sys, rib, 0)
        spinful = KSpace(lattices.chain(), spin=True)
        self.assertRaises(ValueError, tr.attach_lead, sys, spinful)
        # lead off the device lattice, wrong tag, too wide (incomplete interface)
        off = ribbon(lattices.square(), SQUARE, width=2, direction=1)
        off.lat.unit_cell = [{'tag': 'a', 'r0': (0.5, 0.)}, {'tag': 'a', 'r0': (0.5, 1.)}]
        self.assertRaises(ValueError, tr.attach_lead, sys, off)
        tagged = ribbon(lattices.square(), SQUARE, width=2, direction=1)
        tagged.tags = np.array(['b', 'b'])
        self.assertRaises(ValueError, tr.attach_lead, sys, tagged)
        wide = ribbon(lattices.square(), SQUARE, width=3, direction=1)
        self.assertRaises(ValueError, tr.attach_lead, sys, wide)
        cubic = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0., 0.)}], prim_vec=[(1., 0., 0.)]))
        self.assertRaises(ValueError, tr.attach_lead, sys, cubic)
        self.assertEqual(tr.leads, [])

    def test_checks(self):
        tr = Transport(np.zeros((3, 3)))
        self.assertRaises(ValueError, Transport, np.zeros((2, 3)))
        self.assertRaises(TypeError, tr.add_lead, ONE, ONE, ONE, 0)
        self.assertRaises(ValueError, tr.add_lead, ONE, ONE, ONE, [3])
        self.assertRaises(ValueError, tr.add_lead, ONE, ONE, ONE, [0, 0])
        self.assertRaises(ValueError, tr.add_lead, ONE, ONE, np.ones((2, 1)), [0])
        self.assertRaises(ValueError, tr.self_energy, 0, 0.)
        tr.add_lead(ONE, ONE, ONE, [0])
        self.assertRaises(TypeError, tr.self_energy, 0., 0.)


if __name__ == '__main__':
    unittest.main()
