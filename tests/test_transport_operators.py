"""
Densities, currents and torques of site operators in the scattering states.
"""
import unittest

import numpy as np

import tbkit.lattices as lattices
from tbkit.kspace import PAULI, ribbon
from tbkit.transport import Transport, lead_from_kspace

S0 = np.eye(2)


def spinful_strip(width=4, length=5, rashba=0.3, zeeman=0.2):
    '''A square-lattice strip with Rashba coupling between two normal leads.'''
    def strip(alpha, bz):
        return ribbon(lattices.square(), [
            {'i': 0, 'j': 0, 'R': (1, 0), 't': -S0 - 1j * alpha * PAULI['y']},
            {'i': 0, 'j': 0, 'R': (0, 1), 't': -S0 + 1j * alpha * PAULI['x']},
        ], width=width, direction=1, onsite={'a': bz * PAULI['z']}, spin=True)

    tr = Transport(strip(rashba, zeeman).finite_ham(length, sparse=True))
    for direction, cell in ((-1, 0), (1, length - 1)):
        h0, v = lead_from_kspace(strip(0., 0.), direction)
        tr.add_lead(h0, v, -np.eye(2 * width), list(range(2 * width * cell, 2 * width * (cell + 1))))
    pos = np.array([(x, y) for x in range(length) for y in range(width)], dtype='f8')
    return tr, pos


class TestGreen(unittest.TestCase):

    def test_blocks_and_self_energy(self):
        tr, _ = spinful_strip()
        eta = 1e-6
        sig = [tr.self_energy(l, -1.3, eta) for l in range(2)]
        g = np.linalg.inv((-1.3 + 1j * eta) * np.eye(len(tr.ham)) - tr.ham - sum(sig))
        np.testing.assert_allclose(tr.get_green(-1.3, eta), g, atol=1e-9)
        np.testing.assert_allclose(tr.get_green(-1.3, eta, rows=[3, 1], cols=[0, 7, 9]),
                                   g[np.ix_([3, 1], [0, 7, 9])], atol=1e-9)
        sparse = tr.self_energy(1, -1.3, eta, sparse=True)
        self.assertEqual(sparse.nnz, 64)
        np.testing.assert_allclose(sparse.toarray(), sig[1])

    def test_no_lead(self):
        ham = np.array([[0., 1.], [1., 0.]])
        np.testing.assert_allclose(Transport(ham).get_green(0.3, 0.1), np.linalg.inv((0.3 + 0.1j) * np.eye(2) - ham))


class TestOperators(unittest.TestCase):

    def test_identity(self):
        # the identity gives the local density of states and the bond currents
        tr, pos = spinful_strip()
        one = np.eye(1)
        np.testing.assert_allclose(tr.density(-1.3, None, one), tr.ldos(-1.3), atol=1e-12)
        np.testing.assert_allclose(tr.current(-1.3, 0, one), tr.bond_currents(-1.3, 0), atol=1e-12)
        j = tr.bond_currents(-1.3, 0).reshape(20, 2, 20, 2).sum((1, 3))
        np.testing.assert_allclose(tr.current(-1.3, 0, S0), j, atol=1e-12)
        both = np.repeat(pos, 2, axis=0)
        np.testing.assert_allclose(tr.current(-1.3, 0, one, both), tr.local_currents(-1.3, 0, both), atol=1e-12)
        np.testing.assert_allclose(tr.source(-1.3, 0, S0), 0., atol=1e-12)

    def test_continuity(self):
        # stationary states: the outflow of the spin current is the torque
        tr, _ = spinful_strip()
        inner = slice(4, 16)
        axes = np.array([np.cos(0.3 * i) * PAULI['z'] + np.sin(0.3 * i) * PAULI['x'] for i in range(20)])
        for op in (PAULI['x'], PAULI['y'], PAULI['z'], axes):
            for lead in (0, None):
                flow, tau = tr.current(-1.3, lead, op), tr.source(-1.3, lead, op)
                np.testing.assert_allclose(flow, -flow.T, atol=1e-12)
                np.testing.assert_allclose(flow.sum(1)[inner], tau[inner], atol=1e-12)
                self.assertGreater(np.abs(tau[inner]).max(), 1e-3)

    def test_conserved_spin(self):
        # without spin-orbit coupling s_z is conserved: the spin current
        # through a section is T_up - T_down, the blocks of the conservation law
        tr, _ = spinful_strip(rashba=0., zeeman=0.6)
        blocks = Transport(tr._ham)
        for h0, v, coupling, sites in tr.leads:
            blocks.add_lead(h0, v, coupling, sites, conservation_law=np.kron(np.eye(4), PAULI['z']))
        s = blocks.smatrix(-3.2)
        diff = s.transmission((1, 1), (0, 1)) - s.transmission((1, 0), (0, 0))
        self.assertGreater(abs(diff), 0.1)
        flow = tr.current(-3.2, 0, PAULI['z'])
        for x in range(1, 5):
            self.assertAlmostEqual(flow[:4 * x, 4 * x:].sum(), diff, places=10)
        np.testing.assert_allclose(tr.source(-3.2, 0, PAULI['z']), 0., atol=1e-12)

    def test_validation(self):
        tr, _ = spinful_strip()
        for op in (np.eye(3), np.ones(2), np.array([[0., 1.], [0., 0.]]), np.zeros((3, 2, 2))):
            with self.assertRaises(ValueError):
                tr.density(0., 0, op)
        for sites in ([], [40], [0.5], [[0]]):
            with self.assertRaises(ValueError):
                tr.get_green(0., cols=sites)


if __name__ == '__main__':
    unittest.main()
