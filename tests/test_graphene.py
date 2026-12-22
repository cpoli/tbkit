from tbkit.graphene import GrapheneLattice, GrapheneSystem, grapheneLat, grapheneSys, _point_operations, _strain_spectra
import unittest

import numpy as np
import scipy.linalg as LA
import scipy.sparse as sparse


class TestGrapheneLattice(unittest.TestCase):
    '''
    Unittest of class **GrapheneLattice**.
    '''
    def test_triangle_zigzag(self):
        lat = GrapheneLattice()
        lat.triangle_zigzag(3)
        self.assertTrue(lat.sites > 0)

    def test_hexagon_zigzag(self):
        lat = GrapheneLattice()
        lat.hexagon_zigzag(3)
        self.assertTrue(lat.sites > 0)

    def test_triangle_armchair(self):
        lat = GrapheneLattice()
        lat.triangle_armchair(3)
        self.assertTrue(lat.sites > 0)

    def test_hexagon_armchair(self):
        lat = GrapheneLattice()
        lat.hexagon_armchair(3)
        self.assertTrue(lat.sites > 0)

    def test_square(self):
        lat = GrapheneLattice()
        lat.square(3)
        self.assertTrue(lat.sites > 0)

    def test_circle_even(self):
        lat = GrapheneLattice()
        lat.circle(4)
        self.assertTrue(lat.sites > 0)

    def test_circle_odd(self):
        lat = GrapheneLattice()
        lat.circle(3)
        self.assertTrue(lat.sites > 0)


class TestGrapheneSystem(unittest.TestCase):
    '''
    Unittest of class **GrapheneSystem**.
    '''
    def test_strain_and_butterfly(self):
        lat = GrapheneLattice()
        lat.hexagon_zigzag(3)
        sys = GrapheneSystem(lat)
        sys.set_hop_linear_strain(t=1., beta=0.)
        sys.get_ham()
        sys.get_eig()
        self.assertTrue(len(sys.en) == lat.sites)
        beta_lims = sys.get_beta_lims()
        self.assertEqual(len(beta_lims), 2)
        sys.get_butterfly(t=1., N=3)
        self.assertEqual(sys.butterfly.shape, (3, lat.sites))
        self.assertEqual(len(sys.betas), 3)

    def test_strain_bonds_match_dense_distances(self):
        # the k-d tree search finds the nearest-neighbour bonds of the full distance table
        for shape, n in [('triangle_zigzag', 5), ('hexagon_armchair', 3), ('circle', 7)]:
            lat = GrapheneLattice()
            getattr(lat, shape)(n)
            lat.center()
            sys = GrapheneSystem(lat)
            sys.set_hop_linear_strain(t=1., beta=0.1)
            sys.get_distances()
            i, j, ang = sys.get_bonds(1)
            np.testing.assert_array_equal(sys.hop['i'], i)
            np.testing.assert_array_equal(sys.hop['j'], j)
            np.testing.assert_array_equal(sys.hop['ang'], ang)

    def assert_butterfly_is_spectrum(self, sys, t, N):
        sys.get_butterfly(t=t, N=N)
        butterfly, betas = sys.butterfly.copy(), sys.betas.copy()
        hop, ham = sys.hop.copy(), sys.ham.toarray()
        for spectrum, beta in zip(butterfly, betas):
            sys.set_hop_linear_strain(t=t, beta=beta)
            sys.get_ham()
            self.assertTrue(np.allclose(spectrum, LA.eigvalsh(sys.ham.toarray()), atol=1e-12, rtol=0))
        # hoppings and Hamiltonian are left at the last strain
        np.testing.assert_array_equal(sys.hop, hop)
        self.assertTrue(np.allclose(sys.ham.toarray(), ham, atol=1e-14, rtol=0))

    def test_butterfly_chiral(self):
        lat = GrapheneLattice()
        lat.hexagon_zigzag(3)
        lat.center()
        self.assert_butterfly_is_spectrum(GrapheneSystem(lat), 1., 4)

    def test_butterfly_unbalanced_sublattices_and_complex_t(self):
        # a zigzag triangle has more 'a' than 'b' sites: zero modes
        lat = GrapheneLattice()
        lat.triangle_zigzag(4)
        lat.center()
        self.assertNotEqual((lat.coor['tag'] == 'a').sum(), (lat.coor['tag'] == 'b').sum())
        for t in (1., 0.8 + 0.3j):
            self.assert_butterfly_is_spectrum(GrapheneSystem(lat), t, 3)

    def test_butterfly_with_onsite(self):
        # onsite terms break chirality: full diagonalization
        lat = GrapheneLattice()
        lat.hexagon_zigzag(2)
        lat.center()
        sys = GrapheneSystem(lat)
        sys.set_onsite({'a': 0.3, 'b': -0.2})
        self.assert_butterfly_is_spectrum(sys, 1., 3)

    def test_butterfly_point_symmetries(self):
        # C6v hexagons (C3v blocks, beta -> -beta pairing, odd N through beta = 0), armchair
        # triangle (C3v geometry, C3 kept by the strain), two-fold square, off-centre flake
        for shape, n, ops, centred in (('hexagon_zigzag', 4, 12, True), ('hexagon_armchair', 3, 12, True),
                                       ('triangle_armchair', 3, 6, True), ('square', 6, 2, True),
                                       ('hexagon_zigzag', 3, 2, False)):
            lat = GrapheneLattice()
            getattr(lat, shape)(n)
            if centred:
                lat.center()
            xy = np.column_stack([lat.coor['x'], lat.coor['y']])
            self.assertEqual(len(_point_operations(xy)), ops)
            self.assert_butterfly_is_spectrum(GrapheneSystem(lat), 1., 5)

    def test_strain_spectra_symmetry_blocks_match_full(self):
        # the symmetry-adapted blocks and the beta -> -beta pairing give the spectrum
        # of the whole matrix, chiral or not
        lat = GrapheneLattice()
        lat.hexagon_zigzag(5)
        lat.center()
        sys = GrapheneSystem(lat)
        sys.get_butterfly(t=1., N=6)
        sub_a = lat.coor['tag'] == 'a'
        xy = np.column_stack([lat.coor['x'], lat.coor['y']])
        sys.set_hop_linear_strain(t=1., beta=0.)
        sys.get_ham()
        ham0 = sys.ham.tocsr(copy=True)
        sys.set_hop_linear_strain(t=1., beta=1.)
        sys.get_ham()
        dham = (sys.ham - ham0).tocsr()
        onsite = sparse.diags(np.where(sub_a, 0.3, -0.2))
        for h0 in (ham0, (ham0 + onsite).tocsr()):
            full = _strain_spectra(h0, dham, sys.betas, sub_a)
            np.testing.assert_allclose(_strain_spectra(h0, dham, sys.betas, sub_a, xy), full, atol=1e-12, rtol=0)

    def test_backward_compatible_aliases(self):
        self.assertIs(grapheneLat, GrapheneLattice)
        self.assertIs(grapheneSys, GrapheneSystem)


if __name__ == '__main__':
    unittest.main()
