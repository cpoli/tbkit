"""
Large lattices: the k-d tree neighbour search used beyond System.dense_max
sites gives exactly the bonds of the dense all-pairs path.
"""
import contextlib
import io
import unittest
from unittest import mock

import numpy as np

import tbkit.lattices as lattices
from tbkit.graphene import GrapheneLattice, GrapheneSystem
from tbkit.lattice import Lattice, _Cells, _shortest_bonds
from tbkit.system import System
from tests.test_three_d import cubic


def build(lat, list_hop, sparse):
    with mock.patch.object(System, 'dense_max', 0 if sparse else 10**9):
        sys = System(lat)
        sys.set_hopping(list_hop)
        sys.get_ham()
    return sys


class TestSparseNeighbours(unittest.TestCase):

    def test_same_bonds_2d(self):
        lat = lattices.honeycomb()
        lat.get_lattice(6, 5)
        lat.rotation(17.)
        hop = [{'n': 1, 't': 1.}, {'n': 2, 't': 0.1j}, {'n': 3, 't': 0.05}]
        dense, sparse = build(lat, hop, False), build(lat, hop, True)
        self.assertTrue(np.array_equal(dense.hop, sparse.hop))
        self.assertEqual((dense.ham != sparse.ham).nnz, 0)
        self.assertEqual(sparse.vec_hop.size, 0)
        self.assertTrue(np.allclose(sparse.dist_uni, dense.dist_uni[:4]))

    def test_same_bonds_3d(self):
        lat = cubic(3, 3, 3)
        hop = [{'n': 1, 't': 1.}, {'n': 2, 't': 0.2}]
        dense, sparse = build(lat, hop, False), build(lat, hop, True)
        self.assertTrue(np.array_equal(dense.hop, sparse.hop))

    def test_angle_and_tag_selection(self):
        lat = lattices.honeycomb()
        lat.get_lattice(4, 4)
        hop = [{'n': 1, 'ang': 90., 't': 2.}, {'n': 2, 'tag': 'aa', 't': 0.3}]
        dense, sparse = build(lat, hop, False), build(lat, hop, True)
        self.assertTrue(np.array_equal(dense.hop, sparse.hop))

    def test_print_distances(self):
        lat = lattices.square()
        lat.get_lattice(4, 4)
        outs = []
        for dense_max in (10**9, 0):
            with mock.patch.object(System, 'dense_max', dense_max):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    System(lat).print_distances(2)
                outs.append(buf.getvalue())
        self.assertEqual(outs[0].split('Distances')[1], outs[1].split('Distances')[1])

    def test_whole_lattice_within_reach(self):
        # asking for more orders than exist: every distance is found
        lat = lattices.chain()
        lat.get_lattice(4)
        with mock.patch.object(System, 'dense_max', 0):
            sys = System(lat)
            sys.get_distances(10)
        self.assertTrue(np.allclose(sys.dist_uni, [0., 1., 2., 3.]))

    def test_graphene_strain(self):
        lat = GrapheneLattice()
        lat.circle(n=6)
        spectra = []
        for dense_max in (10**9, 0):
            with mock.patch.object(System, 'dense_max', dense_max):
                sys = GrapheneSystem(lat)
                sys.set_hop_linear_strain(t=1., beta=0.1)
                sys.get_ham()
                sys.get_eig()
                spectra.append(sys.en)
        self.assertTrue(np.allclose(*spectra))

    def test_large_lattice(self):
        # a 3D lattice of 8000 sites, past dense_max (6.4e7 pairs otherwise)
        lat = cubic(20, 20, 20)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
        self.assertEqual(len(sys.hop), 3 * 19 * 400)
        self.assertEqual(sys.vec_hop.size, 0)
        sys.get_ham()
        sys.get_eig_sparse(n_eig=2, sigma=6.)
        self.assertAlmostEqual(sys.en[-1], 6 * np.cos(np.pi / 21), places=8)


def build_periodic(lat, list_hop, sparse, periodic=True):
    limit = 0 if sparse else 10**9
    with mock.patch.object(System, 'dense_max', limit), \
            mock.patch.object(System, 'dense_max_periodic', limit):
        sys = System(lat, periodic=periodic)
        sys.set_hopping(list_hop)
        sys.get_ham()
    return sys


class TestSparsePeriodic(unittest.TestCase):
    # the k-d tree on a torus (images of the boundary sites only) against
    # the dense minimum-image distances

    def check(self, lat, hop, periodic=True):
        dense, sparse = build_periodic(lat, hop, False, periodic), build_periodic(lat, hop, True, periodic)
        for f in ('i', 'j', 'n', 't', 'tag'):
            self.assertTrue(np.array_equal(dense.hop[f], sparse.hop[f]), f)
        self.assertTrue(np.allclose(dense.hop['ang'], sparse.hop['ang'], atol=1e-10))
        self.assertTrue(np.allclose((dense.ham - sparse.ham).toarray(), 0., atol=1e-12))
        return sparse

    def test_skewed_cell(self):
        lat = lattices.honeycomb()
        lat.get_lattice(7, 5)
        self.check(lat, [{'n': 1, 't': 1.}, {'n': 2, 't': 0.1j}, {'n': 3, 't': 0.05}])

    def test_kagome_and_triangular(self):
        for lat in (lattices.kagome(), lattices.triangular()):
            lat.get_lattice(6, 6)
            self.check(lat, [{'n': 1, 't': 1.}, {'n': 2, 't': 0.2}])

    def test_one_periodic_direction(self):
        lat = lattices.honeycomb()
        lat.get_lattice(6, 5)
        self.check(lat, [{'n': 1, 't': 1.}, {'n': 2, 't': 0.1}], periodic=(True, False))

    def test_cubic(self):
        self.check(cubic(4, 5, 6), [{'n': 1, 't': 1.}, {'n': 2, 't': 0.2}])

    def test_small_torus(self):
        # pairs within the search radius through two images: deduplicated
        lat = lattices.square()
        lat.get_lattice(4, 4)
        sys = self.check(lat, [{'n': 1, 't': 1.}, {'n': 2, 't': 0.1}])
        self.assertEqual(len(sys.hop), 64)

    def test_threshold(self):
        lat = lattices.square()
        lat.get_lattice(8, 9)
        sys = System(lat, periodic=True)
        sys.set_hopping([{'n': 1, 't': 1.}])
        self.assertEqual(sys.vec_hop.size, 0)  # 72 sites > dense_max_periodic
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}])
        self.assertEqual(sys.vec_hop.size, 72 ** 2)


def dangling_reference(lat):
    # the original O(N^2) remove_dangling
    while True:
        dx = lat.coor['x'] - lat.coor['x'][:, None]
        dy = lat.coor['y'] - lat.coor['y'][:, None]
        dis = np.sqrt(dx**2 + dy**2)
        ind = np.argwhere(np.isclose(dis, np.unique(dis)[1]))
        dang = [i for i in range(lat.sites) if (ind[:, 0] == i).sum() == 1]
        lat.coor = np.delete(lat.coor, dang, axis=0)
        lat.sites -= len(dang)
        if not dang:
            return lat


def overlaps_reference(lat, other):
    # the original loop over the sites of other
    names = other.coor.dtype.names
    boo = np.zeros(lat.sites, bool)
    for c in other.coor:
        match = np.ones(lat.sites, bool)
        for f in ('x', 'y', 'z')[:lat.space_dim]:
            match &= np.isclose(c[f] if f in names else 0., lat.coor[f])
        boo += match
    return boo


def clean_reference(lat):
    # the original structured np.unique
    fields = list(('x', 'y', 'z')[:lat.space_dim])
    coor = lat.coor[fields].copy()
    for f in fields:
        coor[f] = lat.coor[f].round(4)
    return lat.coor[np.unique(coor, return_index=True)[1]]


def copy_of(lat):
    new = Lattice(lat.unit_cell, lat.prim_vec)
    new.coor, new.sites, new.tags = lat.coor.copy(), lat.sites, lat.tags.copy()
    return new


def with_sites(lat, coor):
    lat.coor, lat.sites = coor, len(coor)
    return lat


class TestRemoveDangling(unittest.TestCase):

    def test_matches_all_pairs(self):
        rng = np.random.default_rng(3)
        for n in (4, 5, 7):
            for maker in (GrapheneLattice, lattices.square):
                a = maker()
                a.get_lattice(n1=2*n, n2=2*n)
                a.center()
                a.ellipse_in(rx=0.866*(n+1), ry=0.7*(n+1), x0=0.3, y0=0.)
                a.remove_sites(np.flatnonzero(rng.random(a.sites) < .1).tolist())
                b = copy_of(a)
                a.remove_dangling()
                dangling_reference(b)
                self.assertTrue(np.array_equal(a.coor, b.coor))

    def test_no_shortest_bond_left(self):
        # the pair at distance 1 goes, then the tail of the square of side 2
        lat = lattices.square()
        xy = [(0, 0), (1, 0), (10, 0), (12, 0), (10, 2), (12, 2), (14, 0)]
        coor = np.array([(x, y, 'a') for x, y in xy], dtype=lat.dtype)
        a, b = with_sites(lattices.square(), coor), with_sites(lattices.square(), coor.copy())
        a.remove_dangling()
        self.assertTrue(np.array_equal(a.coor, dangling_reference(b).coor))
        self.assertEqual(a.sites, 4)

    def test_probed_sites_all_stacked(self):
        # every probed site has 7 copies at distance 0: the shortest distance
        # then comes from all sites
        n = 72
        probed = np.unique(np.linspace(0, n - 1, 64).astype(int))
        lat = lattices.square()
        coor = np.empty(n, dtype=lat.dtype)
        coor['tag'] = 'a'
        coor['x'][probed], coor['y'][probed] = np.repeat(np.arange(8.), 8), 0.
        lone = np.setdiff1d(np.arange(n), probed)
        coor['x'][lone], coor['y'][lone] = np.arange(lone.size) + 0.5, 5.
        expected = dangling_reference(with_sites(lattices.square(), coor.copy())).coor
        for tree in (False, True):  # cells, then the k-d tree
            a = with_sites(lattices.square(), coor.copy())
            with mock.patch('tbkit.lattice._shortest_bonds', return_value=None) if tree else contextlib.nullcontext():
                a.remove_dangling()
            self.assertTrue(np.array_equal(a.coor, expected))
            self.assertEqual(a.sites, 64)

    def test_uneven_density(self):
        # far more cells than sites, at the mean spacing (a thin strip) or at
        # the shortest distance (one close pair): the k-d tree
        rng = np.random.default_rng(4)
        lat = lattices.square()
        lat.get_lattice(12, 12)
        strip = copy_of(lat)
        strip.coor['y'] *= 1e-9
        close = copy_of(lat)
        close.coor['x'][1] = close.coor['x'][0] + 1e-3
        close.coor['y'][1] = close.coor['y'][0]
        for a in (strip, close):
            keep = rng.random(a.sites) < .8
            keep[:2] = True
            with_sites(a, a.coor[keep])
            self.assertIsNone(_shortest_bonds([a.coor['x'].copy(), a.coor['y'].copy()]))
            b = copy_of(a)
            a.remove_dangling()
            self.assertTrue(np.array_equal(a.coor, dangling_reference(b).coor))

    def test_cells_edge_cases(self):
        # all sites at one point: no cells
        self.assertIsNone(_shortest_bonds([np.zeros(5), np.ones(5)]))
        # chunks without any candidate pair, and no pair at all
        cells = _Cells([np.array([0., 10., 20.]), np.array([0., 0., 1.])], 1.)
        i, j, d2 = cells.pairs(np.arange(3), 1., chunk=1)
        self.assertEqual((i.size, j.size, d2.size), (0, 0, 0))


class TestOverlaps(unittest.TestCase):

    def test_matches_loop(self):
        rng = np.random.default_rng(1)
        uc = [{'tag': 'a', 'r0': (0., 0., 0.)}, {'tag': 'b', 'r0': (.5, .5, .5)}]
        cube = Lattice(uc, [(1., 0, 0), (0, 1., 0), (0, 0, 1.)])
        cube.get_lattice(4, 4, 4)
        cases = [cube]
        for maker in (lattices.honeycomb, lattices.square):
            for n in (1, 2, 5, 13):
                lat = maker()
                lat.get_lattice(n, n)
                cases.append(lat)
        for a in cases:
            for trial in range(6):
                b = copy_of(a)
                if trial == 1:
                    with_sites(b, b.coor[rng.random(b.sites) < .5])
                if trial == 2:  # within np.isclose
                    b.coor['x'] += 1e-9 * rng.standard_normal(b.sites)
                if trial == 3:
                    b.coor['x'] += 1e-3
                if trial == 4:  # on both sides of the relative tolerance
                    b.coor['y'] += rng.choice([0, 1e-6, 1e-4], b.sites) * np.abs(b.coor['y'])
                if trial == 5:
                    b.rotation(60.)
                self.assertTrue(np.array_equal(a.overlaps(b), overlaps_reference(a, b)))

    def test_planar_other(self):
        # a planar lattice against one in 3D space: its sites sit at z = 0
        cube = Lattice([{'tag': 'a', 'r0': (0., 0., 0.)}], [(1., 0, 0), (0, 1., 0), (0, 0, 1.)])
        cube.get_lattice(3, 3, 3)
        plane = lattices.square()
        plane.get_lattice(2, 2)
        boo = cube.overlaps(plane)
        self.assertTrue(np.array_equal(boo, overlaps_reference(cube, plane)))
        self.assertEqual(boo.sum(), 4)

    def test_empty(self):
        lat = lattices.square()
        lat.get_lattice(3, 3)
        self.assertFalse(lat.overlaps(lattices.square()).any())
        self.assertEqual(lattices.square().overlaps(lat).size, 0)


class TestCleanCoor(unittest.TestCase):

    def test_matches_structured_unique(self):
        rng = np.random.default_rng(2)
        uc = [{'tag': 'a', 'r0': (0., 0., 0.)}, {'tag': 'b', 'r0': (.5, .5, .5)}]
        cube = Lattice(uc, [(1., 0, 0), (0, 1., 0), (0, 0, 1.)])
        cube.get_lattice(3, 3, 3)
        hexa = lattices.honeycomb()
        hexa.get_lattice(9, 9)
        for lat in (cube, hexa, with_sites(lattices.square(), hexa.coor[:1])):
            for trial in range(3):
                a = copy_of(lat)
                with_sites(a, np.concatenate([a.coor, a.coor[rng.random(a.sites) < .4]]))
                if trial:
                    rng.shuffle(a.coor)
                    a.coor['x'] += rng.choice([0, 1e-6, 3e-5], a.sites)
                expected = clean_reference(a)
                a.clean_coor()
                self.assertTrue(np.array_equal(a.coor, expected))
                self.assertEqual(a.sites, len(expected))

    def test_huge_coordinates(self):
        # 1e4 x beyond 2**52: no exact integer key, rounded floats sorted instead
        a = lattices.square()
        a.get_lattice(3, 3)
        a.coor['x'] += 1e12
        with_sites(a, np.concatenate([a.coor, a.coor[::2]]))
        expected = clean_reference(a)
        a.clean_coor()
        self.assertTrue(np.array_equal(a.coor, expected))
        self.assertEqual(a.sites, 9)


if __name__ == '__main__':
    unittest.main()
