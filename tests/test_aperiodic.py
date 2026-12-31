'''
Lattices without a unit cell: point sets, quasicrystals, amorphous networks.
'''
import numpy as np
import pytest

from tbkit import error_handling, io, lattices
from tbkit.bridges import kspace_from_system
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice
from tbkit.neighbours import neighbour_shells
from tbkit.system import System

RNG = np.random.default_rng(1)
PTS = 5 * RNG.random((30, 2))
TAU = (1 + 5 ** 0.5) / 2


def yukawa(d):
    '''A complex hopping with t(-d) = conj t(d).'''
    return np.exp(-np.linalg.norm(d, axis=1) + 0.7j * d[:, 0])


def dense(points, cutoff, box=None, r_min=0.):
    '''Reference Hamiltonian of *yukawa*, pair by pair.'''
    d = points[None] - points[:, None]
    if box is not None:
        d -= box * np.rint(d / box)
    r = np.linalg.norm(d, axis=2)
    t = np.exp(-r + 0.7j * d[..., 0])
    t[(r > cutoff) | (r < r_min) | (r == 0)] = 0
    return t


def coords(lat):
    return np.stack([lat.coor[f] for f in ('x', 'y', 'z')[:lat.space_dim]], 1)


class TestFromPoints:

    def test_flake(self):
        tags = ['a', 'Mo'] * 15
        lat = Lattice.from_points(PTS, tags)
        assert lat.sites == 30 and lat.prim_vec == []
        order = np.lexsort((PTS[:, 0], PTS[:, 1]))
        assert np.allclose(coords(lat), PTS[order])
        assert list(lat.coor['tag']) == [tags[i] for i in order]

    def test_box(self):
        lat = Lattice.from_points(PTS, box=[(5., 0.), (0., 5.)])
        assert lat.sites == 30 and len(lat.unit_cell) == 30
        ks = KSpace(lat)
        assert ks.get_ham((0., 0.)).shape == (30, 30)

    def test_3d(self):
        pts = 4 * RNG.random((12, 3))
        lat = Lattice.from_points(pts)
        sys = System(lat)
        sys.set_hopping_distance(2., yukawa)
        sys.get_ham()
        assert np.allclose(sys.ham.toarray(), dense(coords(lat), 2.))

    def test_add_and_subtract(self):
        one, two = Lattice.from_points(PTS[:20]), Lattice.from_points(PTS[20:])
        both = one + two
        assert both.sites == 30 and both.prim_vec == []
        assert np.allclose(coords(both), coords(Lattice.from_points(PTS)))
        assert (both - two).sites == 20

    def test_save_and_load(self, tmp_path):
        sys = System(Lattice.from_points(PTS))
        sys.set_hopping_distance(1.5, yukawa)
        sys.get_ham()
        back = io.load_model(io.save_model(sys, tmp_path / 'flake.npz'))
        back.get_ham()
        assert back.lat.prim_vec == []
        assert np.allclose(back.ham.toarray(), sys.ham.toarray())

    def test_errors(self):
        for pts in (np.zeros(3), np.zeros((2, 4)), np.zeros((0, 2)), [[0., np.nan]]):
            with pytest.raises(ValueError):
                Lattice.from_points(pts)
        with pytest.raises(ValueError):
            Lattice.from_points(PTS, ['a'])

    def test_no_periods(self):
        lat = Lattice.from_points(PTS)
        for call in (lambda: lat.get_lattice(2, 2), lambda: System(lat, periodic=True),
                     lambda: KSpace(lat), lambda: neighbour_shells(lat, 1)):
            with pytest.raises(ValueError):
                call()
        sys = System(lat)
        sys.set_hopping_distance(1.5, 1.)
        with pytest.raises(ValueError):
            kspace_from_system(sys)
        sys.get_ham()
        sys.get_eig(eigenvec=True)
        with pytest.raises(ValueError):
            sys.get_local_chern_marker()
        assert np.allclose(sys.get_local_chern_marker(area=1.).sum(), 0, atol=1e-8)


class TestHoppingDistance:

    @pytest.mark.parametrize('periodic', [False, True])
    def test_function(self, periodic):
        lat = Lattice.from_points(PTS, box=[(5., 0.), (0., 5.)])
        sys = System(lat, periodic=periodic)
        sys.set_hopping_distance(1.9, yukawa, r_min=0.5)
        sys.get_ham()
        assert np.allclose(sys.ham.toarray(), dense(coords(lat), 1.9, 5. if periodic else None, 0.5))
        assert np.all((sys.hop['ang'] >= 0) & (sys.hop['ang'] < 180))

    def test_bonds(self):
        lat = Lattice.from_points(PTS)
        i, j, d = System(lat).get_bonds_within(1.)
        r = coords(lat)
        assert np.all(i < j)
        assert np.allclose(d, r[j] - r[i])
        dist = np.linalg.norm(r[None] - r[:, None], axis=2)
        assert len(i) == np.sum(np.triu(dist <= 1, 1))

    def test_same_as_neighbours(self):
        lat = lattices.honeycomb()
        lat.get_lattice(4, 4)
        one, two = System(lat), System(lat)
        one.set_hopping([{'n': 1, 't': -2.}])
        two.set_hopping_distance(1., -2.)
        one.get_ham()
        two.get_ham()
        assert np.allclose(one.ham.toarray(), two.ham.toarray())

    def test_replaces_its_pairs_only(self):
        lat = lattices.square()
        lat.get_lattice(4, 4)
        sys = System(lat)
        sys.set_hopping([{'n': 1, 't': 1.}, {'n': 2, 't': 3.}])
        size = sys.hop.size
        sys.set_hopping_distance(1., 5.)
        assert sys.hop.size == size
        assert np.sum(sys.hop['t'] == 5) == 24 and np.sum(sys.hop['t'] == 3) == 18

    def test_errors(self):
        sys = System(Lattice.from_points(PTS))
        torus = System(Lattice.from_points(PTS, box=[(5., 0.), (0., 5.)]), periodic=True)
        with pytest.raises(ValueError):
            sys.set_hopping_distance(1., 1., r_min=2.)
        with pytest.raises(ValueError):
            torus.set_hopping_distance(2.5, 1.)
        with pytest.raises(ValueError):
            sys.set_hopping_distance(1e-6, 1.)
        with pytest.raises(ValueError):
            sys.set_hopping_distance(2., lambda d: 1.)
        with pytest.raises(ValueError):
            sys.set_hopping_distance(2., lambda d: d[:, 0])


class TestQuasicrystals:

    def test_fibonacci(self):
        assert [len(lattices.fibonacci(n).unit_cell) for n in (1, 2, 3, 4, 5)] == [2, 3, 5, 8, 13]
        lat = lattices.fibonacci(4, a=2.)
        assert ''.join(s['tag'] for s in lat.unit_cell) == 'LSLLSLSL'
        assert np.isclose(lat.prim_vec[0][0], 2 * (5 * TAU + 3), rtol=1e-6)
        lat.get_lattice(1)
        assert np.allclose(np.diff(lat.coor['x']), [2 * (TAU if c == 'L' else 1) for c in 'LSLLSLS'])

    @pytest.mark.parametrize('make, shortest, fold', [
        (lattices.penrose, 1 / TAU, 5), (lattices.ammann_beenker, 2 * np.sin(np.pi / 8), 8)])
    def test_tilings(self, make, shortest, fold):
        lat = make(10., a=1.5)
        r = coords(lat)
        dist = np.linalg.norm(r[None] - r[:, None], axis=2) + 100 * np.eye(lat.sites)
        assert np.isclose(dist.min(), 1.5 * shortest, rtol=1e-6)
        z = r @ [1, 1j]
        assert np.abs(z).max() <= 10 + 1e-8
        inner = np.abs(z) < 9
        turned = z[inner] * np.exp(2j * np.pi / fold)
        assert np.all(np.any(np.isclose(turned[:, None], z[None], rtol=1e-6), axis=1))
        sys = System(lat)
        sys.set_hopping_distance(1.5, 1., r_min=1.5)
        a = lat.coor['tag'] == 'a'
        assert np.all(a[sys.hop['i']] != a[sys.hop['j']])
        bulk = np.abs(z) < 7
        degree = np.bincount(np.r_[sys.hop['i'], sys.hop['j']], minlength=lat.sites)[bulk]
        assert degree.min() >= 3 and np.isclose(degree.mean(), 4, rtol=1e-6, atol=0.15)

    @pytest.mark.parametrize('make, sites, shortest, zeros', [
        (lattices.penrose_approximant, [14, 36, 94, 246], 1 / TAU, 16),
        (lattices.ammann_beenker_approximant, [7, 41, 239], 2 * np.sin(np.pi / 8), 18)])
    def test_approximants(self, make, sites, shortest, zeros):
        for order, n in enumerate(sites, 1):
            lat = make(order, a=1.5)
            assert lat.sites == n
            sys = System(lat, periodic=True)
            sys.set_hopping_distance(1.5, 1., r_min=1.5)
            # Euler: a tiling of the torus by quadrilaterals has two edges per vertex
            assert len(sys.hop) == 2 * n
        box = np.array([lat.prim_vec[0][0], lat.prim_vec[1][1]])
        r = coords(lat)
        d = r[None] - r[:, None]
        d -= box * np.rint(d / box)
        assert np.isclose((np.linalg.norm(d, axis=2) + 100 * np.eye(n)).min(), 1.5 * shortest, rtol=1e-6)
        sys.get_ham()
        en = np.linalg.eigvalsh(sys.ham.toarray())
        assert np.isclose(en, 0., atol=1e-9).sum() == zeros
        if make is lattices.penrose_approximant:
            tag = lat.coor['tag']
            assert np.all(tag[sys.hop['i']] != tag[sys.hop['j']])

    def test_fractals(self):
        for g in (1, 2, 3):
            lat = lattices.sierpinski_gasket(g, a=2.)
            assert lat.sites == 3 ** g
            sys = System(lat)
            sys.set_hopping_distance(2., 1., r_min=2.)
            assert len(sys.hop) == 3 * (3 ** g - 1) // 2
            assert np.isclose(np.ptp(lat.coor['x']), 2 * (2 ** g - 1), rtol=1e-6)
            assert lattices.sierpinski_carpet(g).sites == 8 ** g
        # decimation: x -> x (5 - x) takes the Laplacian spectrum of a generation to the last one
        lap = []
        for g in (3, 4):
            sys = System(lattices.sierpinski_gasket(g))
            sys.set_hopping_distance(1., 1., r_min=1.)
            sys.get_ham()
            h = sys.ham.toarray().real
            lap.append(np.linalg.eigvalsh(np.diag(h.sum(axis=1)) - h))
        kept = np.abs(lap[1][:, None] - [3., 5.]).min(axis=1) > 1e-8
        assert kept.sum() > 20
        image = lap[1][kept] * (5 - lap[1][kept])
        assert np.all(np.any(np.isclose(image[:, None], lap[0], rtol=1e-6), axis=1))
        carpet = lattices.sierpinski_carpet(1)
        assert not np.any((carpet.coor['x'] == 1.) & (carpet.coor['y'] == 1.))

    def test_random_points(self):
        lat = lattices.random_points((8., 6.), 30, d_min=0.7, seed=4)
        r = coords(lat)
        d = r[None] - r[:, None]
        d -= [8., 6.] * np.rint(d / [8., 6.])
        assert np.linalg.norm(d, axis=2)[np.triu_indices(30, 1)].min() >= 0.7
        assert np.all((r >= 0) & (r <= [8., 6.]))
        assert np.allclose(r, coords(lattices.random_points((8., 6.), 30, 0.7, 4)))
        # the points of a sequential insertion with the same generator
        rng, box, kept = np.random.default_rng(4), np.array([8., 6.]), []
        while len(kept) < 30:
            new = rng.uniform(size=2) * box
            d = np.array(kept).reshape(-1, 2) - new
            if np.all(np.linalg.norm(d - box * np.round(d / box), axis=1) >= 0.7):
                kept.append(new)
        assert np.allclose(sorted(r.tolist()), sorted(np.array(kept).tolist()))
        assert lattices.random_points((3., 3., 3.), 5, seed=0).space_dim == 3

    def test_errors(self):
        with pytest.raises(TypeError):
            lattices.random_points([1., 1.], 3)
        with pytest.raises(ValueError):
            lattices.random_points((1.,), 3)
        with pytest.raises(ValueError):
            lattices.random_points((1., 1.), 3, d_min=-1.)
        with pytest.raises(ValueError):
            lattices.random_points((1., 1.), 5, d_min=0.9, seed=0)
        with pytest.raises(ValueError):
            error_handling.points_placed(1, 2)
