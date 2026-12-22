'''
Lattice.get_lattice and Lattice.add_sites enumerate the sites in sorted runs
and merge them (lattice._sort_index) instead of sorting the structured
array. Pin the result to the reference np.sort(coor, order=sort_order()),
including the tie-breaks: coincident sites sorted by tag, and in 3D space
sites on one line along x.
'''
import numpy as np
import pytest

from tbkit.lattice import Lattice


def reference(lat, n1, n2=1, n3=1):
    '''The pre-0.x construction: enumerate i1 fastest, then a structured sort.'''
    sites_tag = n1*n2*n3
    coor = np.empty(len(lat.unit_cell)*sites_tag, dtype=lat.dtype)
    trans = np.zeros((sites_tag, lat.space_dim))
    m = len(lat.prim_vec)
    index = np.indices((n1, n2, n3)[:m][::-1]).reshape(m, -1)[::-1]
    for n, a in zip(index, lat.prim_vec):
        trans += n[:, None] * np.array(a, dtype='f8')[None, :]
    for i, dic in enumerate(lat.unit_cell):
        block = slice(i*sites_tag, (i+1)*sites_tag)
        for c, f in enumerate(('x', 'y', 'z')[:lat.space_dim]):
            coor[f][block] = trans[:, c] + dic['r0'][c]
        coor['tag'][block] = dic['tag']
    return np.sort(coor, order=lat.sort_order())


def same(a, b):
    '''Equal records, and the same sign on every zero coordinate.'''
    assert a.dtype == b.dtype and (a == b).all()
    for f in a.dtype.names[:-1]:
        np.testing.assert_array_equal(np.signbit(a[f]), np.signbit(b[f]))


CASES = [
    # kagome: three runs merged
    ([{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (1., 0.)},
      {'tag': 'c', 'r0': (.5, .5*3**.5)}], [(2., 0.), (1., 3**.5)], (7, 5)),
    # vectors pointing down and left, multi-character tags
    ([{'tag': 'Se1', 'r0': (0., 0.)}, {'tag': 'Mo', 'r0': (.3, -.2)}],
     [(-1., -.4), (.2, -1.)], (4, 6)),
    # two sites at the same position: ties broken by tag ('b' before 'z')
    ([{'tag': 'z', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0., 0.)}], [(1., 0.), (0., 1.)], (3, 3)),
    # 1D: a ladder, one vector along x
    ([{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0., 1.)}], [(1., 0.)], (6,)),
    # 3D: a cubic lattice, sites on one line along x already in order
    ([{'tag': 'a', 'r0': (0., 0., 0.)}], [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)], (3, 4, 2)),
    # 3D: two sites on one line along x enumerated out of order
    ([{'tag': 'a', 'r0': (.5, 0., 0.)}, {'tag': 'b', 'r0': (0., 0., 0.)}],
     [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)], (3, 2, 2)),
    # 3D: oblique vectors
    ([{'tag': 'a', 'r0': (0., 0., 0.)}, {'tag': 'b', 'r0': (.1, .2, .3)}],
     [(1., .2, -.1), (-.3, 1., 0.), (0., .4, -1.)], (3, 4, 3)),
]


@pytest.mark.parametrize('unit_cell, prim_vec, n', CASES)
def test_get_lattice_matches_structured_sort(unit_cell, prim_vec, n):
    lat = Lattice(unit_cell, prim_vec)
    lat.get_lattice(*n)
    same(lat.coor, reference(lat, *n))
    assert lat.sites == len(lat.coor)


@pytest.mark.parametrize('unit_cell, prim_vec, n', CASES)
def test_add_sites_matches_structured_sort(unit_cell, prim_vec, n):
    lat = Lattice(unit_cell, prim_vec)
    lat.get_lattice(*n)
    extra = lat.coor[::3].copy()  # coincident with existing sites
    extra['tag'] = 'q'
    expected = np.sort(np.concatenate([lat.coor, extra]), order=lat.sort_order())
    lat.add_sites(extra)
    same(lat.coor, expected)


def test_random_lattices_match_structured_sort():
    rng = np.random.default_rng(7)
    for _ in range(200):
        dim = int(rng.integers(2, 4))
        nv = int(rng.integers(1, dim + 1))
        prim_vec = [tuple(rng.integers(-2, 3, size=dim) * 0.5) for _ in range(nv)]
        if any(not any(v) for v in prim_vec) or (nv > 1 and np.linalg.matrix_rank(prim_vec) < nv):
            continue
        unit_cell = [{'tag': str(rng.choice(['a', 'b', 'Mo'])),
                      'r0': tuple(rng.integers(-1, 2, size=dim) * 0.5)}
                     for _ in range(int(rng.integers(1, 4)))]
        n = [int(rng.integers(1, 5)) for _ in range(nv)]
        lat = Lattice(unit_cell, prim_vec)
        lat.get_lattice(*n)
        same(lat.coor, reference(lat, *n))
