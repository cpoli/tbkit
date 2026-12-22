import types
import unittest
import numpy as np
import scipy.sparse as sparse

import tbkit.error_handling as eh
from tbkit.lattice import Lattice, COOR_DTYPE
from tbkit.system import System


class TestGeneric(unittest.TestCase):
    def test_boolean(self):
        eh.boolean(True, 'x')
        self.assertRaises(TypeError, eh.boolean, 1, 'x')

    def test_optical_part(self):
        for part in ('real', 'imag', 'complex'):
            eh.optical_part(part)
        self.assertRaises(ValueError, eh.optical_part, 'abs')

    def test_positive_int(self):
        eh.positive_int(1, 'x')
        self.assertRaises(TypeError, eh.positive_int, 1.0, 'x')
        self.assertRaises(ValueError, eh.positive_int, 0, 'x')

    def test_positive_int_lim(self):
        eh.positive_int_lim(1, 'x', 5)
        self.assertRaises(TypeError, eh.positive_int_lim, 1.0, 'x', 5)
        self.assertRaises(ValueError, eh.positive_int_lim, 0, 'x', 5)
        self.assertRaises(ValueError, eh.positive_int_lim, 6, 'x', 5)

    def test_real_number(self):
        eh.real_number(1.0, 'x')
        self.assertRaises(TypeError, eh.real_number, 'a', 'x')

    def test_positive_real(self):
        eh.positive_real(1.0, 'x')
        self.assertRaises(TypeError, eh.positive_real, 'a', 'x')
        self.assertRaises(ValueError, eh.positive_real, 0, 'x')

    def test_positive_real_zero(self):
        eh.positive_real_zero(0, 'x')
        self.assertRaises(TypeError, eh.positive_real_zero, 'a', 'x')
        self.assertRaises(ValueError, eh.positive_real_zero, -1, 'x')

    def test_negative_real(self):
        eh.negative_real(-1, 'x')
        self.assertRaises(TypeError, eh.negative_real, 'a', 'x')
        self.assertRaises(ValueError, eh.negative_real, 0, 'x')

    def test_number(self):
        eh.number(1j, 'x')
        self.assertRaises(TypeError, eh.number, 'a', 'x')

    def test_is_callable(self):
        eh.is_callable(lambda: None, 'x')
        self.assertRaises(TypeError, eh.is_callable, 0, 'x')

    def test_larger(self):
        eh.larger(1, 'a', 2, 'b')
        self.assertRaises(ValueError, eh.larger, 2, 'a', 1, 'b')

    def test_smaller(self):
        eh.smaller(1, 'a', 2, 'b')
        self.assertRaises(ValueError, eh.smaller, 2, 'a', 1, 'b')

    def test_string(self):
        eh.string(None, 'x')
        eh.string('a', 'x')
        self.assertRaises(TypeError, eh.string, 0, 'x')

    def test_ndarray(self):
        eh.ndarray(np.array([1, 2]), 'x', 2)
        self.assertRaises(TypeError, eh.ndarray, [1, 2], 'x', 2)
        self.assertRaises(ValueError, eh.ndarray, np.array([1, 2]), 'x', 3)

    def test_ndarray_null(self):
        eh.ndarray_null(np.array([1., 0.]), 'x')
        self.assertRaises(ValueError, eh.ndarray_null, np.array([0., 0.]), 'x')

    def test_ndarray_empty(self):
        eh.ndarray_empty(np.array([1.]), 'x')
        self.assertRaises(ValueError, eh.ndarray_empty, np.array([]), 'x')

    def test_list_tuple_2elem(self):
        eh.list_tuple_2elem(None, 'x')
        eh.list_tuple_2elem((1, 2), 'x')
        eh.list_tuple_2elem([1, 2], 'x')
        self.assertRaises(TypeError, eh.list_tuple_2elem, 'ab', 'x')
        self.assertRaises(ValueError, eh.list_tuple_2elem, (1, 2, 3), 'x')

    def test_tuple_2elem(self):
        eh.tuple_2elem(None, 'x')
        eh.tuple_2elem((1, 2), 'x')
        self.assertRaises(TypeError, eh.tuple_2elem, [1, 2], 'x')
        self.assertRaises(ValueError, eh.tuple_2elem, (1, 2, 3), 'x')


class TestLatticeChecks(unittest.TestCase):
    def test_lat(self):
        lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)])
        eh.lat(lat)
        self.assertRaises(TypeError, eh.lat, 0)

    def test_unit_cell(self):
        eh.unit_cell([{'tag': 'a', 'r0': (0., 0.)}])
        self.assertRaises(TypeError, eh.unit_cell, 0)
        self.assertRaises(KeyError, eh.unit_cell, [{'r0': (0., 0.)}])
        self.assertRaises(KeyError, eh.unit_cell, [{'tag': 'a'}])
        self.assertRaises(TypeError, eh.unit_cell, [{'tag': 0, 'r0': (0., 0.)}])
        self.assertRaises(ValueError, eh.unit_cell, [{'tag': 'abcdefghi', 'r0': (0., 0.)}])
        self.assertRaises(TypeError, eh.unit_cell, [{'tag': 'a', 'r0': [0., 0.]}])
        self.assertRaises(ValueError, eh.unit_cell, [{'tag': 'a', 'r0': (0., 0., 0., 0.)}])
        eh.unit_cell([{'tag': 'a', 'r0': (0., 0., 0.)}])  # 3D space
        self.assertRaises(ValueError, eh.unit_cell, [{'tag': 'a', 'r0': (0., 0.)},
                                                                         {'tag': 'b', 'r0': (0., 0., 1.)}])
        self.assertRaises(ValueError, eh.unit_cell, [{'tag': 'a', 'r0': (0., 'z')}])

    def test_prim_vec(self):
        eh.prim_vec([(1., 0.)])
        eh.prim_vec([(1., 0.), (0., 1.)])
        self.assertRaises(TypeError, eh.prim_vec, (1., 0.))
        self.assertRaises(ValueError, eh.prim_vec, [(1., 0.), (0., 1.), (1., 1.)])
        self.assertRaises(TypeError, eh.prim_vec, [[1., 0.]])
        self.assertRaises(ValueError, eh.prim_vec, [(1., 0., 0., 0.)])
        eh.prim_vec([(1., 0., 0.)])  # a chain in 3D space
        eh.prim_vec([(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)])
        self.assertRaises(ValueError, eh.prim_vec, [(1., 0.), (0., 1., 0.)])
        self.assertRaises(ValueError, eh.prim_vec, [(1., 0., 0.)]*4)
        self.assertRaises(ValueError, eh.prim_vec, [(1., 'z')])
        self.assertRaises(ValueError, eh.prim_vec, [(0.01, 0.01)])
        eh.prim_vec([(0.24595, 0.)])  # graphene in nm: the norm, not its square, is compared with 0.1
        self.assertRaises(ValueError, eh.prim_vec, [(0.09, 0.)])

    def test_get_lattice(self):
        eh.get_lattice([(1., 0.)], 1, 1)
        self.assertRaises(TypeError, eh.get_lattice, [(1., 0.)], 'a', 1)
        self.assertRaises(ValueError, eh.get_lattice, [(1., 0.)], 0, 1)
        self.assertRaises(ValueError, eh.get_lattice, [(1., 0.)], 1, 2)

    def test_coor(self):
        good = np.array([(0., 0., 'a')], dtype=COOR_DTYPE)
        eh.coor(good)
        bad = np.array([(0., 0.)], dtype=[('x', 'f8'), ('y', 'f8')])
        self.assertRaises(TypeError, eh.coor, bad)

    def test_empty_coor(self):
        eh.empty_coor(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_coor, np.array([]))

    def test_empty_coor_hop(self):
        eh.empty_coor_hop(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_coor_hop, np.array([]))

    def test_coor_1d(self):
        coor_flat = np.array([(0., 0., 'a'), (1., 0., 'a')], dtype=COOR_DTYPE)
        eh.coor_1d(coor_flat)
        coor_not_flat = np.array([(0., 0., 'a'), (1., 1., 'a')], dtype=COOR_DTYPE)
        self.assertRaises(ValueError, eh.coor_1d, coor_not_flat)

    def test_remove_sites(self):
        eh.remove_sites([0, 1], 5)
        self.assertRaises(TypeError, eh.remove_sites, 0, 5)
        self.assertRaises(ValueError, eh.remove_sites, [0.5], 5)
        self.assertRaises(ValueError, eh.remove_sites, [-1], 5)
        self.assertRaises(ValueError, eh.remove_sites, [5], 5)

    def test_shift(self):
        eh.shift(1.)
        self.assertRaises(TypeError, eh.shift, 'a')

    def test_boundary_line(self):
        eh.boundary_line(1., 1., 1.)
        self.assertRaises(TypeError, eh.boundary_line, 'a', 1., 1.)
        self.assertRaises(TypeError, eh.boundary_line, 1., 'a', 1.)
        self.assertRaises(TypeError, eh.boundary_line, 1., 1., 'a')

    def test_sites(self):
        eh.sites(1)
        self.assertRaises(RuntimeError, eh.sites, 0)


class TestSystemChecks(unittest.TestCase):
    def test_sys(self):
        lat = Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)])
        lat.get_lattice(n1=2)
        sys = System(lat)
        eh.sys(sys)
        self.assertRaises(TypeError, eh.sys, 0)

    def test_print_hopping(self):
        eh.print_hopping(1, 5)
        self.assertRaises(TypeError, eh.print_hopping, 'a', 5)
        self.assertRaises(ValueError, eh.print_hopping, 0, 5)
        self.assertRaises(ValueError, eh.print_hopping, 5, 5)

    def test_set_onsite(self):
        eh.set_onsite({'a': 1.}, ['a', 'b'])
        self.assertRaises(TypeError, eh.set_onsite, 0, ['a'])
        self.assertRaises(ValueError, eh.set_onsite, {'z': 1.}, ['a'])
        self.assertRaises(ValueError, eh.set_onsite, {'a': 'z'}, ['a'])

    def test_set_hopping(self):
        eh.set_hopping([{'n': 1, 't': 1.}], 2)
        eh.set_hopping([{'n': 1, 't': 1., 'ang': 0.}], 2)
        eh.set_hopping([{'n': 1, 't': 1., 'tag': 'ab'}], 2)
        eh.set_hopping([{'n': 1, 't': 1., 'ang': 0., 'tag': 'ab'}], 2)
        self.assertRaises(TypeError, eh.set_hopping, 0, 2)
        self.assertRaises(TypeError, eh.set_hopping, [0], 2)
        self.assertRaises(KeyError, eh.set_hopping, [{'n': 1}], 2)
        self.assertRaises(TypeError, eh.set_hopping, [{'n': 'a', 't': 1.}], 2)
        self.assertRaises(ValueError, eh.set_hopping, [{'n': 0, 't': 1.}], 2)
        self.assertRaises(TypeError, eh.set_hopping, [{'n': 1, 't': 'a'}], 2)
        # len(dic) == 3, neither 'tag' nor 'ang': now correctly rejected.
        self.assertRaises(KeyError, eh.set_hopping, [{'n': 1, 't': 1., 'x': 0}], 2)
        # len(dic) == 4, neither 'tag' nor 'ang'.
        self.assertRaises(KeyError, eh.set_hopping, [{'n': 1, 't': 1., 'x': 0, 'y': 0}], 2)
        self.assertRaises(ValueError, eh.set_hopping,
                                    [{'n': 1, 't': 1., 'x': 0, 'y': 0, 'z': 0}], 2)
        self.assertRaises(TypeError, eh.set_hopping, [{'n': 1, 't': 1., 'tag': 0}], 2)
        self.assertRaises(ValueError, eh.set_hopping, [{'n': 1, 't': 1., 'tag': 'abc'}], 2)
        self.assertRaises(TypeError, eh.set_hopping, [{'n': 1, 't': 1., 'ang': 'a'}], 2)

    def test_index(self):
        eh.index(np.array([True, False]), {})
        self.assertRaises(ValueError, eh.index, np.array([False, False]), {})

    def test_set_hopping_def(self):
        eh.set_hopping_def(None, {(0, 1): 1.}, 5)
        self.assertRaises(TypeError, eh.set_hopping_def, None, 0, 5)
        self.assertRaises(TypeError, eh.set_hopping_def, None, {0: 1.}, 5)
        self.assertRaises(TypeError, eh.set_hopping_def, None, {(0,): 1.}, 5)
        self.assertRaises(ValueError, eh.set_hopping_def, None, {(0., 1): 1.}, 5)
        self.assertRaises(ValueError, eh.set_hopping_def, None, {(-1, 1): 1.}, 5)
        self.assertRaises(ValueError, eh.set_hopping_def, None, {(0, 0): 1.}, 5)
        self.assertRaises(TypeError, eh.set_hopping_def, None, {(0, 1): 'a'}, 5)
        # NumPy indices and values are accepted; (i, i) only with same_site
        eh.set_hopping_def(None, {(np.int64(0), np.int64(1)): np.float32(1.)}, 5)
        eh.set_hopping_def(None, {(0, 0): 1.}, 5, same_site=True)

    def test_set_onsite_def(self):
        eh.set_onsite_def({0: 1.}, 5)
        self.assertRaises(TypeError, eh.set_onsite_def, 0, 5)
        self.assertRaises(TypeError, eh.set_onsite_def, {'a': 1.}, 5)
        self.assertRaises(TypeError, eh.set_onsite_def, {0: 'a'}, 5)
        self.assertRaises(ValueError, eh.set_onsite_def, {5: 1.}, 5)

    def test_hop_n1(self):
        hop = np.array([(1,)], dtype=[('n', 'u2')])
        eh.hop_n1(hop)
        empty_hop = np.array([], dtype=[('n', 'u2')])
        self.assertRaises(ValueError, eh.hop_n1, empty_hop)

    def test_empty_onsite(self):
        eh.empty_onsite(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_onsite, np.array([]))

    def test_empty_hop(self):
        eh.empty_hop(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_hop, np.array([]))

    def test_hop_sites(self):
        hop = np.array([(0, 1), (3, 4)], dtype=[('i', 'u4'), ('j', 'u4')])
        eh.hop_sites(hop, 5)
        self.assertRaises(ValueError, eh.hop_sites, hop, 4)  # j == 4 needs 5 sites
        self.assertRaises(ValueError, eh.hop_sites, hop, 2)

    def test_empty_ham(self):
        ham_full = sparse.csr_matrix(np.array([[1., 0.], [0., 1.]]))
        eh.empty_ham(ham_full)
        ham_empty = sparse.csr_matrix((2, 2))
        self.assertRaises(RuntimeError, eh.empty_ham, ham_empty)

    def test_empty_en(self):
        eh.empty_en(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_en, np.array([]))

    def test_empty_pola(self):
        eh.empty_pola(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_pola, np.array([]))

    def test_empty_vn(self):
        eh.empty_vn(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_vn, np.array([]))

    def test_empty_ipr(self):
        eh.empty_ipr(np.array([1.]))
        self.assertRaises(RuntimeError, eh.empty_ipr, np.array([]))

    def test_empty_ndarray(self):
        eh.empty_ndarray(np.array([1.]), 'method')
        self.assertRaises(RuntimeError, eh.empty_ndarray, np.array([]), 'method')

    def test_tag(self):
        eh.tag('a', ['a', 'b'])
        self.assertRaises(TypeError, eh.tag, 0, ['a'])
        self.assertRaises(ValueError, eh.tag, 'z', ['a'])

    def test_angle(self):
        eh.angle(45., np.array([45., 135.]), True)
        eh.angle(-135., np.array([45., 135.]), False)
        self.assertRaises(TypeError, eh.angle, 'a', np.array([45.]), True)
        self.assertRaises(ValueError, eh.angle, -45., np.array([45.]), True)
        self.assertRaises(ValueError, eh.angle, 45., np.array([45.]), False)
        self.assertRaises(ValueError, eh.angle, 10., np.array([45.]), True)

    def test_lims(self):
        eh.lims(None)
        eh.lims([1., 2.])
        self.assertRaises(TypeError, eh.lims, 0)
        self.assertRaises(ValueError, eh.lims, (1, 2, 3))
        self.assertRaises(TypeError, eh.lims, ['a', 2.])
        self.assertRaises(ValueError, eh.lims, [2., 1.])

    def test_lims_positive(self):
        eh.lims_positive(None)
        eh.lims_positive([1., 2.])
        self.assertRaises(TypeError, eh.lims_positive, 0)
        self.assertRaises(ValueError, eh.lims_positive, (1, 2, 3))
        self.assertRaises(TypeError, eh.lims_positive, ['a', 2.])
        self.assertRaises(ValueError, eh.lims_positive, [-1., 2.])
        self.assertRaises(ValueError, eh.lims_positive, [2., 1.])


class TestPlotChecks(unittest.TestCase):
    def test_fig(self):
        import matplotlib.pyplot as plt
        fig = plt.figure()
        eh.fig(fig)
        plt.close(fig)
        self.assertRaises(TypeError, eh.fig, 0)

    def test_ani(self):
        class FuncAnimation:
            pass
        eh.ani(FuncAnimation())
        self.assertRaises(TypeError, eh.ani, 0)

    def test_file_format(self):
        eh.file_format('png')
        self.assertRaises(TypeError, eh.file_format, 0)
        self.assertRaises(ValueError, eh.file_format, 'bmp')


class TestPropagationChecks(unittest.TestCase):
    def test_get_pump(self):
        ham_full = sparse.csr_matrix(np.array([[1., 0.], [0., 1.]]))
        eh.get_pump([ham_full])
        self.assertRaises(TypeError, eh.get_pump, 0)
        self.assertRaises(TypeError, eh.get_pump, [])
        ham_empty = sparse.csr_matrix((2, 2))
        self.assertRaises(RuntimeError, eh.get_pump, [ham_empty])

    def test_prop_type(self):
        eh.prop_type('real')
        self.assertRaises(TypeError, eh.prop_type, 0)
        self.assertRaises(ValueError, eh.prop_type, 'z')


class TestKSpaceChecks(unittest.TestCase):
    def test_k_vector(self):
        eh.k_vector((1., 2.), 'k', 2)
        eh.k_vector(np.array([1., 2.]), 'k', 2)
        self.assertRaises(TypeError, eh.k_vector, 0, 'k', 2)
        self.assertRaises(ValueError, eh.k_vector, (1.,), 'k', 2)
        self.assertRaises(TypeError, eh.k_vector, (1., 'a'), 'k', 2)

    def test_k_points(self):
        eh.k_points((1., 2.), 'k', 2)
        eh.k_points(np.zeros((4, 2)), 'k', 2)
        self.assertRaises(ValueError, eh.k_points, (1.,), 'k', 2)
        self.assertRaises(ValueError, eh.k_points, np.zeros((4, 3)), 'k', 2)
        self.assertRaises(ValueError, eh.k_points, [['a', 'b']], 'k', 2)
        self.assertRaises(ValueError, eh.k_points, np.zeros((4, 2), 'c16'), 'k', 2)

    def test_set_hopping_kspace(self):
        eh.set_hopping_kspace([{'i': 0, 'j': 1, 'R': (0, 0), 't': 1.}], 2, 2)
        self.assertRaises(TypeError, eh.set_hopping_kspace, 0, 2, 2)
        self.assertRaises(TypeError, eh.set_hopping_kspace, [0], 2, 2)
        self.assertRaises(KeyError, eh.set_hopping_kspace, [{'i': 0}], 2, 2)
        self.assertRaises(TypeError, eh.set_hopping_kspace,
                                    [{'i': 0., 'j': 1, 'R': (0, 0), 't': 1.}], 2, 2)
        self.assertRaises(ValueError, eh.set_hopping_kspace,
                                    [{'i': 0, 'j': 5, 'R': (0, 0), 't': 1.}], 2, 2)
        self.assertRaises(ValueError, eh.set_hopping_kspace,
                                    [{'i': 0, 'j': 1, 'R': (0,), 't': 1.}], 2, 2)
        self.assertRaises(TypeError, eh.set_hopping_kspace,
                                    [{'i': 0, 'j': 1, 'R': (0., 0), 't': 1.}], 2, 2)
        self.assertRaises(ValueError, eh.set_hopping_kspace,
                                    [{'i': 0, 'j': 0, 'R': (0, 0), 't': 1.}], 2, 2)
        self.assertRaises(TypeError, eh.set_hopping_kspace,
                                    [{'i': 0, 'j': 1, 'R': (0, 0), 't': 'a'}], 2, 2)

    def test_set_onsite_kspace(self):
        eh.set_onsite_kspace({'a': 1.}, ['a'])
        self.assertRaises(TypeError, eh.set_onsite_kspace, 0, ['a'])
        self.assertRaises(ValueError, eh.set_onsite_kspace, {'z': 1.}, ['a'])
        self.assertRaises(TypeError, eh.set_onsite_kspace, {'a': 'z'}, ['a'])

    def test_k_path_points(self):
        eh.k_path_points([(0., 0.), (1., 1.)], 2)
        self.assertRaises(TypeError, eh.k_path_points, 0, 2)
        self.assertRaises(ValueError, eh.k_path_points, [(0., 0.)], 2)

    def test_symmetry_algebra(self):
        eh.symmetry_algebra(np.eye(2), 1j * np.eye(2), 1e-8)  # a phase
        self.assertRaises(ValueError, eh.symmetry_algebra, np.eye(2), np.diag([1., -1.]), 1e-8)

    def test_nk(self):
        eh.nk(10, 2)
        eh.nk((3, 4), 2)
        self.assertRaises(TypeError, eh.nk, 1.5, 2)
        self.assertRaises(ValueError, eh.nk, 0, 2)
        self.assertRaises(TypeError, eh.nk, [3, 4], 2)
        self.assertRaises(ValueError, eh.nk, (3,), 2)
        self.assertRaises(ValueError, eh.nk, (3, 0), 2)


class TestDosChecks(unittest.TestCase):
    def test_dos_kernel(self):
        eh.dos_kernel('gaussian')
        eh.dos_kernel('lorentzian')
        self.assertRaises(TypeError, eh.dos_kernel, 0)
        self.assertRaises(ValueError, eh.dos_kernel, 'z')


class TestExceptionalChecks(unittest.TestCase):
    def test_ham_model(self):
        from tbkit.kspace import KSpace
        import tbkit.lattices as lattices
        eh.ham_model(KSpace(lattices.square()), KSpace)
        eh.ham_model(lambda p: np.eye(2), KSpace)
        self.assertRaises(ValueError, eh.ham_model, KSpace(lattices.chain()), KSpace)
        self.assertRaises(TypeError, eh.ham_model, 1., KSpace)

    def test_ham_matrix(self):
        eh.ham_matrix(np.eye(2))
        self.assertRaises(ValueError, eh.ham_matrix, np.ones(2))
        self.assertRaises(ValueError, eh.ham_matrix, np.ones((2, 3)))
        self.assertRaises(ValueError, eh.ham_matrix, np.array([[np.nan]]))

    def test_loop(self):
        eh.loop(lambda s: (s, s))
        eh.loop([(0., 0.), (1., 0.), (0., 1.)])
        self.assertRaises(TypeError, eh.loop, 1.)
        self.assertRaises(TypeError, eh.loop, 'abc')
        self.assertRaises(ValueError, eh.loop, [(0., 0.), (1., 0.)])
        self.assertRaises(ValueError, eh.loop, [(0., 0., 0.)] * 3)
        eh.loop_point(np.zeros(2))
        self.assertRaises(ValueError, eh.loop_point, np.zeros(3))
        self.assertRaises(ValueError, eh.loop_point, np.array([np.inf, 0.]))
        eh.closed_loop(np.eye(2), np.eye(2))
        self.assertRaises(ValueError, eh.closed_loop, np.eye(2), 2 * np.eye(2))

    def test_bands(self):
        eh.band_pair((0, 1), 2)
        self.assertRaises(TypeError, eh.band_pair, 0, 2)
        self.assertRaises(TypeError, eh.band_pair, (0, 1.), 2)
        self.assertRaises(ValueError, eh.band_pair, (1, 1), 2)
        self.assertRaises(ValueError, eh.band_pair, (0, 2), 2)
        eh.band_index(1, 2)
        self.assertRaises(TypeError, eh.band_index, 1., 2)
        self.assertRaises(ValueError, eh.band_index, 2, 2)

    def test_failures(self):
        self.assertRaises(ValueError, eh.tracking, np.zeros(2))
        self.assertRaises(ValueError, eh.winding_path, np.zeros(2))
        eh.discriminant_nonzero(1.)
        self.assertRaises(ValueError, eh.discriminant_nonzero, 0.)

    def test_line_gap(self):
        eh.gap_kind('real')
        eh.gap_kind('imaginary')
        self.assertRaises(ValueError, eh.gap_kind, 'point')
        for kind in ('LR', 'RL', 'RR', 'LL'):
            eh.biorthogonal_kind(kind)
        self.assertRaises(ValueError, eh.biorthogonal_kind, 'RLR')
        keys = np.array([[-1., 1., 2.], [-0.5, 0.8, 3.]])
        eh.line_gap(keys, [0], 'real')
        eh.line_gap(keys, [0, 1], 'imaginary')
        overlapping = np.array([[-1., 1., 2.], [1.2, 1.5, 3.]])  # band 0 reaches 1.2 > 1
        self.assertRaises(ValueError, eh.line_gap, overlapping, [0], 'imaginary')
        self.assertRaises(ValueError, eh.line_gap, overlapping, [1], 'real')
        en = np.array([[-1., 1.], [1.1, -0.9]]).reshape(1, 2, 2) + 0j
        eh.band_continuity(np.array([[-1., 1.], [-0.9, 1.1]]).reshape(1, 2, 2) + 0j, [0])
        self.assertRaises(ValueError, eh.band_continuity, en, [0])  # label 0 jumps from -1 to 1.1
        eh.no_overlap([])
        self.assertRaises(ValueError, eh.no_overlap, [(0, 1, np.zeros(2), 0.1)])




class TestHallChecks(unittest.TestCase):
    def test_fermi_energies(self):
        eh.fermi_energies(0.)
        eh.fermi_energies([0, 1])
        self.assertRaises(TypeError, eh.fermi_energies, 'a')
        self.assertRaises(TypeError, eh.fermi_energies, 1j)
        self.assertRaises(ValueError, eh.fermi_energies, [])
        self.assertRaises(ValueError, eh.fermi_energies, [0., np.inf])

    def test_hermitian_model(self):
        eh.hermitian_model(True)
        self.assertRaises(ValueError, eh.hermitian_model, False)

    def test_k_fixed_hall(self):
        eh.k_fixed_hall(None, 2)
        eh.k_fixed_hall(None, 3)
        eh.k_fixed_hall(0.5, 3, False)
        self.assertRaises(TypeError, eh.k_fixed_hall, 'a', 3)
        self.assertRaises(ValueError, eh.k_fixed_hall, None, 3, False)

    def test_spin_axis(self):
        eh.spin_axis('z')
        self.assertRaises(ValueError, eh.spin_axis, 'w')

    def test_refine_fraction(self):
        eh.refine_fraction(1.)
        self.assertRaises(TypeError, eh.refine_fraction, 'a')
        self.assertRaises(ValueError, eh.refine_fraction, 0.)
        self.assertRaises(ValueError, eh.refine_fraction, 1.5)

    def test_path(self):
        eh.path_parameter('phi')
        self.assertRaises(TypeError, eh.path_parameter, None)
        eh.path_values([0, 1])
        eh.path_values([1., 0.])
        self.assertRaises(TypeError, eh.path_values, ['a', 'b'])
        self.assertRaises(TypeError, eh.path_values, [[0., 1.]])
        self.assertRaises(ValueError, eh.path_values, [0.])
        self.assertRaises(ValueError, eh.path_values, [0., np.nan])
        self.assertRaises(ValueError, eh.path_values, [0., 1., 1.])
        eh.path_gap(0.1, 'phi', 0.)
        self.assertRaises(ValueError, eh.path_gap, 0., 'phi', 0.)

    def test_velocity(self):
        eh.velocity(np.eye(3), 3, 'vx')
        eh.velocity(sparse.identity(3), 3, 'vx')
        self.assertRaises(ValueError, eh.velocity, np.eye(2), 3, 'vx')
        self.assertRaises(ValueError, eh.velocity, [1.], 3, 'vx')

    def test_positive_overlap(self):
        eh.positive_overlap(0.1)
        self.assertRaises(ValueError, eh.positive_overlap, 0.)

class TestFloquetChecks(unittest.TestCase):
    def test_branch_cut(self):
        eh.branch_cut(None)
        eh.branch_cut(1.)
        eh.branch_cut(np.float64(-2.))
        self.assertRaises(TypeError, eh.branch_cut, 'a')
        self.assertRaises(TypeError, eh.branch_cut, True)

    def test_durations(self):
        eh.durations([0.2, 0.3], 2)
        eh.durations(np.array([1., 2.]), 2)
        self.assertRaises(TypeError, eh.durations, 1., 1)
        self.assertRaises(ValueError, eh.durations, [1.], 2)
        self.assertRaises(TypeError, eh.durations, ['a'], 1)
        self.assertRaises(ValueError, eh.durations, [0.], 1)

    def test_step_models(self):
        from tbkit.kspace import KSpace
        from tbkit.system import System
        import tbkit.lattices as lattices
        ks = KSpace(lattices.square())
        self.assertEqual(eh.step_models([ks, ks], KSpace, System), 'kspace')
        self.assertEqual(eh.step_models([np.eye(2)], KSpace, System), 'matrix')
        self.assertRaises(TypeError, eh.step_models, [], KSpace, System)
        self.assertRaises(TypeError, eh.step_models, np.eye(2), KSpace, System)
        self.assertRaises(TypeError, eh.step_models, [ks, 1.], KSpace, System)
        self.assertRaises(ValueError, eh.step_models, [ks, KSpace(lattices.honeycomb())], KSpace, System)
        lossy = KSpace(lattices.square())
        lossy.set_onsite({'a': 1j})
        self.assertRaises(ValueError, eh.step_models, [lossy], KSpace, System)
        overlap = KSpace(lattices.square())
        overlap.set_overlap([{'i': 0, 'j': 0, 'R': (1, 0), 't': 0.1}])
        self.assertRaises(ValueError, eh.step_models, [overlap], KSpace, System)

    def test_step_matrices(self):
        eh.step_matrices([np.eye(2), np.eye(2)])
        self.assertRaises(TypeError, eh.step_matrices, [])
        self.assertRaises(ValueError, eh.step_matrices, [np.eye(2), np.eye(3)])
        self.assertRaises(ValueError, eh.step_matrices, [np.ones((2, 3))])
        self.assertRaises(ValueError, eh.step_matrices, [np.array([[0., 1.], [0., 0.]])])

    def test_drive_matrix(self):
        eh.drive_matrix(np.eye(2), 2)
        self.assertRaises(ValueError, eh.drive_matrix, np.eye(3), 2)
        self.assertRaises(ValueError, eh.drive_matrix, np.array([[0., 1j], [1j, 0.]]), 2)

    def test_time_in_period(self):
        eh.time_in_period(None, 1.)
        eh.time_in_period(0.5, 1.)
        self.assertRaises(TypeError, eh.time_in_period, 'a', 1.)
        self.assertRaises(ValueError, eh.time_in_period, 1.5, 1.)

    def test_nk_min(self):
        eh.nk_min((4, 8), 4)
        self.assertRaises(ValueError, eh.nk_min, (3, 8), 4)


class TestModelBuilding(unittest.TestCase):
    '''Neighbour-order hoppings in k-space, bridges, tbkit.io.'''

    def test_hopping_form(self):
        self.assertTrue(eh.hopping_form([{'n': 1, 't': 1.}]))
        self.assertFalse(eh.hopping_form([{'i': 0, 'j': 0, 'R': (1,), 't': 1.}]))
        self.assertFalse(eh.hopping_form([]))
        self.assertRaises(TypeError, eh.hopping_form, {'n': 1})
        self.assertRaises(TypeError, eh.hopping_form, [1])
        self.assertRaises(ValueError, eh.hopping_form,
                                  [{'n': 1, 't': 1.}, {'i': 0, 'j': 0, 'R': (1,), 't': 1.}])

    def test_set_hopping_neighbours(self):
        eh.set_hopping_neighbours([{'n': 1, 'ang': 0, 'tag': 'ab', 't': 1j}])
        eh.set_hopping_neighbours([{'n': 1, 't': np.eye(2)}], spin=True)
        self.assertRaises(KeyError, eh.set_hopping_neighbours, [{'n': 1}])
        self.assertRaises(KeyError, eh.set_hopping_neighbours, [{'n': 1, 't': 1., 'R': (0,)}])
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': 1., 't': 1.}])
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': True, 't': 1.}])
        self.assertRaises(ValueError, eh.set_hopping_neighbours, [{'n': 0, 't': 1.}])
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': 1, 't': 'a'}])
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': 1, 't': np.eye(3)}], True)
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': 1, 't': 1., 'ang': '0'}])
        self.assertRaises(ValueError, eh.set_hopping_neighbours, [{'n': 1, 't': 1., 'ang': 180.}])
        self.assertRaises(TypeError, eh.set_hopping_neighbours, [{'n': 1, 't': 1., 'tag': 1}])
        self.assertRaises(ValueError, eh.set_hopping_neighbours, [{'n': 1, 't': 1., 'tag': 'a'}])

    def test_shell_angle(self):
        eh.shell_angle(30., np.array([30., 90.]))
        eh.shell_angle(-150., np.array([30., 90.]))
        self.assertRaises(ValueError, eh.shell_angle, 45., np.array([30., 90.]))

    def test_neighbour_hoppings_errors(self):
        from tbkit import lattices
        from tbkit.kspace import KSpace
        from tbkit.neighbours import neighbour_hoppings, neighbour_bonds, neighbour_shells
        lat = lattices.honeycomb()
        self.assertRaises(TypeError, neighbour_shells, 'lat', 1)
        self.assertRaises(ValueError, neighbour_shells, lat, 0)
        self.assertRaises(ValueError, neighbour_bonds, lat, 0)
        self.assertRaises(ValueError, neighbour_hoppings, lat, [{'n': 1, 'ang': 45., 't': 1.}])
        self.assertRaises(ValueError, neighbour_hoppings, lat, [{'n': 1, 'tag': 'aa', 't': 1.}])
        self.assertRaises(TypeError, neighbour_hoppings, lat, [{'n': 1, 't': 1.}], spin=1)
        self.assertRaises(TypeError, neighbour_hoppings, lat, [{'n': 1, 't': 1.}], hermitian=1)
        ks = KSpace(lat)
        self.assertRaises(ValueError, ks.set_hopping, [{'n': 1, 't': 1.}, {'i': 0, 'j': 1, 'R': (0, 0), 't': 1.}])
        self.assertRaises(TypeError, ks.set_hopping, [{'n': 1, 't': 1.}], hermitian=1)
        self.assertRaises(ValueError, ks.set_overlap, [{'n': 1, 'tag': 'aa', 't': 0.1}])

    def test_bridges(self):
        eh.lattice_sites(np.array([1, 1]))
        self.assertRaises(ValueError, eh.lattice_sites, np.array([1, 0]))
        self.assertRaises(ValueError, eh.lattice_sites, np.array([2, 1]))
        eh.translation_invariant(1e-12, 1e-9)
        self.assertRaises(ValueError, eh.translation_invariant, 1e-3, 1e-9)
        eh.torus_range(np.array([[1, -1]]), np.array([3, 4]))
        self.assertRaises(ValueError, eh.torus_range, np.array([[0, -2]]), np.array([3, 4]))
        self.assertRaises(ValueError, eh.torus_range, np.array([[0, 0]]), np.array([2, 4]))
        eh.spinless(False)
        self.assertRaises(ValueError, eh.spinless, True)
        eh.not_orbital_system(1, str)
        self.assertRaises(TypeError, eh.not_orbital_system, 'a', str)

    def test_io(self):
        import pathlib
        eh.saveable_model(1, int, float, complex, str)
        self.assertRaises(TypeError, eh.saveable_model, 'a', int, float, complex, str)
        self.assertRaises(TypeError, eh.saveable_model, [], int, float, complex, str)
        eh.file_path('a.npz', 'path')
        eh.file_path(pathlib.Path('a.npz'), 'path')
        self.assertRaises(TypeError, eh.file_path, 1, 'path')

        class Archive(dict):
            files = property(lambda self: list(self))
        eh.model_archive(Archive(format=np.array('f'), version=np.array(1)), 'f', 1)
        self.assertRaises(ValueError, eh.model_archive, Archive(), 'f', 1)
        self.assertRaises(ValueError, eh.model_archive, Archive(format=np.array('g')), 'f', 1)
        self.assertRaises(ValueError, eh.model_archive, Archive(format=np.array('f'), version=np.array(2)), 'f', 1)

    def test_wannier90(self):
        eh.hr_header(['1', '2', '1', '2'])
        self.assertRaises(ValueError, eh.hr_header, ['1'])
        self.assertRaises(ValueError, eh.hr_header, ['1', '2', '1', '0'])
        eh.hr_body(14, 2, 1)
        self.assertRaises(ValueError, eh.hr_body, 13, 2, 1)
        eh.hr_blocks(True)
        self.assertRaises(ValueError, eh.hr_blocks, False)
        eh.win_block(True)
        self.assertRaises(ValueError, eh.win_block, False)
        eh.win_cell([['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']])
        self.assertRaises(ValueError, eh.win_cell, [['1', '0', '0']])
        eh.centres_count(2, 2)
        self.assertRaises(ValueError, eh.centres_count, 1, 2)
        eh.wannier_dim(2)
        self.assertRaises(ValueError, eh.wannier_dim, True)
        eh.win_given('a.win')
        self.assertRaises(ValueError, eh.win_given, None)
        eh.layer_cell(np.eye(3), 2)
        eh.layer_cell(np.ones((3, 3)), 3)
        self.assertRaises(ValueError, eh.layer_cell, np.ones((3, 3)), 2)
        eh.wannier_prim_vec([(1., 0.), (0., 1.)], 2)
        self.assertRaises(ValueError, eh.wannier_prim_vec, [(1., 0.), (0., 1.)], 3)
        eh.wannier_positions((2, 3), 2, 2)
        self.assertRaises(ValueError, eh.wannier_positions, (2,), 2, 2)
        eh.wannier_tags(['a', 'b'], 2)
        self.assertRaises(TypeError, eh.wannier_tags, 'ab', 2)
        self.assertRaises(ValueError, eh.wannier_tags, ['a'], 2)
        eh.layer_hoppings(0., 1e-6)
        self.assertRaises(ValueError, eh.layer_hoppings, 1e-3, 1e-6)
        # _tb.dat files and Wannier90 output
        self.assertRaises(ValueError, eh.hr_header, ['x'], '_tb.dat')
        self.assertRaises(ValueError, eh.win_cell, [['1']], 'The cell')
        eh.tb_body(2 * (6 + 12), 2, 1)
        self.assertRaises(ValueError, eh.tb_body, 2 * (6 + 12) - 1, 2, 1)
        eh.tb_vectors(True)
        self.assertRaises(ValueError, eh.tb_vectors, False)
        eh.tb_origin(1)
        self.assertRaises(ValueError, eh.tb_origin, 0)
        self.assertRaises(ValueError, eh.tb_origin, 2)
        eh.wannier_export_dim(2, 2)
        eh.wannier_export_dim(3, 3)
        self.assertRaises(ValueError, eh.wannier_export_dim, 1, 2)
        self.assertRaises(ValueError, eh.wannier_export_dim, 2, 3)
        eh.no_position_elements(False, 'f')
        self.assertRaises(ValueError, eh.no_position_elements, True, 'f')

    def test_interop(self):
        eh.site_tags(['a', 'Mo'], 2)
        self.assertRaises(TypeError, eh.site_tags, 'ab', 2)
        self.assertRaises(TypeError, eh.site_tags, ['a', 1], 2)
        self.assertRaises(ValueError, eh.site_tags, ['a'], 2)
        self.assertRaises(ValueError, eh.site_tags, ['a', 'abcdefghi'], 2)
        eh.ase_periodic([True, False, False])
        self.assertRaises(ValueError, eh.ase_periodic, [False] * 3)
        eh.ase_space_dim(2, True)
        eh.ase_space_dim(3, False)
        self.assertRaises(ValueError, eh.ase_space_dim, 1, True)
        self.assertRaises(ValueError, eh.ase_space_dim, 2, False)
        eh.chemical_symbols(['C', 'C'], ['X', 'C'])
        self.assertRaises(ValueError, eh.chemical_symbols, ['a'], ['X', 'C'])
        eh.pythtb_periodic(1)
        self.assertRaises(ValueError, eh.pythtb_periodic, 0)
        eh.numeric_terms([1., 2j, np.eye(2)], 'PythTB')
        self.assertRaises(ValueError, eh.numeric_terms, ['t'], 'PythTB')
        self.assertRaises(ValueError, eh.numeric_terms, [abs], 'PythTB')
        eh.pybinding_aliases([True, True])
        self.assertRaises(ValueError, eh.pybinding_aliases, [True, False])
        eh.pybinding_spin([2, 2])
        self.assertRaises(ValueError, eh.pybinding_spin, [2, 1])
        eh.kwant_ham(3, 3)
        self.assertRaises(ValueError, eh.kwant_ham, 0, 3)
        eh.hermitian_matrix(sparse.csr_matrix(np.eye(2)), [(np.eye(2), None, None, None)])
        eh.hermitian_matrix(sparse.csr_matrix((2, 2)))
        self.assertRaises(ValueError, eh.hermitian_matrix, sparse.csr_matrix(np.eye(2, k=1)))
        self.assertRaises(ValueError, eh.hermitian_matrix, sparse.csr_matrix(np.eye(2)), [(np.eye(2, k=1),)])
        finite = types.SimpleNamespace(hamiltonian_submatrix=None, sites=[])
        eh.kwant_finite(finite)
        self.assertRaises(TypeError, eh.kwant_finite, types.SimpleNamespace(sites=[]))
        self.assertRaises(TypeError, eh.kwant_finite, types.SimpleNamespace(cell_size=1, **vars(finite)))
        eh.kwant_orbitals(2, 2)
        self.assertRaises(ValueError, eh.kwant_orbitals, 1, 2)



class TestAnalysisPlotting(unittest.TestCase):
    def test_dos_validators(self):
        for kernel in ('gaussian', 'lorentzian', 'tetrahedron'):
            eh.kspace_dos_kernel(kernel)
        self.assertRaises(TypeError, eh.kspace_dos_kernel, 1)
        self.assertRaises(ValueError, eh.kspace_dos_kernel, 'box')
        eh.mesh_energies(np.zeros((3, 3, 2)))
        self.assertRaises(ValueError, eh.mesh_energies, np.zeros(3))
        self.assertRaises(ValueError, eh.mesh_energies, np.zeros((0, 2)))
        eh.increasing_grid([0., 1.], 'e_grid')
        for grid in ([0.], [1., 0.], [[0., 1.]], [0., 1j]):
            self.assertRaises(ValueError, eh.increasing_grid, grid, 'e_grid')

    def test_projector(self):
        tags = np.array(['a', 'b'])
        for proj in (0, [0, 1], 'a', np.eye(2)):
            eh.projector(proj, 2, tags)
        self.assertRaises(ValueError, eh.projector, 'c', 2, tags)
        self.assertRaises(TypeError, eh.projector, 0.5, 2, tags)
        self.assertRaises(TypeError, eh.projector, [], 2, tags)
        self.assertRaises(ValueError, eh.projector, [0, 0], 2, tags)
        self.assertRaises(ValueError, eh.projector, 2, 2, tags)
        self.assertRaises(ValueError, eh.projector, np.eye(3), 2, tags)
        self.assertRaises(ValueError, eh.projector, np.triu(np.ones((2, 2))), 2, tags)

    def test_weights_contours_lattices(self):
        eh.band_weights(np.zeros((3, 2)), (3, 2))
        self.assertRaises(ValueError, eh.band_weights, np.zeros((2, 3)), (3, 2))
        self.assertRaises(ValueError, eh.band_weights, np.zeros((3, 2), complex), (3, 2))
        self.assertRaises(ValueError, eh.band_weights, np.full((3, 2), np.nan), (3, 2))
        eh.weight_style('color')
        eh.weight_style('size')
        self.assertRaises(ValueError, eh.weight_style, 'fat')
        eh.contour_found(3, 0.)
        self.assertRaises(ValueError, eh.contour_found, 0, 0.)
        eh.bravais_lattice(['X'], 3)
        self.assertRaises(ValueError, eh.bravais_lattice, None, 3)

    def test_cubic_path(self):
        pts = {'G': (0, 0, 0), 'X': (0, 1, 0)}
        eh.cubic_path(pts, ['G', 'X'], None)
        eh.cubic_path(pts, ('G', 'X'), np.eye(3))
        self.assertRaises(TypeError, eh.cubic_path, [(0, 0, 0)], ['G', 'X'], None)
        self.assertRaises(ValueError, eh.cubic_path, {'G': (0, 0)}, ['G', 'G'], None)
        self.assertRaises(ValueError, eh.cubic_path, {'G': (0, 1j, 0)}, ['G', 'G'], None)
        self.assertRaises(ValueError, eh.cubic_path, {'G': (0, np.nan, 0)}, ['G', 'G'], None)
        self.assertRaises(ValueError, eh.cubic_path, pts, ['G'], None)
        self.assertRaises(ValueError, eh.cubic_path, pts, 'GX', None)
        self.assertRaises(ValueError, eh.cubic_path, pts, ['G', 'Y'], None)
        self.assertRaises(ValueError, eh.cubic_path, pts, ['G', 'X'], np.eye(2))
        self.assertRaises(ValueError, eh.cubic_path, pts, ['G', 'X'], 2 * np.eye(3))


class TestContinuumChecks(unittest.TestCase):

    def test_sympy_and_types(self):
        eh.sympy_module(unittest)
        self.assertRaises(ImportError, eh.sympy_module, None)
        eh.continuum_type('k_x', (str,))
        self.assertRaises(TypeError, eh.continuum_type, 1., (str,))
        eh.continuum_parsed(None, 'k_x')
        self.assertRaises(ValueError, eh.continuum_parsed, SyntaxError('bad'), 'k_x +')

    def test_shape_symbols_dim(self):
        eh.continuum_square((2, 2))
        for shape in ((2, 3), (0, 0), (2,)):
            self.assertRaises(ValueError, eh.continuum_square, shape)
        eh.continuum_symbols({'k_x', 'M', 'B'})
        for names in ({'k_x', 'x'}, {'a'}, {'site_i'}, {'1M'}):
            self.assertRaises(ValueError, eh.continuum_symbols, names)
        eh.continuum_dim(2, [0, 1])
        eh.continuum_dim(3, [])
        self.assertRaises(TypeError, eh.continuum_dim, 2., [0])
        self.assertRaises(ValueError, eh.continuum_dim, 4, [0])
        self.assertRaises(ValueError, eh.continuum_dim, 1, [0, 1])

    def test_polynomial_tags_spacing(self):
        eh.continuum_polynomial((0, 0), True)
        self.assertRaises(ValueError, eh.continuum_polynomial, (0, 0), False)
        eh.continuum_tags(None, 52)
        eh.continuum_tags('ab', 2)
        eh.continuum_tags(['a', 'b'], 2)
        self.assertRaises(ValueError, eh.continuum_tags, None, 53)
        self.assertRaises(TypeError, eh.continuum_tags, 3, 2)
        self.assertRaises(TypeError, eh.continuum_tags, ['a', 1], 2)
        self.assertRaises(ValueError, eh.continuum_tags, 'abc', 2)
        self.assertRaises(ValueError, eh.continuum_tags, ['a', ''], 2)
        eh.continuum_spacing(0.5)
        self.assertRaises(ValueError, eh.continuum_spacing, 0.3)


class TestWannierChecks(unittest.TestCase):

    def test_trial_orbitals(self):
        eh.trial_orbitals([0, 2], 3, 2)
        eh.trial_orbitals(np.ones((3, 2)), 3, 2)
        eh.trial_orbitals([0], 3, 2)  # fewer than the bands: disentanglement
        eh.trial_orbitals(np.ones((3, 1)), 3, 2)
        self.assertRaises(ValueError, eh.trial_orbitals, [0, 1, 2], 3, 2)
        self.assertRaises(ValueError, eh.trial_orbitals, [0, 3], 3, 2)
        self.assertRaises(ValueError, eh.trial_orbitals, np.ones((2, 2)), 3, 2)
        self.assertRaises(ValueError, eh.trial_orbitals, np.ones((3, 3)), 3, 2)
        self.assertRaises(ValueError, eh.trial_orbitals, np.ones(3), 3, 2)
        self.assertRaises(TypeError, eh.trial_orbitals, 'ab', 3, 2)
        self.assertRaises(TypeError, eh.trial_orbitals, [[0], [1, 2]], 3, 2)

    def test_isolated_bands_and_projection(self):
        en = np.array([[0., 1., 2.], [0., 1., 1.]])
        eh.isolated_bands(en, [0])
        self.assertRaises(ValueError, eh.isolated_bands, en, [1])
        self.assertRaises(ValueError, eh.isolated_bands, en, [2])
        eh.projection(0.1)
        self.assertRaises(ValueError, eh.projection, 0.)

    def test_disentanglement_windows(self):
        eh.energy_window((-1, 2.), 'window')
        self.assertRaises(TypeError, eh.energy_window, [-1., 2.], 'window')
        self.assertRaises(TypeError, eh.energy_window, (-1., 2., 3.), 'window')
        self.assertRaises(TypeError, eh.energy_window, (True, 2.), 'window')
        self.assertRaises(TypeError, eh.energy_window, (-1., 2j), 'window')
        self.assertRaises(ValueError, eh.energy_window, (2., 2.), 'frozen')
        eh.frozen_window((-1., 0.), (-1., 2.))
        self.assertRaises(ValueError, eh.frozen_window, (-2., 0.), (-1., 2.))
        self.assertRaises(ValueError, eh.frozen_window, (0., 3.), (-1., 2.))
        eh.window_states(3, 2, 2)
        self.assertRaises(ValueError, eh.window_states, 1, 0, 2)
        self.assertRaises(ValueError, eh.window_states, 4, 3, 2)


class TestMeanFieldChecks(unittest.TestCase):
    def test_scf_method(self):
        eh.scf_method('fast')
        eh.scf_method('linear')
        self.assertRaises(ValueError, eh.scf_method, 'anderson')

    def test_hartree_fock(self):
        eh.spinless_model(False)
        self.assertRaises(ValueError, eh.spinless_model, True)
        eh.spinless_interaction(np.zeros(2), False)
        eh.spinless_interaction(np.ones(2), True)
        self.assertRaises(ValueError, eh.spinless_interaction, np.ones(2), False)
        eh.spin_magnetization(True)
        self.assertRaises(ValueError, eh.spin_magnetization, False)
        eh.one_start(None, (1, 2))
        eh.one_start(1, (None, None))
        self.assertRaises(ValueError, eh.one_start, 1, (None, 2))

    def test_filling(self):
        eh.mesh_electrons(0.5, 4)
        self.assertRaises(ValueError, eh.mesh_electrons, 0.5, 3)
        eh.partial_filling(0.5, 2)
        for n in (0, 2):
            self.assertRaises(ValueError, eh.partial_filling, n, 2)

    def test_interactions(self):
        bond = {'i': 0, 'j': 1, 'R': (1,), 't': 1.}
        eh.bond_interactions([bond], 2, 1)
        self.assertRaises(TypeError, eh.bond_interactions, [{**bond, 't': 1j}], 2, 1)
        self.assertRaises(ValueError, eh.bond_interactions, [{**bond, 't': np.nan}], 2, 1)
        eh.screening('gates')
        self.assertRaises(ValueError, eh.screening, 'metal')
        eh.distinct_sites(np.array([1., 2.]))
        self.assertRaises(ValueError, eh.distinct_sites, np.array([0., 2.]))


class TestScalingChecks(unittest.TestCase):
    def test_level_window(self):
        eh.level_window(np.arange(10.), 0.4)
        self.assertRaises(TypeError, eh.level_window, np.arange(10.), '0.4')
        for window in (0., 1.5):
            self.assertRaises(ValueError, eh.level_window, np.arange(10.), window)
        for energies in (np.array(1.), np.arange(10.) * 1j, np.array(['a'] * 10), np.full(10, np.nan), np.arange(4.)):
            self.assertRaises(ValueError, eh.level_window, energies, 0.4)

    def test_bootstrap(self):
        eh.bootstrap(2, 0.95)
        self.assertRaises(TypeError, eh.bootstrap, 2.5, 0.95)
        self.assertRaises(ValueError, eh.bootstrap, 1, 0.95)
        self.assertRaises(TypeError, eh.bootstrap, 2, '0.95')
        self.assertRaises(ValueError, eh.bootstrap, 2, 1.)

    def test_scaling_data(self):
        sizes, disorder, values = np.array([[4], [6]]), np.arange(5.), np.ones((2, 5))
        out = eh.scaling_data(sizes, disorder, values, 0.1, 9, 2)
        self.assertEqual([a.shape for a in out], [(10,)] * 4)
        for bad in ((-sizes, disorder, values, 0.1), (sizes, disorder, values, 0.), (sizes, disorder * 1j, values, 0.1),
                    (sizes, disorder, values * np.nan, 0.1), (sizes, disorder, np.full((2, 5), 'a'), 0.1),
                    (sizes, disorder, np.ones((5, 2)), 0.1), (sizes * 0 + 4, disorder, values, 0.1),
                    (sizes, disorder * 0, values, 0.1)):
            self.assertRaises(ValueError, eh.scaling_data, *bad, 9, 2)
        self.assertRaises(ValueError, eh.scaling_data, sizes, disorder, values, 0.1, 10, 2)
        self.assertRaises(ValueError, eh.scaling_data, sizes, disorder, values, 0.1, 9, 3)


if __name__ == '__main__':
    unittest.main()
