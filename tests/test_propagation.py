from tbkit.lattice import lattice
from tbkit.system import system
from tbkit.propagation import Propagation, propagation
import unittest
import numpy as np
import scipy.sparse as sparse
import matplotlib.pyplot as plt
from math import sqrt
from unittest import mock


PI = np.pi


def build_chain():
    unit_cell = [{'tag': 'a', 'r0': (0., 0.)},
                      {'tag': 'b', 'r0': (0.5, 0.5/sqrt(3))}]
    prim_vec = [(1, 0.),
                (np.cos(PI/3), np.sin(PI/3))]
    lat = lattice(unit_cell=unit_cell, prim_vec=prim_vec)
    n1, n2 = 2, 2
    lat.get_lattice(n1=n1, n2=n2)
    lat.remove_dangling()
    sys = system(lat=lat)
    sys.set_hopping([{'n': 1, 't': 1.}])
    sys.get_ham()
    return sys


def build_propagated(norm=True, steps=20):
    sys = build_chain()
    prop = Propagation(sys.lat)
    psi_init = np.zeros(sys.lat.sites, 'c16')
    psi_init[0] = 1.
    prop.get_propagation(sys.ham, psi_init, steps=steps, dz=0.1, norm=norm)
    return prop


def draw_animation(ani):
    """
    Render the animation's first frame.

    A FuncAnimation that is garbage-collected without ever having been drawn
    warns ("Animation was deleted without rendering anything"), and the warning
    surfaces under whichever test happens to be running when the collection
    fires. Drawing the canvas fires the figure's draw_event, which starts the
    animation -- and actually runs the per-frame callback, which these tests
    otherwise never exercise.
    """
    ani._fig.canvas.draw()
    plt.close(ani._fig)


def build_dimer_propagated():
    unit_cell = [{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (1., 0.)}]
    prim_vec = [(2., 0.)]
    lat = lattice(unit_cell=unit_cell, prim_vec=prim_vec)
    lat.get_lattice(n1=1)
    sys = system(lat=lat)
    sys.set_hopping_manual({(0, 1): 1.})
    sys.get_ham()
    prop = Propagation(lat)
    psi_init = np.array([1., 0.], 'c16')
    prop.get_propagation(sys.ham, psi_init, steps=20, dz=0.1, norm=True)
    return prop


class TestPropagation(unittest.TestCase):
    '''
    Unittest of class **Propagation**.
    '''
    def tearDown(self):
        plt.close('all')

    def test_init_error(self):
        self.assertRaises(TypeError, Propagation, lat=0)

    def test_backward_compatible_alias(self):
        self.assertIs(propagation, Propagation)

    def test_get_propagation(self):
        prop = build_propagated(norm=True)
        self.assertEqual(prop.prop.shape, (prop.lat.sites, 20))
        prop2 = build_propagated(norm=False)
        self.assertEqual(prop2.prop.shape, (prop2.lat.sites, 20))

    def test_get_pumping(self):
        sys = build_chain()
        sys2 = build_chain()
        sys2.set_hopping([{'n': 1, 't': 2.}])
        sys2.get_ham()
        prop = Propagation(sys.lat)
        psi_init = np.zeros(sys.lat.sites, 'c16')
        psi_init[0] = 1.
        prop.get_pumping([sys.ham, sys2.ham], psi_init, steps=21, dz=0.1, norm=True)
        self.assertEqual(prop.prop.shape, (sys.lat.sites, 21))
        prop.get_pumping([sys.ham, sys2.ham], psi_init, steps=21, dz=0.1, norm=False)
        self.assertEqual(prop.prop.shape, (sys.lat.sites, 21))

    def test_sparse_crank_nicolson(self):
        # the sparse LU step is the dense (i - dz H/2)^-1 (i + dz H/2), also
        # for a non-Hermitian Hamiltonian and along a pumping cycle
        sys = build_chain()
        ham = (sys.ham + 0.1j * sparse.diags(np.arange(sys.lat.sites) % 2.)).tocsr()
        ham2 = 2. * sys.ham
        dz = 0.1
        eye = 1j * np.eye(sys.lat.sites)

        def step(h):
            h = np.asarray(h.todense() if hasattr(h, 'todense') else h)
            return np.linalg.solve(eye - 0.5 * dz * h, eye + 0.5 * dz * h)

        psi = np.zeros(sys.lat.sites, 'c16')
        psi[0] = 1.
        prop = Propagation(sys.lat)
        prop.get_propagation(ham, psi, steps=10, dz=dz)
        mat = step(ham)
        ref = [psi]
        for _ in range(9):
            ref.append(mat @ ref[-1])
        self.assertTrue(np.allclose(prop.prop, np.array(ref).T, atol=1e-12))
        prop.get_pumping([sys.ham, ham2], psi, steps=9, dz=dz, norm=False)
        delta = 3
        hams = [sys.ham] * (delta - 1) + [(1 - c) * sys.ham + c * ham2 for c in np.linspace(0, 1, delta)] \
            + [ham2] * (9 - 2 * delta)
        ref = [psi]
        for h in hams:
            ref.append(step(h) @ ref[-1])
        self.assertTrue(np.allclose(prop.prop, np.array(ref).T, atol=1e-12))

    def test_fast_paths_match_stepping(self):
        # the dense block path (sites <= steps), the sparse LU path, banded and
        # sparse-LU pumping steps all equal plain dense Crank-Nicolson stepping,
        # with and without renormalization, for a non-Hermitian Hamiltonian
        sys = build_chain()
        n = sys.lat.sites
        ham = (sys.ham + 0.1j * sparse.diags(np.arange(n) % 2.)).tocsr()
        ham2 = 2. * sys.ham
        dz, steps = 0.1, 40
        eye = 1j * np.eye(n)

        def step(h):
            h = h.toarray()
            return np.linalg.solve(eye - 0.5 * dz * h, eye + 0.5 * dz * h)

        def reference(hams, norm):
            ref = [psi]
            for h in hams:
                v = step(h) @ ref[-1]
                ref.append(v / np.linalg.norm(v) if norm else v)
            return np.array(ref).T

        psi = np.zeros(n, 'c16')
        psi[0] = 1.
        delta = steps // 3
        pump = [ham] * (delta - 1) + [(1 - c) * ham + c * ham2 for c in np.linspace(0, 1, delta)] \
            + [ham2] * (steps - 2 * delta)
        prop = Propagation(sys.lat)
        for dense_max, band_max in ((256, 64), (0, -1)):
            with mock.patch('tbkit.propagation._DENSE_MAX', dense_max), \
                    mock.patch('tbkit.propagation._BAND_MAX', band_max):
                for norm in (False, True):
                    prop.get_propagation(ham, psi, steps=steps, dz=dz, norm=norm)
                    self.assertTrue(np.allclose(prop.prop, reference([ham] * (steps - 1), norm), atol=1e-12))
                    prop.get_pumping([ham, ham2], psi, steps=steps, dz=dz, norm=norm)
                    self.assertTrue(np.allclose(prop.prop, reference(pump, norm), atol=1e-12))

    def test_chebyshev_windows_match_stepping(self):
        # Hermitian Hamiltonians above _DENSE_MAX_HERMITIAN go through
        # Chebyshev windows: several windows plus a partial one (dz = 1),
        # a multiple of the identity (one coefficient), and a step so large
        # that it falls back to sparse LU (after refining the nodes)
        sys = build_chain()
        n = sys.lat.sites
        ham = (sys.ham + sparse.diags(np.linspace(-0.5, 0.5, n))).tocsr()
        psi = np.zeros(n, 'c16')
        psi[0] = 2.
        eye = 1j * np.eye(n)
        prop = Propagation(sys.lat)
        with mock.patch('tbkit.propagation._DENSE_MAX_HERMITIAN', 0):
            for h, dz in ((ham, 1.), (ham, 0.1), (0.5 * sparse.identity(n, format='csr'), 1.), (ham, 5.)):
                u = np.linalg.solve(eye - 0.5 * dz * h.toarray(), eye + 0.5 * dz * h.toarray())
                for norm in (False, True):
                    ref = [psi / np.linalg.norm(psi) if norm else psi]
                    for _ in range(39):
                        v = u @ ref[-1]
                        ref.append(v / np.linalg.norm(v) if norm else v)
                    ref[0] = psi
                    prop.get_propagation(h, psi, steps=40, dz=dz, norm=norm)
                    self.assertTrue(np.allclose(prop.prop, np.array(ref).T, atol=1e-12))

    def test_single_step(self):
        prop = build_propagated(steps=1)
        self.assertTrue(np.allclose(prop.prop[:, 0], np.eye(prop.lat.sites)[0]))

    def test_prop_smooth_1d(self):
        prop = build_propagated()
        smooth = prop.prop_smooth_1d(prop.prop.real, a=10, no=4)
        func = np.exp(-10 * np.linspace(-0.5, 0.5, 4) ** 2)
        for i in range(prop.lat.sites):
            self.assertTrue(np.allclose(smooth[4*i: 4*(i+1)], np.outer(func, prop.prop.real[i])))

    def test_plt_propagation_1d(self):
        prop = build_propagated()
        for prop_type in ('real', 'imag', 'norm'):
            fig = prop.plt_propagation_1d(prop_type=prop_type)
            self.assertEqual(fig.__class__.__name__, 'Figure')
        fig2 = prop.plt_propagation_1d(figsize=(6, 4))
        self.assertEqual(fig2.__class__.__name__, 'Figure')

    def test_get_animation_posix(self):
        prop = build_propagated()
        for prop_type in ('real', 'imag', 'norm'):
            ani = prop.get_animation(prop_type=prop_type)
            self.assertEqual(ani.__class__.__name__, 'FuncAnimation')
            draw_animation(ani)

    def test_get_animation_non_posix(self):
        prop = build_propagated()
        # Patch the `os` reference as seen by `tbkit.propagation`, not the
        # real `os` module: patching the latter (`os.name`) is process-wide
        # for the duration of the `with` block, and matplotlib's font
        # manager -- invoked here via the colorbar's tick labels -- reads
        # the *real* `os.name` too, so it would try to build a WindowsPath
        # for a font file and crash with NotImplementedError on Linux/macOS.
        with mock.patch('tbkit.propagation.os') as mock_os:
            mock_os.name = 'nt'
            ani = prop.get_animation()
        self.assertEqual(ani.__class__.__name__, 'FuncAnimation')
        draw_animation(ani)

    def test_get_animation_nb(self):
        prop = build_propagated()
        ani = prop.get_animation_nb(prop_type='real')
        self.assertEqual(ani.__class__.__name__, 'FuncAnimation')
        # Force the (lazily-evaluated) per-frame callback to actually run.
        ani.to_jshtml()
        ani2 = prop.get_animation_nb(prop_type='norm')
        self.assertEqual(ani2.__class__.__name__, 'FuncAnimation')
        draw_animation(ani2)

    def test_plt_prop_dimer(self):
        prop = Propagation(build_chain().lat)
        self.assertRaises(Exception, prop.plt_prop_dimer)
        prop_dimer = build_dimer_propagated()
        fig = prop_dimer.plt_prop_dimer()
        self.assertEqual(fig.__class__.__name__, 'Figure')


if __name__ == '__main__':
    unittest.main()
