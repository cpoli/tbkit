import unittest

import numpy as np
from scipy.integrate import trapezoid

import tbkit.dos as dos


class TestDos(unittest.TestCase):
    '''
    Unittest of module **dos**.
    '''
    def test_errors(self):
        self.assertRaises(ValueError, dos.density_of_states, np.array([]))
        self.assertRaises(TypeError, dos.density_of_states, np.array([1.]), broadening='a')
        self.assertRaises(ValueError, dos.density_of_states, np.array([1.]), broadening=-1.)
        self.assertRaises(TypeError, dos.density_of_states, np.array([1.]), kernel=0)
        self.assertRaises(ValueError, dos.density_of_states, np.array([1.]), kernel='z')
        self.assertRaises(ValueError, dos.density_of_states, np.array([1.]), e_grid=np.array([]))

    def test_normalization_gaussian(self):
        rng = np.random.default_rng(0)
        energies = rng.uniform(-2., 2., 500)
        e_grid, rho = dos.density_of_states(energies, broadening=0.1)
        self.assertTrue(np.isclose(trapezoid(rho, e_grid), len(energies), rtol=1e-3))

    def test_normalization_lorentzian(self):
        rng = np.random.default_rng(1)
        energies = rng.uniform(-2., 2., 500)
        e_grid, rho = dos.density_of_states(energies, broadening=0.1, kernel='lorentzian',
                                                                  e_grid=np.linspace(-20., 20., 4001))
        self.assertTrue(np.isclose(trapezoid(rho, e_grid), len(energies), rtol=1e-2))

    def test_single_level_peak(self):
        e_grid, rho = dos.density_of_states(np.array([0.]), broadening=0.2,
                                                                  e_grid=np.linspace(-2., 2., 401))
        self.assertEqual(e_grid[np.argmax(rho)], 0.)

    def test_complex_input_uses_real_part(self):
        e_grid1, rho1 = dos.density_of_states(np.array([1., -1.]), broadening=0.2)
        e_grid2, rho2 = dos.density_of_states(np.array([1.+5j, -1.-5j]), broadening=0.2)
        self.assertTrue(np.allclose(e_grid1, e_grid2))
        self.assertTrue(np.allclose(rho1, rho2))

    def test_gaussian_uniform_grid_matches_dense_sum(self):
        # the uniform-grid paths (series in the offset for fine grids, one
        # offset at a time for coarse ones) agree with the plain sum, for
        # increasing and decreasing grids and levels beyond them
        rng = np.random.default_rng(2)
        energies = rng.uniform(-3., 3., 400)
        for e_grid in (np.linspace(-2., 2.5, 91), np.linspace(2.5, -2., 91)):
            for broadening in (0.004, 0.02, 0.05, 0.3):
                _, rho = dos.density_of_states(energies, e_grid, broadening)
                diff = e_grid[:, None] - energies[None, :]
                ref = np.exp(-diff ** 2 / (2 * broadening ** 2)).sum(axis=1) / (
                    broadening * np.sqrt(2 * np.pi))
                self.assertLess(np.abs(rho - ref).max(), 1e-12 * ref.max())

    def test_gaussian_other_grids_use_dense_sum(self):
        energies = np.array([-0.3, 0.1, 0.4])
        for e_grid in (np.array([-1., 0., 0.2, 1.]), np.array([0.5]), np.zeros(3)):
            _, rho = dos.density_of_states(energies, e_grid, 0.2)
            diff = e_grid[:, None] - energies
            ref = np.exp(-diff ** 2 / 0.08).sum(axis=1) / (0.2 * np.sqrt(2 * np.pi))
            self.assertEqual(rho.shape, e_grid.shape)
            self.assertLess(np.abs(rho - ref).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
