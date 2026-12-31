'''
Tests of tbkit.screening: the Lindhard function against the real-space
response of tbkit.meanfield on the same torus and closed forms, the Stoner
criterion against hubbard_mean_field, plasmons against the Drude limit, and
the impurity against the inverse of the real-space Hamiltonian.
'''
import unittest

import numpy as np

import tbkit.error_handling as error_handling
from tbkit.kspace import PAULI, KSpace, ribbon
from tbkit.lattice import Lattice
from tbkit.meanfield import _response, hartree_fock, hubbard_mean_field
from tbkit.models import kane_mele
from tbkit.occupation import fermi_dirac
from tbkit.screening import (
    dielectric_function, impurity_ldos, lindhard, loss_function, plasmon_energies,
    quasiparticle_interference, rpa, spin_susceptibility,
    stoner_interaction)
from tbkit.system import System

HONEYCOMB = dict(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0., 1 / np.sqrt(3))}],
                 prim_vec=[(1., 0.), (0.5, np.sqrt(3) / 2)])
SQUARE = dict(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.), (0., 1.)])
CHAIN = dict(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)])


def bloch(cell, mass=0., spin=False):
    ks = KSpace(Lattice(**cell), spin=spin)
    ks.set_hopping([{'n': 1, 't': -1.}])
    if mass:
        ks.set_onsite({'a': mass, 'b': -mass})
    return ks


def torus(cell, n, mass=0.):
    '''The Hamiltonian of n x n periodic cells, the positions, and the cell
    and orbital of each site.'''
    lat = Lattice(**cell)
    lat.get_lattice(n1=n, n2=n)
    sys = System(lat, periodic=True)
    sys.set_hopping([{'n': 1, 't': -1.}])
    if mass:
        sys.set_onsite({'a': mass, 'b': -mass})
    sys.get_ham()
    pos = np.stack([lat.coor['x'], lat.coor['y']], axis=1)
    orb = (lat.coor['tag'] == 'b').astype(int)
    tau = np.array([dic['r0'] for dic in cell['unit_cell']])
    cells = np.rint((pos - tau[orb]) @ np.linalg.inv(np.array(cell['prim_vec']))).astype(int) % n
    return sys.ham.toarray(), pos, cells, orb


class TestLindhard(unittest.TestCase):
    def test_static_response_of_the_torus(self):
        n, mu = 6, 0.05
        ks = bloch(HONEYCOMB, 0.3)
        ham, pos, _, orb = torus(HONEYCOMB, n, 0.3)
        en, vec = np.linalg.eigh(ham)
        for temperature in (0., 0.2):
            f = fermi_dirac(en, mu, temperature)
            respond = _response(en, vec, f, temperature, 1)
            for steps in ((1, 0), (2, 5), (7, -3), (0, 0)):  # (7, -3) is outside the first zone
                q = np.array(steps) @ ks.rec_vec_k / n
                wave = np.exp(1j * pos @ q)
                ref = np.empty((2, 2), dtype='c16')
                for b in range(2):
                    drho = respond((wave * (orb == b))[None, :, None, None])[0, :, 0, 0]
                    ref[:, b] = [np.sum((wave.conj() * drho)[orb == a]) / n ** 2 for a in range(2)]
                chi = lindhard(ks, q, None, mu, temperature, nk=n, orbitals=True)
                self.assertTrue(np.allclose(chi, ref, atol=1e-12))
                total = lindhard(ks, q, None, mu, temperature, nk=n)
                self.assertTrue(np.isclose(total, ref.sum(), rtol=1e-6))

    def test_dynamic_sum_and_shapes(self):
        ks = bloch(HONEYCOMB, 0.3)
        nk, eta, mu, temperature = (4, 5), 0.1, 0.4, 0.3
        k = ks.mesh_grid(nk)[1]
        omega = np.array([[0., 0.7], [1.5, -0.7]])
        # one wave vector on the mesh, one off it
        qs = np.array([[1 / 4, 2 / 5], [0.13, 0.21]]) @ ks.rec_vec_k
        chi = lindhard(ks, qs, omega, mu, temperature, eta, nk, orbitals=True)
        self.assertEqual(chi.shape, (2, 2, 2, 2, 2))
        tau = ks.orbital_positions()
        for iq, q in enumerate(qs):
            e0, v0 = ks._eigs(k, True)
            e1, v1 = ks._eigs(k + q, True)
            f0, f1 = fermi_dirac(e0, mu, temperature), fermi_dirac(e1, mu, temperature)
            m = np.einsum('kan,kam,a->aknm', v0.conj(), v1, np.exp(-1j * tau @ q))
            for iw in np.ndindex(omega.shape):
                w = (f0[:, :, None] - f1[:, None, :]) / (
                    omega[iw] + e0[:, :, None] - e1[:, None, :] + 1j * eta)
                ref = np.einsum('aknm,knm,bknm->ab', m, w, m.conj()) / len(k)
                self.assertTrue(np.allclose(chi[(iq,) + iw], ref, atol=1e-12))
        self.assertTrue(np.allclose(lindhard(ks, qs, omega, mu, temperature, eta, nk),
                                    chi.sum(axis=(-1, -2)), atol=1e-12))
        self.assertEqual(np.shape(lindhard(ks, qs[0], 0.7, nk=nk)), ())
        self.assertEqual(lindhard(ks, qs, 0.7, nk=nk).shape, (2,))
        self.assertEqual(lindhard(ks, qs[0], None, nk=nk, orbitals=True).shape, (2, 2))

    def test_positions(self):
        # a shift by a reciprocal lattice vector only matters with the positions
        ks = bloch(HONEYCOMB, 0.3)
        q = ks.rec_vec_k[0] / 6
        args = dict(temperature=0.1, nk=6)
        far = q + ks.rec_vec_k[1]
        self.assertTrue(np.isclose(lindhard(ks, q, positions=False, **args), lindhard(ks, far, positions=False, **args), rtol=1e-6))
        self.assertTrue(abs(lindhard(ks, q, **args) - lindhard(ks, far, **args)) > 1e-3)

    def test_spin(self):
        q = (0.4, 0.3)
        up, both = (bloch(HONEYCOMB, 0.3, spin) for spin in (False, True))
        self.assertTrue(np.isclose(2 * lindhard(up, q, 0.5, nk=5), lindhard(both, q, 0.5, nk=5), rtol=1e-6))

    def test_chain_closed_form(self):
        # chi_0 = -ln|tan((q/2 + kF)/2) / tan((q/2 - kF)/2)| / (4 pi t sin(q/2))
        ks, k_f, n = bloch(CHAIN), 1.1, 4000
        q = 2 * np.pi / n * np.array([200, 600, 1000, 1300, 1500, 1900])
        ref = -np.log(np.abs(np.tan((q / 2 + k_f) / 2) / np.tan((q / 2 - k_f) / 2))) / (
            4 * np.pi * np.sin(q / 2))
        chi = lindhard(ks, q[:, None], None, -2 * np.cos(k_f), nk=n)
        self.assertTrue(np.allclose(chi, ref, rtol=1e-2))
        near = 2 * np.pi / n * np.arange(1390, 1412)
        peak = near[np.argmin(lindhard(ks, near[:, None], None, -2 * np.cos(k_f), nk=n))]
        self.assertTrue(abs(peak - 2 * k_f) < 4 * np.pi / n)

    def test_drude_limit(self):
        # chi_0 = D q^2 / w^2, D the mean of f d^2E/dk^2
        ks, nk, mu, temperature = bloch(SQUARE), 100, -1., 0.2
        k = ks.mesh_grid(nk)[1]
        f = fermi_dirac(-2 * np.cos(k).sum(axis=1), mu, temperature)
        drude = np.mean(f * 2 * np.cos(k[:, 0]))
        q = 2 * np.pi / nk
        chi = lindhard(ks, (q, 0.), 2., mu, temperature, 1e-6, nk)
        self.assertTrue(np.isclose(chi.real * 4 / q ** 2 / drude, 1, rtol=1e-6, atol=5e-3))

    def test_graphene_plateau(self):
        # doped Dirac cones: minus the density of states up to 2 k_F, more beyond
        ks, nk, mu, v = bloch(HONEYCOMB), 300, 0.3, np.sqrt(3) / 2
        area = np.sqrt(3) / 2
        step = ks.rec_vec_k[0] / nk
        steps = np.arange(4, 60, 8)
        x = steps * np.linalg.norm(step) / (2 * mu / v)
        ratio = -lindhard(ks, steps[:, None] * step, None, mu, 0.015, nk=nk) / (area * mu / (np.pi * v ** 2))
        inside = ratio[x < 0.9]
        self.assertTrue(np.allclose(inside / inside[0], 1, rtol=1e-6, atol=0.02))
        self.assertTrue(np.allclose(inside, 1, rtol=1e-6, atol=0.05))
        self.assertTrue(ratio[-1] > 1.1)

    def test_validation(self):
        ks = bloch(SQUARE)
        with self.assertRaises(TypeError):
            lindhard(0, (0., 0.))
        with self.assertRaises(ValueError):
            lindhard(ks, (0.,))
        with self.assertRaises(ValueError):
            lindhard(ks, (0., 0.), eta=0.)
        ks.set_overlap([{'n': 1, 't': 0.1}])
        with self.assertRaises(ValueError):
            lindhard(ks, (0., 0.))


class TestRPA(unittest.TestCase):
    def test_rpa(self):
        ks = bloch(HONEYCOMB, 0.3)
        chi0 = lindhard(ks, [(0.4, 0.3), (1., 0.)], None, temperature=0.1, nk=6, orbitals=True)
        pot = np.array([[1., 0.4], [0.4, 2.]])
        chi = rpa(chi0, pot)
        self.assertTrue(np.allclose(chi, chi0 + chi0 @ pot @ chi, atol=1e-12))
        self.assertTrue(np.allclose(rpa(chi0, 1.5), rpa(chi0, 1.5 * np.eye(2)), atol=1e-12))

    def test_stoner_against_mean_field(self):
        # the paramagnet of the torus gives way at the smallest U_c, at its q
        n, temperature = 6, 0.3
        ks = bloch(SQUARE)
        q = ks.mesh_grid(n)[1]
        u_c = stoner_interaction(ks, q, 0., temperature, n)
        best = np.argmin(u_c)
        self.assertTrue(np.allclose(q[best], (np.pi, np.pi)))
        ham, pos, _, _ = torus(SQUARE, n)
        stagger = np.cos(pos @ q[best])
        moment = []
        for factor in (0.98, 1.02):
            res = hubbard_mean_field(ham, factor * u_c[best], n * n, temperature=temperature, seed=1)
            moment.append(abs(np.mean((np.asarray(res.n_up) - np.asarray(res.n_dn)) * stagger)))
        self.assertTrue(moment[0] < 1e-6)
        self.assertTrue(moment[1] > 0.1)

    def test_stoner_diverges(self):
        ks, q = bloch(HONEYCOMB), (0.4, 0.3)
        u_c = stoner_interaction(ks, q, temperature=0.1, nk=6)
        chi0 = lindhard(ks, q, temperature=0.1, nk=6, orbitals=True)
        near = rpa(chi0, -u_c * (1 - 1e-6))
        self.assertTrue(np.linalg.norm(near) > 1e5 * np.linalg.norm(chi0))
        self.assertEqual(stoner_interaction(ks, q, e_fermi=-10., nk=6), np.inf)
        # the same with spin
        both = stoner_interaction(bloch(HONEYCOMB, spin=True), [q, (0., 0.)], temperature=0.1, nk=6)
        self.assertTrue(np.allclose(both, stoner_interaction(ks, [q, (0., 0.)], temperature=0.1, nk=6), atol=1e-8))


class TestSpinSusceptibility(unittest.TestCase):
    def test_against_sum(self):
        ks = kane_mele(lambda_so=0.1, lambda_r=0.3, lambda_v=0.2)
        ks.set_onsite({'a': 0.2 * PAULI['0'] + 0.3 * PAULI['x'], 'b': -0.2 * PAULI['0'] + 0.1 * PAULI['z']})
        n, temp, eta, mu = 4, 0.2, 0.1, 0.3
        k = ks.mesh_grid(n)[1]
        tau = np.repeat(ks.orbital_positions()[::2], 4, axis=0)
        verts = [np.kron(np.diag(site), PAULI[ax]) for site in np.eye(2) for ax in '0xyz']
        for q, omega in (((0.7, -0.4), 0.5), ((0.7, -0.4), None)):
            q = np.array(q)
            ref = np.zeros((8, 8), 'c16')
            w = 0. if omega is None else omega + 1j * eta
            for k1 in k:
                en, vec = np.linalg.eigh(ks.get_ham(k1))
                en_q, vec_q = np.linalg.eigh(ks.get_ham(k1 + q))
                f, f_q = fermi_dirac(en, mu, temp), fermi_dirac(en_q, mu, temp)
                elem = np.array([vec.conj().T @ v @ vec_q for v in verts]) \
                    * np.exp(-1j * tau @ q)[:, None, None]
                fac = (f[:, None] - f_q) / (w + en[:, None] - en_q)
                ref += np.einsum('amn,bmn,mn->ab', elem, elem.conj(), fac) / len(k)
            got = spin_susceptibility(ks, q, omega, 0., mu, temp, eta, n)
            self.assertTrue(np.allclose(got, ref, atol=1e-9))
            # the charges are the orbital-resolved Lindhard function
            charge = lindhard(ks, q, omega, mu, temp, eta, n, orbitals=True).reshape(2, 2, 2, 2).sum((1, 3))
            self.assertTrue(np.allclose(got[::4, ::4], charge, atol=1e-10))

    def test_against_mean_field(self):
        # the static response of an insulator to a field, from self-consistent solutions
        U = np.array([1.5, 0.8])
        step, n = 1e-3, 4

        def densities(site, axis, sign):
            ks = kane_mele(lambda_so=0.2, lambda_r=0.3, lambda_v=0.2)
            field = [0.2 * PAULI['0'], -0.2 * PAULI['0']]
            field[site] = field[site] + sign * step * PAULI[axis]
            ks.set_onsite({'a': field[0], 'b': field[1]})
            res = hartree_fock(ks, 2., U, nk=n, tol=1e-11)
            return res, np.column_stack([res.density, 2 * res.magnetization]).ravel()
        res = densities(0, '0', 0.)[0]
        chi = spin_susceptibility(res.kspace, (0., 0.), None, U, res.e_fermi, nk=n)
        for site, axis in ((0, '0'), (0, 'x'), (1, 'z')):
            diff = (densities(site, axis, 1.)[1] - densities(site, axis, -1.)[1]) / (2 * step)
            self.assertTrue(np.allclose(chi[:, 4 * site + '0xyz'.index(axis)], diff, atol=1e-4))

    def test_goldstone(self):
        # rotating the moments of an antiferromagnet costs no energy
        ks = bloch(HONEYCOMB, spin=True)
        res = hartree_fock(ks, 2., 4., nk=6, magnetization=[[0., 0., 0.4], [0., 0., -0.4]], tol=1e-11)
        self.assertTrue(abs(res.magnetization[0, 2]) > 0.2)
        args = (res.kspace, [(0., 0.), (0.4, 0.3)])
        u_c = stoner_interaction(*args, e_fermi=res.e_fermi, nk=6)
        self.assertTrue(np.isclose(u_c[0], 4., rtol=1e-6, atol=1e-5) and u_c[1] > 4.01)
        chi = spin_susceptibility(*args, [0.1, 0.2, 0.3], 4., res.e_fermi, nk=6)
        self.assertEqual(chi.shape, (2, 3, 8, 8))

    def test_paramagnet(self):
        one, both = (bloch(HONEYCOMB, 0.3, spin) for spin in (False, True))
        chi0 = lindhard(one, (0.4, 0.3), 0.7, 0.2, 0.1, nk=5, orbitals=True)
        chi = spin_susceptibility(both, (0.4, 0.3), 0.7, 1.2, 0.2, 0.1, nk=5)
        for axis, sign in ((0, 1.), (1, -1.), (2, -1.), (3, -1.)):
            self.assertTrue(np.allclose(chi[axis::4, axis::4], 2 * rpa(chi0, sign * 1.2 * np.eye(2)), atol=1e-10))
        with self.assertRaises(ValueError):
            spin_susceptibility(one, (0.4, 0.3))


class TestPlasmons(unittest.TestCase):
    def test_graphene_plasmon(self):
        # w^2 = 2 (e^2/kappa) mu q: sqrt(q), and mu^(1/2) ~ n^(1/4)
        ks, nk, e2 = bloch(HONEYCOMB), 300, 0.8
        q = np.array([1, 2, 3])[:, None] * ks.rec_vec_k[0] / nk
        omega = np.linspace(0.05, 0.4, 176)
        for mu in (0.2, 0.3):
            eps = dielectric_function(ks, q, omega, e2, 2, mu, 0.01, 0.004, nk)
            found = plasmon_energies(omega, eps)
            ref = np.sqrt(2 * e2 * mu * np.linalg.norm(q, axis=1))
            self.assertTrue(np.allclose(found / ref, 1, rtol=1e-6, atol=0.03))
            peak = omega[np.argmax(loss_function(eps), axis=1)]
            self.assertTrue(np.allclose(peak, found, rtol=1e-6, atol=0.01))

    def test_interactions(self):
        args = dict(temperature=0.2, nk=8)
        q = (0.4, 0.3)
        ks = bloch(SQUARE)
        chi0 = lindhard(ks, q, **args)
        self.assertTrue(np.isclose(dielectric_function(ks, q, None, 0.7, **args), 1 - 2 * 2 * np.pi * 0.7 / 0.5 * chi0, rtol=1e-6))
        self.assertTrue(np.isclose(dielectric_function(ks, q, None, lambda x: 3. * x, 1, **args), 1 - 1.5 * chi0, rtol=1e-6))
        cube = bloch(dict(unit_cell=[{'tag': 'a', 'r0': (0., 0., 0.)}],
                          prim_vec=[(2., 0., 0.), (0., 2., 0.), (0., 0., 2.)]))
        chi0 = lindhard(cube, (0.4, 0.3, 0.), 0.5, **args)
        self.assertTrue(np.isclose(dielectric_function(cube, (0.4, 0.3, 0.), 0.5, **args), 1 - 2 * 4 * np.pi / 0.25 * chi0 / 8, rtol=1e-6))
        chain = bloch(CHAIN)
        self.assertEqual(dielectric_function(chain, [[0.3], [0.4]], [0.1, 0.2], lambda x: 1., nk=8).shape, (2, 2))
        with self.assertRaises(ValueError):
            dielectric_function(chain, (0.3,))
        with self.assertRaises(ValueError):
            dielectric_function(ks, [(0.1, 0.), (0., 0.)])

    def test_plasmon_energies(self):
        omega = np.array([0., 1., 2., 3.])
        eps = np.array([[1., -1., -1., 1.], [1., 2., 3., 4.]])
        found = plasmon_energies(omega, eps)
        self.assertTrue(np.isclose(found[0], 2.5, rtol=1e-6) and np.isnan(found[1]))
        self.assertTrue(np.isclose(plasmon_energies(omega, eps[0]), 2.5, rtol=1e-6))


class TestImpurity(unittest.TestCase):
    def test_against_inverse(self):
        n, eta = 6, 0.1
        ks = bloch(HONEYCOMB, 0.3)
        ham, _, cells, orb = torus(HONEYCOMB, n, 0.3)
        at = np.flatnonzero((cells == 0).all(axis=1) & (orb == 1))[0]

        def ldos(h, energy):
            return -np.diag(np.linalg.inv((energy + 1j * eta) * np.eye(len(h)) - h)).imag / np.pi

        energies = [-0.4, 0.9]
        for strength in (1.7, -3., np.inf):
            delta = impurity_ldos(ks, energies, 1, strength, eta, n)
            self.assertEqual(delta.shape, (2, n, n, 2))
            for i, energy in enumerate(energies):
                clean = ldos(ham, energy)
                if np.isinf(strength):
                    rest = np.delete(np.arange(len(ham)), at)
                    dirty = np.zeros(len(ham))
                    dirty[rest] = ldos(ham[np.ix_(rest, rest)], energy)
                else:
                    changed = ham.copy()
                    changed[at, at] += strength
                    dirty = ldos(changed, energy)
                got = delta[i][cells[:, 0], cells[:, 1], orb]
                self.assertTrue(np.allclose(got, dirty - clean, atol=1e-10))
        self.assertEqual(impurity_ldos(ks, 0.9, 1, nk=n).shape, (n, n, 2))

    def test_spin(self):
        up, both = (bloch(HONEYCOMB, 0.3, spin) for spin in (False, True))
        one = impurity_ldos(up, 0.4, 1, 2., nk=5)
        two = impurity_ldos(both, 0.4, 1, 2., nk=5)
        self.assertTrue(np.allclose(np.repeat(one, 2, axis=-1), two, atol=1e-12))

    def test_surface(self):
        # against a slab too thick, at this broadening, to feel its other side
        n, eta, depth = 5, 0.4, 30
        for cell, spin, surface in ((HONEYCOMB, False, (1, 1)), (HONEYCOMB, True, (0, -1))):
            ks = bloch(cell, 0.3, spin)
            direction, side = surface
            slab = ribbon(ks.lat, [{'i': 0, 'j': 1, 'R': R, 't': -1.} for R in ((0, 0), (0, -1), (1, -1))], depth, direction, {'a': 0.3, 'b': -0.3}, spin)
            k = np.arange(n) / n * 2 * np.pi
            along = np.linalg.norm(cell['prim_vec'][1 - direction])
            ham = np.array([slab.get_ham((p / along,)) for p in k])
            outer = np.arange(ks.norb) + (0 if side == 1 else ham.shape[-1] - ks.norb)
            r = np.arange(n)
            wave = np.exp(1j * np.subtract.outer(r, r)[..., None] * k) / n
            m = ham.shape[-1]
            full = np.einsum('rsk,kab->rasb', wave, ham).reshape(n * m, n * m)

            def ldos(energy):
                return -np.diag(np.linalg.inv((energy + 1j * eta) * np.eye(len(full)) - full)).imag / np.pi
            clean = ldos(0.4)
            at = outer[[2, 3]] if spin else outer[[1]]
            full[at, at] += 2.
            ref = (ldos(0.4) - clean).reshape(n, m)[:, outer]
            got = impurity_ldos(ks, 0.4, 1, 2., eta, n, surface)
            self.assertEqual(got.shape, ((n, 1) if direction == 1 else (1, n)) + (ks.norb,))
            self.assertTrue(np.allclose(got.reshape(n, -1), ref, atol=1e-6))
            q = ks.rec_vec_k[1 - direction] / n
            self.assertTrue(np.isfinite(quasiparticle_interference(ks, got, q, positions=False)))

    def test_quasiparticle_interference(self):
        n = 6
        ks = bloch(HONEYCOMB, 0.3)
        delta = impurity_ldos(ks, [-0.4, 0.9], 0, 2., nk=n)
        fr, q = ks.mesh_grid(n)
        cells = np.stack([np.rint(f * n).ravel() for f in fr], axis=1) @ np.array(HONEYCOMB['prim_vec'])
        flat = delta.reshape(2, -1, 2)
        for qs in (q, q + ks.rec_vec_k[1]):
            for positions in (True, False):
                tau = ks.orbital_positions() * positions
                wave = np.exp(-1j * (cells[:, None] + tau[None]) @ qs.T)  # (cell, orb, q)
                ref = np.einsum('erb,rbq->eq', flat, wave)
                self.assertTrue(np.allclose(
                    quasiparticle_interference(ks, delta, qs, positions), ref, atol=1e-10))
        self.assertTrue(np.allclose(quasiparticle_interference(ks, delta).reshape(2, -1),
                                    quasiparticle_interference(ks, delta, q), atol=1e-10))
        with self.assertRaises(ValueError):
            quasiparticle_interference(ks, delta, (0.1, 0.))
        with self.assertRaises(ValueError):
            quasiparticle_interference(ks, delta[..., :1])


class TestErrorHandling(unittest.TestCase):
    def test_rpa_arrays(self):
        chi0 = np.zeros((3, 2, 2))
        for pot in (1., np.eye(2), np.zeros((3, 2, 2))):
            error_handling.rpa_arrays(chi0, pot)
        self.assertRaises(TypeError, error_handling.rpa_arrays, chi0, 'a')
        self.assertRaises(ValueError, error_handling.rpa_arrays, np.zeros(3), 1.)
        for pot in (np.zeros(2), np.zeros((3, 3)), np.zeros((4, 2, 2)), np.zeros((1, 1)),
                    np.zeros((5, 3, 2, 2))):
            self.assertRaises(ValueError, error_handling.rpa_arrays, chi0, pot)

    def test_surface_impurity(self):
        error_handling.surface_impurity((1, -1), 2)
        for bad in (1, [0, 1], (0, 1, 1)):
            self.assertRaises(TypeError, error_handling.surface_impurity, bad, 2)
        for bad in ((2, 1), (0, 0)):
            self.assertRaises(ValueError, error_handling.surface_impurity, bad, 2)

    def test_site_interactions(self):
        error_handling.site_interactions(np.asarray(1.), 2)
        error_handling.site_interactions(np.array([1, 2]), 2)
        for bad in (np.ones(3), np.asarray(1j), np.asarray('a'), np.asarray(np.nan)):
            self.assertRaises(ValueError, error_handling.site_interactions, bad, 2)

    def test_screened_interaction(self):
        error_handling.screened_interaction(1., 2)
        error_handling.screened_interaction(np.exp, 1)
        self.assertRaises(ValueError, error_handling.screened_interaction, 1., 1)
        self.assertRaises(ValueError, error_handling.screened_interaction, -1., 2)
        self.assertRaises(TypeError, error_handling.screened_interaction, 'a', 2)

    def test_nonzero_wave_vectors(self):
        error_handling.nonzero_wave_vectors(0.1)
        self.assertRaises(ValueError, error_handling.nonzero_wave_vectors, [0.1, 0.])

    def test_plasmon_arrays(self):
        omega = np.arange(3.)
        error_handling.plasmon_arrays(omega, np.zeros((2, 3)))
        self.assertRaises(TypeError, error_handling.plasmon_arrays, omega, ['a', 'b', 'c'])
        self.assertRaises(ValueError, error_handling.plasmon_arrays, omega[::-1], np.zeros(3))
        self.assertRaises(ValueError, error_handling.plasmon_arrays, omega, np.zeros(4))

    def test_impurity_strength(self):
        error_handling.impurity_strength(np.inf)
        self.assertRaises(TypeError, error_handling.impurity_strength, 'a')
        for value in (0., np.nan):
            self.assertRaises(ValueError, error_handling.impurity_strength, value)

    def test_ldos_map(self):
        error_handling.ldos_map(np.zeros((3, 3, 1)), 2, 1)
        for bad in (np.zeros((3, 1)), np.zeros((3, 3, 2)), np.zeros((3, 3, 1), dtype='c16')):
            self.assertRaises(ValueError, error_handling.ldos_map, bad, 2, 1)

    def test_on_mesh(self):
        error_handling.on_mesh(True)
        self.assertRaises(ValueError, error_handling.on_mesh, False)


if __name__ == '__main__':
    unittest.main()
