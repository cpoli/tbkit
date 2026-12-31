"""
Hartree-Fock on a k-mesh (tbkit.meanfield.hartree_fock): against the
real-space solver, a direct evaluation on the torus, exact diagonalization
and known limits.
"""
import numpy as np
import pytest

from tbkit import (KSpace, Lattice, hartree_fock, hubbard_mean_field, hubbard_mean_field_noncollinear,
                   screened_coulomb, supercell)
from tbkit.floquet import DrivenKSpace
from tbkit.lattices import triangular
from tbkit.manybody import exact_diagonalization
from tbkit.meanfield import _pairs
from tbkit.models import haldane
from tbkit.screening import stoner_interaction


def chain(n_sites=2, spin=False, t=-1., stagger=0.):
    """Uniform chain with a cell of n_sites (tags a, b, ...)."""
    lat = Lattice([{'tag': 'abcdef'[i], 'r0': (float(i), 0.)} for i in range(n_sites)], [(float(n_sites), 0.)])
    ks = KSpace(lat, spin=spin)
    ks.set_hopping([{'n': 1, 't': t}])
    ks.set_onsite({'abcdef'[i]: stagger * (-1.) ** i for i in range(n_sites)})
    return ks


def square(spin=False):
    """Square lattice with the two-site magnetic cell."""
    lat = Lattice([{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (1., 0.)}], [(1., 1.), (1., -1.)])
    ks = KSpace(lat, spin=spin)
    ks.set_hopping([{'n': 1, 't': -1.}])
    return ks


def torus_interaction(res, nk):
    """Interaction matrix between the sites of the torus of *res*, cell-major."""
    ks = res.kspace
    nk = (nk,) * ks.dim if isinstance(nk, int) else nk
    cells = np.indices(nk).reshape(ks.dim, -1).T
    v = np.zeros((len(cells) * ks.n_sites,) * 2)
    for bond in res.bonds:
        to = np.ravel_multi_index(tuple(((cells + bond['R']) % nk).T), nk)
        a, b = np.arange(len(cells)) * ks.n_sites + bond['i'], to * ks.n_sites + bond['j']
        np.add.at(v, (a, b), bond['t'])
        np.add.at(v, (b, a), bond['t'])
    return v


def dense(ks, nk):
    ham = ks.finite_ham(nk, periodic=True)
    return ham.toarray() if hasattr(ham, 'toarray') else np.asarray(ham)


def check_on_torus(ks, res, nk, n_electrons, U=0.):
    """*res* against the Hartree-Fock equations written on the sites of the torus."""
    h0, h = dense(ks, nk), dense(res.kspace, nk)
    n_k = nk ** ks.dim if isinstance(nk, int) else int(np.prod(nk))
    s = 2 if ks.spin else 1
    en, vec = np.linalg.eigh(h)
    n_e = round(n_electrons * n_k)
    assert np.allclose(en, np.sort(res.energies.ravel()), atol=1e-6)
    rho = vec[:, :n_e] @ vec[:, :n_e].conj().T
    v = np.kron(torus_interaction(res, nk), np.ones((s, s)))
    if ks.spin:
        v += U * np.kron(np.eye(len(v) // 2), [[0., 1.], [1., 0.]])
    dens = np.diag(rho).real
    fock = np.diag(v @ dens) - v * rho
    assert np.allclose(h, h0 + fock, atol=1e-6)
    assert np.allclose(np.trace(h0 @ rho).real + np.sum(fock * rho.T).real / 2, res.energy * n_k, atol=1e-6)
    assert np.allclose(dens[:s * ks.n_sites].reshape(-1, s).sum(1), res.density, atol=1e-6)


class TestAgainstRealSpace:
    def test_hubbard_antiferromagnet(self):
        ks = square(spin=True)
        res = hartree_fock(ks, 2, U=5., nk=4, magnetization=[(0., 0., .4), (0., 0., -.4)])
        ham = dense(square(), 4)
        kick = np.tile([.4, -.4], 16)
        ref = hubbard_mean_field(ham, 5., 32, n_up=.5 + kick, n_dn=.5 - kick)
        assert np.allclose(res.energy * 16, ref.energy, atol=1e-7)
        assert np.allclose(res.magnetization[:, 2], ref.magnetization[:2], atol=1e-6)
        assert np.isclose(res.e_fermi, ref.e_fermi, rtol=1e-6)
        assert res.gap > 1.

    def test_spin_orbit_noncollinear(self):
        ks = square(spin=True)
        sx, sy = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
        ks.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': .3j * sy}, {'i': 0, 'j': 1, 'R': (-1, 0), 't': -.3j * sx}])
        ks.set_onsite({'a': .2 * sx, 'b': .1})
        mag = np.array([(.3, 0., .1), (-.3, .1, 0.)])
        for temperature in (0., .2):
            res = hartree_fock(ks, 2, U=[4., 5.], nk=4, magnetization=mag, temperature=temperature)
            ref = hubbard_mean_field_noncollinear(dense(ks, 4), np.tile([4., 5.], 16), 32, spinful=True,
                                                  magnetization=np.tile(mag, (16, 1)), temperature=temperature)
            assert np.allclose(res.energy * 16, ref.energy, atol=1e-6)
            assert np.allclose(np.linalg.norm(res.magnetization, axis=1),
                               np.linalg.norm(ref.magnetization[:2], axis=1), atol=1e-6)

    @pytest.mark.parametrize('seed', range(3))
    def test_extended_interaction_spinless(self, seed):
        ks = haldane(t2=.1, M=.2)
        V = [{'n': 1, 't': 1.5}, {'n': 2, 't': .4}]
        res = hartree_fock(ks, 1, V=V, nk=4, seed=seed)
        check_on_torus(ks, res, 4, 1)

    def test_extended_interaction_spinful(self):
        ks = square(spin=True)
        ks.set_onsite({'a': .3 * np.array([[0, 1], [1, 0]])})
        res = hartree_fock(ks, 2, U=4., V=.6, nk=4, seed=1)
        check_on_torus(ks, res, 4, 2, U=4.)

    def test_long_range(self):
        ks = chain(3, stagger=.2)
        V = screened_coulomb(ks.lat, 2., 1.5, 5.)
        res = hartree_fock(ks, 1, V=V, nk=8, seed=0)
        check_on_torus(ks, res, 8, 1)

    def test_methods_agree(self):
        ks = chain(2, stagger=.1)
        fast = hartree_fock(ks, 1, V=1., nk=10, density=[0., 1.])
        slow = hartree_fock(ks, 1, V=1., nk=10, density=[0., 1.], method='linear', tol=1e-10)
        assert np.isclose(fast.energy, slow.energy, rtol=1e-6)
        assert np.allclose(fast.bond_rho, slow.bond_rho, atol=1e-6)
        assert fast.iterations < slow.iterations


class TestAgainstExact:
    def test_weak_coupling_and_variational(self):
        # energy exact to first order in V, and never below the exact one
        ks = chain(2, stagger=.4)
        ham = dense(ks, 4)
        error = []
        for V in (.1, .2):
            res = hartree_fock(ks, 1, V=V, nk=4)
            exact = exact_diagonalization(ham, 4, V=torus_interaction(res, 4)).energies[0]
            error.append(res.energy * 4 - exact)
        assert 0 < error[0] < 2e-3
        assert 3.3 < error[1] / error[0] < 4.7

    def test_spinful_extended_hubbard(self):
        ks = chain(2, spin=True, stagger=.6)
        ham = dense(chain(2, stagger=.6), 3)
        error = []
        for x in (.1, .2):
            res = hartree_fock(ks, 2, U=2 * x, V=x, nk=3)
            exact = exact_diagonalization(ham, 3, 3, U=2 * x, V=torus_interaction(res, 3)).energies[0]
            error.append(res.energy * 3 - exact)
        assert 0 < error[0] < 1e-2
        assert 3.3 < error[1] / error[0] < 4.7

    def test_one_electron_has_no_self_interaction(self):
        ks = chain(2, stagger=.4)
        res = hartree_fock(ks, 1 / 6, V=3., nk=6)
        assert np.isclose(res.energy * 6, np.linalg.eigvalsh(dense(ks, 6))[0], rtol=1e-6)

    def test_strong_coupling_charge_order(self):
        # classical limit: one sublattice full, energy -> -2 t^2 / V per electron
        ks = chain(2)
        res = hartree_fock(ks, 1, V=40., nk=4, density=[1., 0.])
        exact = exact_diagonalization(dense(ks, 4), 4, V=torus_interaction(res, 4)).energies[0]
        assert np.isclose(res.density[0], 1, rtol=1e-6, atol=1e-2)
        assert np.isclose(res.energy * 4, exact, rtol=1e-6, atol=5e-3)
        assert abs(res.gap - 80.) < 1.


class TestResults:
    def test_kspace_carries_the_solution(self):
        ks = haldane(t2=.1)
        ks.get_bands([(0., 0.), (1., 0.)])
        before = ks._hop_const[:], ks.onsite.copy()
        res = hartree_fock(ks, 1, V=.5, nk=12, seed=0)
        assert round(res.kspace.chern_number(0, nk=10)) == round(ks.chern_number(0, nk=10)) != 0
        assert np.allclose(res.kspace.mesh_bands(12).reshape(-1, 2), res.energies, atol=1e-6)
        assert ks._hop_const == before[0] and np.array_equal(ks.onsite, before[1])
        assert len(res.kspace.en) == 0 and len(ks.en) == 2
        assert res.magnetization is None
        # the interaction drives the charge order that ends the Chern insulator
        res = hartree_fock(ks, 1, V=4., nk=12, density=[1., 0.])
        assert np.isclose(res.kspace.chern_number(0, nk=10), 0., atol=1e-6)
        assert abs(res.density[0] - res.density[1]) > .5

    def test_value_functions_and_params(self):
        ks = KSpace(chain(2).lat)
        ks.set_hopping([{'n': 1, 't': lambda si, sj, t: t}])
        ks.set_params(t=-1.)
        res = hartree_fock(ks, 1, V=1., nk=6, density=[1., 0.])
        ref = hartree_fock(chain(2), 1, V=1., nk=6, density=[1., 0.])
        assert np.isclose(res.energy, ref.energy, rtol=1e-6)
        ks.set_params(t=0.)
        assert res.kspace.params == {'t': -1.}

    def test_supercell_and_unfold(self):
        lat = Lattice([{'tag': 'a', 'r0': (0., 0.)}], [(1., 0.)])
        prim = KSpace(lat)
        prim.set_hopping([{'n': 1, 't': -1.}])
        cell = supercell(prim, [[2]])
        res = hartree_fock(cell, 1, V=2., nk=20, density=[1., 0.])
        assert type(res.kspace) is type(cell) and res.kspace.n_cells == 2
        assert np.isclose(res.energy, hartree_fock(chain(2), 1, V=2., nk=20, density=[1., 0.]).energy, rtol=1e-6)

    def test_start_from_a_solution(self):
        ks = square(spin=True)
        first = hartree_fock(ks, 2, U=5., V=.5, nk=6, magnetization=[(.4, 0., 0.), (-.4, 0., 0.)])
        again = hartree_fock(ks, 2, U=5., V=.5, nk=6, start=first.kspace)
        assert again.iterations <= 3
        assert np.isclose(again.energy, first.energy, rtol=1e-6)
        assert np.allclose(again.magnetization, first.magnetization, atol=1e-6)

    def test_leaves_an_unstable_state(self):
        # a small moment along x plus a tilt grows into the full antiferromagnet
        ks = square(spin=True)
        ref = hartree_fock(ks, 2, U=5., nk=4, magnetization=[(0., 0., .4), (0., 0., -.4)])
        res = hartree_fock(ks, 2, U=5., nk=4, seed=3)
        assert np.isclose(res.energy, ref.energy, rtol=1e-6)

    def test_stability_with_zero_modes(self):
        # the lowest eigenvalue at zero, many times: beyond a relative tolerance
        from tbkit.meanfield import _lowest_mode
        rng = np.random.default_rng(1)
        q = np.linalg.qr(rng.normal(size=(300, 300)))[0]
        for low in (0., -1e-2):
            mat = (q * np.concatenate([[low], np.zeros(150), rng.uniform(0., 1., 149)])) @ q.T
            assert np.isclose(_lowest_mode(lambda w: w @ mat, 300)[0], low, rtol=1e-6)

    def test_generalized_wigner_crystal(self):
        # 126 bonds: the stability check is iterative
        prim = KSpace(triangular())
        prim.set_hopping([{'n': 1, 't': -1.}])
        cell = supercell(prim, [[1, 1], [-1, 2]])
        res = hartree_fock(cell, 1, V=screened_coulomb(cell.lat, 10., 3., 4.6, 'gates'), nk=6, density=[1., 0., 0.])
        assert len(res.bonds) == 126 and res.gap > 5.
        assert np.allclose(res.density[1:], res.density[1]) and res.density[0] > .7

    def test_melting_needs_a_temperature(self):
        # charge order without V: the paramagnet has a degenerate Fermi level
        ks = square(spin=True)
        with pytest.raises(RuntimeError):
            hartree_fock(ks, 2, U=4., nk=8, density=[1.5, .5], max_iter=200)
        res = hartree_fock(ks, 2, U=4., nk=8, density=[1.5, .5], temperature=.02)
        assert np.allclose(res.density, 1.)

    def test_empty_and_full(self):
        ks = chain(2)
        empty, full = hartree_fock(ks, 0, V=1., nk=4), hartree_fock(ks, 2, V=1., nk=4)
        assert empty.gap == full.gap == np.inf
        assert np.isclose(empty.energy, 0., atol=1e-12)
        assert np.isclose(full.energy, 2., rtol=1e-6)

    def test_uniform_gas_fock_hopping(self):
        # V only renormalizes the hopping of a uniform chain: -V <c+_{i+1} c_i>
        lat = Lattice([{'tag': 'a', 'r0': (0., 0.)}], [(1., 0.)])
        ks = KSpace(lat)
        ks.set_hopping([{'n': 1, 't': -1.}])
        res = hartree_fock(ks, .5, V=1., nk=402, density=[.5])
        bond = np.sum(np.cos(2 * np.pi * np.arange(-100, 101) / 402)) / 402
        assert np.allclose(res.bond_rho, bond, atol=1e-8)
        assert np.allclose(res.kspace.get_ham((0.,)), -2 * (1 + bond) + 1., atol=1e-8)
        assert np.isclose(res.gap, 0., atol=1e-1)


class TestTemperature:
    def test_stoner_criterion(self):
        # the antiferromagnet appears at the U_c of the linear response of the metal
        square = KSpace(Lattice([{'tag': 'a', 'r0': (0, 0)}], [(1, 0), (0, 1)]))
        square.set_hopping([{'n': 1, 't': -1.}])
        cell = supercell(square.with_spin(), [[1, 1], [1, -1]])
        u_c = stoner_interaction(square, [np.pi, np.pi], temperature=0.2, nk=24)
        below, above = (hartree_fock(cell, 2, U=f * u_c, nk=24, temperature=0.2,
                                     magnetization=[(0, 0, 0.2), (0, 0, -0.2)]) for f in (0.99, 1.01))
        assert np.allclose(below.magnetization, 0., atol=1e-6)
        assert abs(above.magnetization[0, 2]) > 0.03

    def test_gap_closes(self):
        ks = chain(2)
        gaps = [abs(np.subtract(*hartree_fock(ks, 1, V=2., nk=40, temperature=T, density=[.9, .1]).density))
                for T in (.05, .3, 2.)]
        assert gaps[0] > gaps[1] > .1 > 1e-6 > gaps[2]

    def test_free_energy_is_stationary(self):
        # the solution of lower free energy, and dF/dT = -S
        ks = chain(2, stagger=.1)
        f = [hartree_fock(ks, 1, V=1., nk=20, temperature=T, density=[0., 1.], tol=1e-11) for T in (.29, .3, .31)]
        entropy = (f[1].energy - f[1].free_energy) / .3
        assert np.isclose((f[2].free_energy - f[0].free_energy) / .02, -entropy, rtol=1e-6, atol=1e-4)
        assert f[1].free_energy < f[1].energy

    def test_zero_temperature_limit(self):
        ks = chain(2, stagger=.5)
        cold = hartree_fock(ks, 1, V=1., nk=8, temperature=1e-3, density=[0., 1.])
        zero = hartree_fock(ks, 1, V=1., nk=8, density=[0., 1.])
        assert np.isclose(cold.free_energy, zero.energy, rtol=1e-6)
        for n in (0, 2):
            with pytest.raises(ValueError, match='finite temperature'):
                hartree_fock(ks, n, V=1., nk=4, temperature=.1)


class TestResponse:
    @pytest.mark.parametrize('temperature', [0., .3])
    def test_finite_difference(self, temperature, monkeypatch):
        # the response used by the Newton steps is the derivative of the map
        import tbkit.meanfield as mf
        seen = {}

        def spy(step, potential, response, x, *args):
            seen.update(step=step, potential=potential, response=response, x=x)
            return real(step, potential, response, x, *args)
        real = mf._self_consistent
        monkeypatch.setattr(mf, '_self_consistent', spy)
        ks = square(spin=True)
        ks.set_onsite({'a': .7, 'b': -.7})
        ks.set_hopping([{'n': 2, 't': .1j * np.diag([1., -1.])}])
        hartree_fock(ks, 2, U=2., V=.5, nk=3, temperature=temperature, seed=2)
        rng = np.random.default_rng(0)
        step, potential, x = seen['step'], seen['potential'], seen['x']
        chi = seen['response'](step(x)[2])
        dx, w = rng.normal(size=(2, len(x)))
        h = 1e-5
        numeric = (step(x + h * dx)[0] - step(x - h * dx)[0]) / (2 * h)
        assert np.allclose(chi(potential(dx)[None])[0], numeric, atol=1e-7)
        # symmetric maps, one stack or several
        assert np.isclose(potential(dx) @ w, potential(w) @ dx, rtol=1e-6)
        both = chi(np.array([dx, w]))
        assert np.isclose(both[0] @ w, both[1] @ dx, rtol=1e-6)


class TestInteractions:
    def test_pairs(self):
        ks = chain(2)
        i, j, R, V = _pairs(ks, [{'i': 0, 'j': 1, 'R': (0,), 't': 1.}, {'i': 1, 'j': 0, 'R': (0,), 't': 2.},
                                 {'i': 1, 'j': 0, 'R': (1,), 't': 3.}, {'i': 0, 'j': 1, 'R': (-1,), 't': 4.}])
        assert sorted(V) == [3., 7.]
        assert len(_pairs(ks, None)[0]) == 0
        assert np.allclose(_pairs(ks, 2.)[3], [2., 2.])

    def test_yukawa(self):
        lat = square().lat
        V = screened_coulomb(lat, 2., 1.5, 3.01)
        r = np.array([np.linalg.norm(np.dot(b['R'], lat.prim_vec) + (b['j'] - b['i']) * np.array([1., 0.])) for b in V])
        assert np.allclose([b['t'] for b in V], 2. * np.exp(-r / 1.5) / r)
        # 28 neighbours within a distance 3 of each of the two sites, once per pair
        assert len(V) == 28
        assert all(np.diff(r) > -1e-6)

    def test_gates(self):
        lat = Lattice([{'tag': 'a', 'r0': (0., 0.)}], [(1., 0.)])
        val = [b['t'] for b in screened_coulomb(lat, 2., 5., 12., screening='gates')]
        m = np.arange(1, 200001)
        for r, v in zip(range(1, 13), val):
            terms = (-1.) ** m / np.sqrt(r ** 2 + (5. * m) ** 2)
            assert np.isclose(2. * (1 / r + 2 * terms.sum() - terms[-1]), v, rtol=1e-6)

    def test_coincident_sites(self):
        lat = Lattice([{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0., 0.)}], [(1., 0.)])
        with pytest.raises(ValueError, match='same position'):
            screened_coulomb(lat, 1., 1., 2.)


class TestWithSpin:
    def test_two_copies(self):
        ks = haldane(t2=.1, M=.3)
        ks.set_overlap([{'n': 1, 't': .1}])
        ks.set_params(x=1.)
        new = ks.with_spin()
        k = (.3, .7)
        assert np.allclose(new.get_ham(k), np.kron(ks.get_ham(k), np.eye(2)))
        assert np.allclose(new.get_overlap(k), np.kron(ks.get_overlap(k), np.eye(2)))
        assert new.spin and new.params == {'x': 1.}

    def test_value_functions(self):
        ks = KSpace(chain(2).lat)
        ks.set_hopping([{'n': 1, 't': lambda si, sj, t: t}])
        assert np.allclose(ks.with_spin().get_ham((.4,), t=2.), np.kron(ks.get_ham((.4,), t=2.), np.eye(2)))

    def test_rejections(self):
        with pytest.raises(ValueError, match='already spinful'):
            chain(2, spin=True).with_spin()
        with pytest.raises(ValueError, match='Floquet'):
            driven().with_spin()


def driven():
    ks = chain(2)
    return DrivenKSpace(ks, lambda k, t: ks.get_ham(k), 1.)


class TestValidation:
    def test_models(self):
        with pytest.raises(TypeError):
            hartree_fock(1, 1)
        with pytest.raises(ValueError, match='Floquet'):
            hartree_fock(driven(), 1)
        lossy = chain(2)
        lossy.set_onsite({'a': -1j})
        with pytest.raises(ValueError, match='Hermitian'):
            hartree_fock(lossy, 1)
        overlap = chain(2)
        overlap.set_overlap([{'n': 1, 't': .1}])
        with pytest.raises(ValueError):
            hartree_fock(overlap, 1)
        with pytest.raises(ValueError, match='start'):
            hartree_fock(chain(2), 1, start=chain(3))

    def test_arguments(self):
        ks = chain(2)
        for kwargs, match in [({'U': 1.}, 'spin'), ({'n_electrons': 3}, 'n_electrons'),
                              ({'n_electrons': .3}, 'integer'), ({'method': 'x'}, 'method'),
                              ({'magnetization': [(0, 0, 1)] * 2}, 'magnetization'),
                              ({'density': [1.]}, 'density'), ({'density': [1., 0.], 'start': ks}, 'start'),
                              ({'V': np.inf}, 'finite')]:
            with pytest.raises(ValueError, match=match):
                hartree_fock(**{'ks': ks, 'n_electrons': 1, 'nk': 4, **kwargs})
        for V in ('x', [{'n': 1, 't': 1j}], [{'n': 1, 't': lambda si, sj: 1.}]):
            with pytest.raises(TypeError):
                hartree_fock(ks, 1, V=V, nk=4)
        with pytest.raises(ValueError, match='screening'):
            screened_coulomb(ks.lat, 1., 1., 2., screening='metal')
        with pytest.raises(RuntimeError):
            hartree_fock(ks, 1, V=1., nk=4, max_iter=1, seed=0)
