'''
Tests of tbkit.bdg.bond_gap: superconducting pairing on the bonds.
'''
import numpy as np
import pytest

from tbkit import KSpace, Lattice, System, s_wave_gap
from tbkit.bdg import bdg_ham, bond_gap
from tbkit.bridges import finite_system
from tbkit.moire import supercell


def square():
    ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.), (0., 1.)]))
    ks.set_hopping([{'n': 1, 't': -1.}])
    return ks


def d_wave(x, y):
    return 0.3 * (x**2 - y**2)


@pytest.mark.parametrize('temperature', [0., 0.2])
def test_onsite_attraction(temperature):
    ks = square()
    res = bond_gap(ks, U=3., mu=-0.7, nk=6, temperature=temperature, tol=1e-10)
    ref = s_wave_gap(ks.finite_ham((6, 6), periodic=True), 3., mu=-0.7, temperature=temperature, tol=1e-10)
    assert np.isclose(res.delta[0], ref.delta[0], rtol=1e-6)
    # the bands of the model are the quasiparticle energies of the mesh
    en = res.kspace.get_bands(ks.mesh_grid(6)[1])
    assert np.allclose(en, res.energies)
    assert np.isclose(res.gap, np.abs(en).min(), rtol=1e-6)


def test_equal_to_finite_system():
    # two orbitals, complex hoppings and a repulsion on one of them
    ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0.4, 0.)}],
                        prim_vec=[(1., 0.), (0., 1.)]))
    ks.set_hopping([{'i': 0, 'j': 1, 'R': (0, 0), 't': 1.}, {'i': 0, 'j': 1, 'R': (-1, 0), 't': 0.6j},
                    {'i': 0, 'j': 0, 'R': (0, 1), 't': 0.5 * np.exp(0.4j)},
                    {'i': 1, 'j': 1, 'R': (0, 1), 't': -0.3}])
    V = [{'i': 0, 'j': 1, 'R': (0, 0), 't': 2.}, {'i': 0, 'j': 0, 'R': (0, 1), 't': 1.}]
    res = bond_gap(ks, V=V, U=[1., -0.5], mu=0.2, nk=4, temperature=0.1, tol=1e-10)
    # the gap equation, summed over the levels of the whole torus
    en, vec = np.linalg.eigh(res.kspace.finite_ham((4, 4), periodic=True))
    half = (vec * np.tanh(en / 0.2)) @ vec.conj().T / 2
    n = 2
    strength = {(0, 0, (0, 0)): 1., (1, 1, (0, 0)): -0.5, (0, 1, (0, 0)): 2., (1, 0, (0, 0)): 2.,
                (0, 0, (0, 1)): 1., (0, 0, (0, -1)): 1.}
    order = np.arange(16).reshape(4, 4)
    guesses = [order, order.T]                    # layout of the cells of finite_ham
    ok = []
    for cells in guesses:
        gaps = [strength[b['i'], b['j'], b['R']]
                * half[4 * cells[1, 1] + b['i'], 4 * cells[1 + b['R'][0], 1 + b['R'][1]] + n + b['j']]
                for b in res.bonds]
        ok.append(np.allclose(gaps, res.delta, atol=1e-8))
    assert any(ok)
    assert len(res.bonds) == 6


def test_free_energy():
    ks = square()
    par = dict(V=2., nk=24, temperature=0.1, delta0=d_wave, tol=1e-10)
    n, dn = 0.9, 1e-3
    res = bond_gap(ks, n_electrons=n, **par)
    f = [bond_gap(ks, n_electrons=n + s * dn, **par).free_energy for s in (-1, 1)]
    assert np.isclose(np.diff(f)[0] / (2 * dn), res.mu, rtol=1e-6, atol=1e-5)
    assert np.isclose(res.density.sum(), n, rtol=1e-6)
    # x bonds against y bonds
    delta = {b['R']: b['delta'] for b in res.bonds}
    assert np.isclose(delta[1, 0], -delta[0, 1], rtol=1e-6) and np.isclose(delta[1, 0], delta[-1, 0], rtol=1e-6)
    # stationary: other amplitudes of the same shape cost energy
    normal = bond_gap(ks, V=2., nk=24, temperature=2., n_electrons=n, delta0=d_wave)
    assert np.allclose(normal.delta, 0., atol=1e-6)


def test_keep_shape():
    ks = square()
    par = dict(V=2., n_electrons=0.95, nk=24, temperature=0.02)
    s_ext = bond_gap(ks, delta0=0.3, keep_shape=True, **par)
    d = bond_gap(ks, delta0=d_wave, keep_shape=True, **par)
    assert np.allclose(s_ext.delta, s_ext.delta[0])
    assert d.free_energy < s_ext.free_energy - 0.01
    free = bond_gap(ks, delta0=lambda x, y: d_wave(x, y) + 0.05, **par)
    assert np.isclose(free.free_energy, d.free_energy, rtol=1e-6)


def test_supercell():
    ks = square()
    par = dict(V=2., temperature=0.05, delta0=d_wave)
    one = bond_gap(ks, mu=-0.3, nk=8, **par)
    two = bond_gap(supercell(ks, [[2, 0], [0, 2]]), mu=-0.3, nk=4, **par)
    assert np.isclose(two.free_energy, 4 * one.free_energy, rtol=1e-6)
    assert np.allclose(np.abs(two.delta), abs(one.delta[0]), atol=1e-7)


def test_zero_temperature_energy():
    # half filling: mu = 0, and the energy at T -> 0
    ks = square()
    cold = bond_gap(ks, V=2., nk=8, delta0=d_wave, keep_shape=True)
    warm = bond_gap(ks, V=2., nk=8, delta0=d_wave, keep_shape=True, temperature=1e-3)
    assert np.isclose(cold.free_energy, warm.free_energy, rtol=1e-6, atol=0.02)
    assert np.isclose(cold.density[0], 1, rtol=1e-6)


def test_errors():
    ks = square()
    with pytest.raises(TypeError):
        bond_gap(ks.lat, V=1.)
    with pytest.raises(ValueError):
        bond_gap(ks.with_spin(), V=1., spinless=True)
    for kw in (dict(), dict(U=[1., 2.]), dict(V=1., n_electrons=2), dict(V=1., delta0=0.),
               dict(V=1., mixing=2.)):
        with pytest.raises(ValueError):
            bond_gap(ks, **kw)
    for kw in (dict(V=1., mu='a'), dict(V=1., n_electrons='a'), dict(V=1., delta0='a'),
               dict(V=1., keep_shape=1)):
        with pytest.raises(TypeError):
            bond_gap(ks, **kw)
    with pytest.raises(RuntimeError):
        bond_gap(ks, V=2., max_iter=2)


def test_finite_sample():
    ks = square()
    par = dict(U=0.4, temperature=0.05, delta0=d_wave, tol=1e-10)
    crystal = bond_gap(ks, V=2.5, mu=-0.4, nk=6, **par)
    sys = finite_system(ks, (6, 6), periodic=True)
    sys.get_ham()
    torus = bond_gap(sys, V=2.5, mu=-0.4, **par)
    assert torus.kspace is None and len(torus.bonds) == 36 * 5
    assert np.isclose(torus.free_energy / 36, crystal.free_energy, rtol=1e-6)
    assert np.allclose(torus.density, crystal.density[0])
    assert np.allclose(np.sort(torus.energies.ravel()), np.sort(crystal.energies.ravel()), atol=1e-8)
    # the attraction as a matrix, dense or sparse
    V = 2.5 * (sys.ham != 0).astype(float)
    for mat in (V, V.toarray()):
        assert np.allclose(bond_gap(sys, V=mat, mu=-0.4, **par).delta, torus.delta, atol=1e-8)


def test_finite_open_sample_with_onsite_attraction():
    # an open disordered sample against the onsite solver
    np.random.seed(5)
    sys = finite_system(square(), (4, 4))
    sys.set_onsite_dis(1.)
    sys.get_ham()
    ref = s_wave_gap(sys.ham, 3., mu=-0.5, temperature=0.05, tol=1e-10)
    res = bond_gap(sys, U=3., mu=-0.5, temperature=0.05, tol=1e-10)
    assert np.allclose(res.delta, ref.delta, atol=1e-7)
    # the gap equation of the bonds, from the matrix of the result
    res = bond_gap(sys, V=3., mu=-0.5, temperature=0.05, tol=1e-10, n_electrons=10.)
    assert np.isclose(res.density.sum(), 10., rtol=1e-6)
    en, vec = np.linalg.eigh(res.ham)
    half = (vec * np.tanh(en / 0.1)) @ vec.conj().T / 2
    assert np.allclose([3. * half[b['i'], 16 + b['j']] for b in res.bonds], res.delta, atol=1e-8)


@pytest.mark.parametrize('seed, disorder, kwargs', [
    (18, 1., {}), (35, 1., {}), (72, 1., {}), (156, 1., {}), (18, 1., {'U': -2.}),
    (4, 8., {'V': 1., 'n_electrons': 7., 'temperature': 0.02}),
])
def test_disordered_samples_at_fixed_filling(seed, disorder, kwargs):
    # the Anderson steps alone wander around the solution of these samples
    np.random.seed(seed)
    sys = finite_system(square(), (4, 4))
    sys.set_onsite_dis(disorder)
    sys.get_ham()
    kwargs = {'V': 3., 'U': 0., 'n_electrons': 10., 'temperature': 0.05, **kwargs}
    t, filling = kwargs['temperature'], kwargs['n_electrons']
    res = bond_gap(sys, mu=-0.5, tol=1e-10, **kwargs)
    assert np.isclose(res.density.sum(), filling, rtol=1e-6)
    en, vec = np.linalg.eigh(res.ham)
    half = (vec * np.tanh(en / (2 * t))) @ vec.conj().T / 2
    strength = [kwargs['U'] if b['i'] == b['j'] else kwargs['V'] for b in res.bonds]
    assert np.allclose([v * half[b['i'], 16 + b['j']] for v, b in zip(strength, res.bonds)], res.delta, atol=1e-8)
    # paired, below the free energy of the normal state
    levels = np.linalg.eigvalsh(sys.ham.toarray())
    low, high = -20., 20.
    for _ in range(100):
        mu = (low + high) / 2
        low, high = (mu, high) if np.sum(1 - np.tanh((levels - mu) / (2 * t))) < filling else (low, mu)
    normal = filling * mu - 2 * t * np.logaddexp(0., (mu - levels) / t).sum()
    assert np.max(np.abs(res.delta)) > 0.05 and res.free_energy < normal - 1e-3


def p_wave(x, y):
    return 0.3 * (x + 1j * y)


@pytest.mark.parametrize('temperature', [0., 0.1])
def test_equal_spins(temperature):
    # rotating the spins of a triplet changes nothing: two copies of spinless
    # electrons, or pairs of opposite spins
    ks = square()
    par = dict(V=3., mu=-1., nk=8, temperature=temperature, tol=1e-10)
    opposite = bond_gap(ks, delta0=p_wave, **par)
    one = bond_gap(ks, delta0=p_wave, spinless=True, **par)
    both = bond_gap(ks.with_spin(), delta0=lambda x, y: p_wave(x, y) * np.eye(2), **par)
    mixed = bond_gap(ks.with_spin(), delta0=p_wave, **par)
    assert abs(one.delta[0]) > 0.1
    assert np.allclose(np.abs(one.delta), np.abs(opposite.delta), atol=1e-8)
    for res, factor in [(one, 2), (both, 1), (mixed, 1)]:
        assert np.isclose(factor * res.free_energy, opposite.free_energy, rtol=1e-6)
        assert np.allclose(factor * res.density, opposite.density)
    for b in both.bonds:
        assert np.isclose(b['delta'], 0., atol=1e-9) if b['i'] != b['j'] else abs(b['delta']) > 0.1
    # antisymmetric: a model that bdg_ham accepts, with levels +-E
    en = one.kspace.get_bands(ks.mesh_grid(8)[1])
    assert np.allclose(np.sort(en.ravel()), np.sort(-en.ravel()))


def test_spinful_singlet():
    ks = square()
    par = dict(V=2., U=1., n_electrons=0.8, nk=8, temperature=0.05, tol=1e-10, delta0=0.2)
    ref, res = bond_gap(ks, **par), bond_gap(ks.with_spin(), **par)
    assert np.isclose(ref.mu, res.mu, rtol=1e-6) and np.isclose(ref.free_energy, res.free_energy, rtol=1e-6)
    for b in res.bonds:                 # iσ_y
        sign = 0 if b['i'] == b['j'] else 1 - 2 * b['i']
        gap = ref.delta[0] if b['R'] == (0, 0) else ref.delta[1]
        assert np.isclose(b['delta'], sign * gap, rtol=1e-6)


def test_spin_orbit_mixes_singlet_and_triplet():
    ks = square().with_spin()
    s = 0.5 * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]]])
    ks.set_hopping([{'i': 0, 'j': 0, 'R': (1, 0), 't': 1j * s[1]}, {'i': 0, 'j': 0, 'R': (0, 1), 't': -1j * s[0]}])
    par = dict(V=2.5, nk=8, temperature=0.05, tol=1e-10, delta0=0.2)
    res = bond_gap(ks, n_electrons=0.6, **par)
    size = {(b['i'], b['j'], b['R']): abs(b['delta']) for b in res.bonds}
    assert size[0, 1, (1, 0)] > 0.05 and size[0, 0, (1, 0)] > 0.01
    # dF/dn = mu checks the energy and the density together
    f = [bond_gap(ks, n_electrons=0.6 + d, **par).free_energy for d in (-0.005, 0.005)]
    assert np.isclose((f[1] - f[0]) / 0.01, res.mu, rtol=1e-6, atol=1e-4)


def test_finite_spinless_chain():
    # Kitaev chain with a self-consistent gap: Majorana end modes
    chain = System(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)]))
    chain.lat.get_lattice(n1=40)
    chain.set_hopping([{'n': 1, 't': -1.}])
    chain.get_ham()
    res = bond_gap(chain, V=3., n_electrons=20., spinless=True, delta0=lambda x, y: 0.3 * x, tol=1e-9)
    assert np.isclose(res.density.sum(), 20., rtol=1e-6)
    pairing = np.zeros((40, 40), dtype=complex)
    for b in res.bonds:
        pairing[b['i'], b['j']] = b['delta']
    assert np.allclose(bdg_ham(chain.ham, pairing, mu=res.mu).toarray(), res.ham)
    en = np.sort(np.abs(res.energies.ravel()))
    assert en[1] < 1e-4 and en[2] > 0.1


def test_finite_errors():
    ks = square()
    sys = finite_system(ks, (3, 3))
    with pytest.raises(RuntimeError):
        bond_gap(sys, V=1.)
    sys.get_ham()
    with pytest.raises(ValueError):
        bond_gap(sys)                                   # no interaction
    for V in (np.eye(9), np.triu(np.ones((9, 9)), 1), np.ones((3, 3)), 1j * np.ones((9, 9))):
        with pytest.raises(ValueError):
            bond_gap(sys, V=V)
    two = ks.with_spin().finite_ham((3, 3))
    sys.ham = type(sys.ham)(two)
    with pytest.raises(ValueError):
        bond_gap(sys, V=1.)                             # two orbitals per site
    for kw in ({'U': 1.}, {'delta0': 0.1}, {'n_electrons': 1.2}):
        with pytest.raises(ValueError):
            bond_gap(ks, V=1., spinless=True, **kw)
    with pytest.raises(ValueError):
        bond_gap(ks, V=1., delta0=lambda x, y: np.eye(2))
