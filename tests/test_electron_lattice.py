'''
Tests of tbkit.meanfield.electron_lattice: electrons coupled to the lattice.
'''
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from tbkit import KSpace, Lattice, exact_diagonalization, hubbard_mean_field
from tbkit.meanfield import electron_lattice
from tbkit.moire import supercell


def chain(period=2, t=-1.):
    ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}], prim_vec=[(1., 0.)]))
    ks.set_hopping([{'n': 1, 't': t}])
    return supercell(ks, [[period]])


@pytest.mark.parametrize('temperature', [0., 0.1])
def test_dimerized_chain(temperature):
    res = electron_lattice(chain(), 1, beta=1.2, K=1.5, nk=40, temperature=temperature, seed=0, tol=1e-9)
    k = 2 * np.pi * np.arange(40) / 40

    def free_energy(s):
        en = np.abs(1 - 1.2 * s + (1 + 1.2 * s) * np.exp(1j * k))
        band = -en.mean() if temperature == 0 \
            else -2 * temperature * np.mean(np.logaddexp(en / 2 / temperature, -en / 2 / temperature))
        return band + 1.5 * s ** 2

    best = minimize_scalar(free_energy, bounds=(0., 0.8), method='bounded', options={'xatol': 1e-10})
    assert best.x > 0.1
    assert np.allclose(np.abs(res.strains), best.x, atol=1e-6)
    assert np.isclose(res.strains.sum(), 0., atol=1e-10)
    assert np.isclose(res.free_energy, best.fun, rtol=1e-6)
    assert np.isclose(res.elastic_energy, 1.5 * best.x ** 2, rtol=1e-6)
    assert np.allclose(res.displacements.sum(axis=0), 0.)
    assert res.bonds[0]['strain'] == res.strains[0]


def test_distortion_melts():
    res = electron_lattice(chain(), 1, beta=1.2, K=1.5, nk=40, temperature=0.8, seed=0)
    assert np.allclose(res.strains, 0., atol=1e-6)


def test_ring_against_exact_diagonalization():
    # six sites, both spins, complex hoppings: a ring with a flux
    ks = chain(6, t=-np.exp(0.1j)).with_spin()
    res = electron_lattice(ks, 6, beta=1., K=1., nk=1, seed=3, tol=1e-9)
    ham = res.kspace.finite_ham((1,), periodic=True)[::2, ::2]
    exact = exact_diagonalization(ham, 3, 3)
    assert np.isclose(res.energy - exact.energies[0], res.elastic_energy, rtol=1e-6)
    assert np.abs(res.strains).max() > 0.1
    # a minimum: every displaced site costs energy
    for site in range(6):
        for step in (-0.02, 0.02):
            u = res.displacements.copy()
            u[site, 0] += step
            s = np.array([(u[b['j']] - u[b['i']])[0] * (1 if (b['j'] - b['i']) % 6 == 1 else -1)
                          for b in res.bonds])
            other = np.zeros((6, 6), dtype='c16')
            for b, x in zip(res.bonds, s):
                forward = (b['j'] - b['i']) % 6 == 1
                other[b['i'], b['j']] = -np.exp(0.1j if forward else -0.1j) * (1 - x)
            other += other.conj().T
            assert exact_diagonalization(other, 3, 3).energies[0] + np.sum(s ** 2) / 2 > res.energy


def test_interacting_ring():
    # a list of springs, and a repulsion that weakens the distortion
    ks = chain(6).with_spin()
    springs = [{'i': i, 'j': (i + 1) % 6, 'R': (int(i == 5),), 't': 1.} for i in range(6)]
    free = electron_lattice(ks, 6, beta=springs, K=springs, nk=1, seed=3)
    res = electron_lattice(ks, 6, beta=springs, K=springs, U=1., nk=1, displacements=free.displacements)
    ham = np.zeros((6, 6))
    for b in res.bonds:
        ham[b['i'], b['j']] = ham[b['j'], b['i']] = -(1 - b['strain'])
    ref = hubbard_mean_field(ham, 1., 6, seed=0)
    assert np.isclose(res.energy - ref.energy, res.elastic_energy, rtol=1e-6)


def test_uncoupled_bonds_and_second_neighbours():
    # hoppings without coupling are left alone
    ks = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (0.5, 0.)}],
                        prim_vec=[(1., 0.)]))
    ks.set_hopping([{'n': 1, 't': -1.}, {'n': 2, 't': 0.1}])
    res = electron_lattice(ks, 1, beta=1., K=1.5, nk=20, seed=0)
    second = [t for i, j, R, t in res.kspace._hop if i == j]
    assert np.allclose(second, 0.1)
    assert res.electrons.gap > 0.1


def test_errors():
    ks = chain()
    with pytest.raises(ValueError, match='at least one bond'):
        electron_lattice(ks, 1, beta=0., K=1.)
    with pytest.raises(ValueError, match='positive spring'):
        electron_lattice(ks, 1, beta=1., K=-1.)
    bond = [{'i': 0, 'j': 1, 'R': (0,), 't': 1.}]
    four = chain(4)
    with pytest.raises(ValueError, match='free to change'):
        electron_lattice(four, 2, beta=1., K=bond)
    with pytest.raises(ValueError, match='displacements must be finite'):
        electron_lattice(ks, 1, beta=1., K=1., displacements=[0., 1.])
    with pytest.raises(RuntimeError, match='electron_lattice'):
        electron_lattice(ks, 1, beta=1., K=1., max_iter=1, seed=0)
    same = KSpace(Lattice(unit_cell=[{'tag': 'a', 'r0': (0., 0.)}, {'tag': 'b', 'r0': (1e-5, 0.)}],
                          prim_vec=[(1., 0.)]))
    same.set_hopping([{'i': 0, 'j': 1, 'R': (0,), 't': 1.}])
    with pytest.raises(ValueError, match='different positions'):
        electron_lattice(same, 1, beta=bond, K=bond)
