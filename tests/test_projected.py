'''
Tests of tbkit.projected: hybrid Wannier functions of one band, and
disorder projected onto it.
'''
import numpy as np
import pytest

import tbkit.models as models
from tbkit.kspace import KSpace
from tbkit.projected import hybrid_wannier


def test_wannier_functions():
    # normalized, of the variance set by the quantum metric along a1, and
    # with centres that wind once around the cylinder
    ks = models.haldane(M=0.2)
    m = 12
    wan = hybrid_wannier(ks, 0, m)
    assert np.allclose(np.sum(np.abs(wan.functions) ** 2, axis=(1, 2)), 1., atol=1e-10)
    b1, b2 = np.array(ks.rec_vec)
    for j in (0, 5):
        k = np.arange(200)[:, None] / 200 * b1 + j / m * b2
        metric = ks.quantum_geometric_tensor(0, k).real
        assert np.isclose(np.mean(metric @ b1 @ b1) / (2 * np.pi) ** 2, wan.variances[j], rtol=1e-6)
    steps = np.diff(np.append(wan.centers, wan.centers[0]))
    winding = np.sum(steps - np.round(steps))
    assert np.isclose(winding, -ks.chern_number([0], nk=20), rtol=1e-6)


@pytest.mark.parametrize('twist', [0., 0.7])
def test_matrix_is_pvp(twist):
    # the spectrum of P V P on the same torus, by exact diagonalization
    ks, n1, m = models.qi_wu_zhang(-1.), 5, 4
    v = np.random.default_rng(0).random((n1, m, 2)) - 0.5
    ham = hybrid_wannier(ks, 0, m, twist=twist).matrix(v)
    assert np.allclose(ham, ham.conj().T, atol=1e-14)
    clean = ks.finite_ham((n1, m), periodic=True, twist=(0., twist))
    states = np.linalg.eigh(clean)[1][:, :n1 * m]
    exact = np.linalg.eigvalsh(states.conj().T @ (v.transpose(1, 0, 2).reshape(-1, 1) * states))
    assert np.allclose(np.linalg.eigvalsh(ham), exact, atol=1e-7)


def _atomic():
    # no hopping: the band is the orbital 'a' of every cell
    ks = KSpace(models.qi_wu_zhang().lat)
    ks.set_onsite({'a': -1., 'b': 1.})
    return ks


def test_uncoupled_slices():
    # Wannier functions of one orbital each: nothing propagates
    ks = _atomic()
    wan = hybrid_wannier(ks, 0, 3)
    assert wan.functions.shape == (3, 1, 2)
    v = np.random.default_rng(1).random((4, 3, 2))
    assert np.allclose(np.linalg.eigvalsh(wan.matrix(v)), np.sort(v[..., 0].ravel()), atol=1e-12)


def test_strip_of_streamed_disorder():
    # a strip long enough for its Green's function to have decayed: the same
    # exponent from dense matrices of the same disorder
    ks, m, w = models.qi_wu_zhang(-2.5), 2, 1.3
    wan = hybrid_wannier(ks, 0, m)
    res = wan.localization_length([0.05, 0.1], disorder=w, n_slices=4000, n_warmup=0, tol=1e-6, seed=3)
    res2 = wan.localization_length(0.05, disorder=w, n_slices=4000, n_warmup=0, tol=1e-6, seed=3)
    assert res.exponents.shape == (2, 1)
    assert np.isclose(res.exponents[0, 0], res2.exponents[0, 0], rtol=1e-6)
    assert np.allclose(res.localization_length, 1 / res.exponents[:, 0])
    n1, rates = 60, []
    rng = np.random.default_rng(4)
    e = 0.05
    for _ in range(60):
        v = np.zeros((n1 + 40, m, 2))
        v[:] = w * (rng.random(v.shape) - 0.5)
        ham = wan.matrix(v)[:n1 * m, :n1 * m]           # an open piece of the torus
        g = np.linalg.inv(e * np.eye(n1 * m) - ham)
        norms = [np.log(np.linalg.norm(g[10 * m:11 * m, x * m:(x + 1) * m])) for x in (15, 45)]
        rates.append((norms[0] - norms[1]) / 30)
    error = np.hypot(np.std(rates) / np.sqrt(len(rates)), res.error[0])
    assert abs(np.mean(rates) - res.exponents[0, 0]) < 4 * error


def test_chern_band_keeps_an_extended_energy():
    chern = [m * hybrid_wannier(models.qi_wu_zhang(-1.), 0, m).localization_length(
        [0., 0.2], n_slices=4000, tol=1e-3, seed=m).exponents[:, 0] for m in (4, 10)]
    assert np.isclose(chern[1][0], chern[0][0], rtol=1e-6, atol=0.2)           # M / xi is constant at the centre
    assert chern[1][1] > 1.4 * chern[0][1]                # and grows in the tail


def test_validation():
    ks = models.qi_wu_zhang(-1.)
    with pytest.raises(TypeError):
        hybrid_wannier(1, 0, 4)
    with pytest.raises(ValueError):
        hybrid_wannier(models.ssh(), 0, 4)
    with pytest.raises(ValueError):
        hybrid_wannier(ks, 2, 4)
    with pytest.raises(ValueError):
        hybrid_wannier(ks, 0, 4, n_k=3)
    with pytest.raises(ValueError, match='touch'):
        hybrid_wannier(models.qi_wu_zhang(-2.), 0, 4)
    with pytest.raises(ValueError, match='raise n_k'):
        hybrid_wannier(ks, 0, 4, n_k=8)
    with pytest.raises(ValueError, match=r'\(0, 1\)'):
        hybrid_wannier(ks, 0, 4, tol=1.)
    wan = hybrid_wannier(ks, 0, 4)
    for bad in (np.zeros((3, 4)), np.zeros((3, 5, 2)), np.full((3, 4, 2), np.nan), np.zeros((3, 4, 2), complex)):
        with pytest.raises(ValueError, match='potential'):
            wan.matrix(bad)
    with pytest.raises(ValueError):
        wan.localization_length(0., disorder=0.)
    with pytest.raises(ValueError):
        wan.localization_length(0., n_chunks=1)
