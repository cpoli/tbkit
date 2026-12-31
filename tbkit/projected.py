r'''
Disorder projected onto one band.

When the disorder is weak compared with the gaps around a band, but strong
compared with its width, the states of the band are those of

.. math::

    H = P\,V\,P\, ,

with :math:`P` the projector on the band and :math:`V` a random onsite
potential. The band energy drops out, and what is left of the clean model
is the geometry of its Bloch states: a band with a Chern number keeps a
delocalized energy, as a Landau level does, and a trivial one localizes
entirely.

*hybrid_wannier* builds an orthonormal basis of the band on a cylinder of
*width* cells around :math:`\mathbf{a}_2`: states with a momentum
:math:`k_2` around the cylinder, maximally localized along
:math:`\mathbf{a}_1`. In one dimension these are the parallel transport of
the Bloch states along :math:`k_1`, with the Berry phase spread uniformly
(Marzari and Vanderbilt 1997). Written in this basis, *PVP* is a strip whose
slices (one cell of :math:`\mathbf{a}_1`, *width* states) are coupled over
the extent of the Wannier functions: *HybridWannier.matrix* gives it on a
torus, and *HybridWannier.localization_length* streams it slice by slice
along a strip of any length.
'''
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

import tbkit.error_handling as error_handling
from tbkit.kspace import KSpace
from tbkit.localization import Lyapunov


@dataclass
class HybridWannier:
    r'''
    Hybrid Wannier functions of one band (*hybrid_wannier*),

    .. math::

        |X, j\rangle = \frac{1}{\sqrt M}\sum_{x, y, o} w_j(x - X, o)\,
        e^{i k_j y}\,|x, y, o\rangle\, ,\qquad k_j = \frac{2\pi j + \theta}{M}\, .

    * **functions** -- Complex ndarray, shape (M, 2*h + 1, norb).
      :math:`w_j(d, o)` for the cells :math:`d = -h, \dots, h`.
    * **centers** -- Real ndarray, shape (M,). Mean position of
      :math:`|0, j\rangle` along :math:`\mathbf{a}_1`, in cells, within half a cell
      of 0. It winds by minus the Chern number, up to its jumps by one
      cell, as *j* goes around the cylinder.
    * **variances** -- Real ndarray, shape (M,). Variance of the position,
      in cells squared.
    '''
    #: The hybrid Wannier functions :math:`w_j(d, o)`.
    functions: NDArray[np.complex128]
    #: Their mean positions, in cells.
    centers: NDArray[np.float64]
    #: The variances of their positions, in cells squared.
    variances: NDArray[np.float64]

    def matrix(self, potential: ArrayLike) -> NDArray[np.complex128]:
        r'''
        Get the matrix :math:`\langle X, j|V|X', j'\rangle` of an onsite
        potential on a torus: *PVP* in the space of the band.

        Parameters
        ----------
        potential : Real array, shape (n1, M, norb)
            The potential on orbital *o* of cell :math:`(x, y)`, with
            *M* the width of the cylinder.

        Returns
        -------
        ham : Complex ndarray, shape (n1*M, n1*M)
            Hermitian. State :math:`|X, j\rangle` is row :math:`XM + j`.
        '''
        m, extent, norb = self.functions.shape
        potential = np.asarray(potential)
        error_handling.cylinder_potential(potential, m, norb)
        n1 = len(potential)
        h = extent // 2
        columns = np.fft.fft(potential, axis=1)[(np.arange(n1 + 4 * h) - h) % n1]
        ham = np.zeros((n1, m, n1, m), dtype='c16')
        rows = np.arange(n1)
        for shift in range(2 * h + 1):
            block = _couplings(_products(self.functions, shift), columns[:n1 + 2 * h])
            cols = (rows + shift) % n1
            ham[rows, :, cols, :] += block
            if shift:
                ham[cols, :, rows, :] += block.conj().transpose(0, 2, 1)
        return ham.reshape(n1 * m, n1 * m)

    def localization_length(
        self, energies: ArrayLike, disorder: float = 1., n_slices: int = 10000, n_warmup: int = 200,
        n_chunks: int = 20, tol: float = 1e-4, seed=None,
    ) -> Lyapunov:
        r'''
        Get the localization length along :math:`\mathbf{a}_1` of the band
        on an infinitely long cylinder, with an onsite potential uniform in
        :math:`[-W/2, W/2]`, independent on every orbital.

        The disorder is drawn, projected and discarded slice by slice, and
        the Green's function between the ends of the strip,

        .. math::

            \gamma = -\lim_{L\to\infty}\frac{1}{L}\,\ln\lVert G_{1L}(E)\rVert\, ,

        comes from the recursive method of MacKinnon and Kramer. Unlike the
        transfer matrix of *localization.lyapunov_exponents*, it does not
        invert the coupling to the farthest slice, which is exponentially
        small here.

        Parameters
        ----------
        energies : Real number or array
            Several energies share the same disorder. *PVP* has no other
            scale than *disorder*, and its spectrum is symmetric about 0 on
            average.
        disorder : Positive real, default 1
            Width *W* of the distribution.
        n_slices : Positive integer, default 10000
            Slices (cells along :math:`\mathbf{a}_1`) averaged over,
            rounded up to whole pieces.
        n_warmup : Positive integer or zero, default 200
            Slices propagated first.
        n_chunks : Integer, at least 2, default 20
            Pieces of the strip for the error estimate.
        tol : Real number in (0, 1), default 1e-4
            Matrix elements between slices so far apart that all of them
            together are below *tol* (relative to those within a slice) are
            left out, as are the tails of the Wannier functions of
            total weight below the square of *tol*.
        seed : Integer or None, default None
            Seed of the disorder.

        Returns
        -------
        result : :class:`tbkit.localization.Lyapunov`
            Lengths are in cells, and *exponents*, shape (n_e, 1), holds the
            smallest exponent only.

        Notes
        -----
        A localization length much longer than the Wannier functions, such
        as near the critical energy of a Chern band, does not depend on
        *tol*. One comparable to them does: the matrix elements of *PVP*
        decay no faster than the Wannier functions, which bounds the decay
        of its states from below, so that *tol* must then be lowered until
        the result settles.
        '''
        error_handling.frequencies(energies, 'energies')
        en = np.atleast_1d(np.asarray(energies, dtype='f8'))
        error_handling.positive_real(disorder, 'disorder')
        error_handling.positive_int(n_slices, 'n_slices')
        error_handling.positive_int_zero(n_warmup, 'n_warmup')
        error_handling.transfer_chunks(n_chunks, n_slices, 1)
        error_handling.open_unit(tol, 'tol')

        products = self._truncated(tol)
        reach = max(len(products) - 1, 1)
        n_warm = -(-n_warmup // reach)
        n_piece = -(-n_slices // (n_chunks * reach))
        blocks = _strip(products, disorder, np.random.default_rng(seed))
        ends = n_warm + n_piece * np.arange(n_chunks + 1)
        logs = -np.diff(_log_greens(blocks, en, len(self.functions), ends), axis=0)
        gammas = logs / (n_piece * reach)
        gamma = gammas.mean(axis=0)
        error = gammas.std(axis=0, ddof=1) / np.sqrt(n_chunks)
        return Lyapunov(gamma[:, None], error, 1 / gamma, error / gamma ** 2)

    def _truncated(self, tol: float) -> list[NDArray[np.complex128]]:
        '''
        Private method. The products of Wannier functions (*_products*) of
        the slice separations 0, 1, ... kept at the tolerance *tol*.
        '''
        h = self.functions.shape[1] // 2
        weight = np.sum(np.abs(self.functions) ** 2, axis=2).max(axis=0)
        outside = [weight[:h - d].sum() + weight[h + d + 1:].sum() for d in range(h + 1)]
        cut = int(np.argmax(np.array(outside) < tol ** 2))
        w = self.functions[:, h - cut:h + cut + 1]
        products = [_products(w, shift) for shift in range(2 * cut + 1)]
        norms = np.array([np.linalg.norm(p) for p in products])
        beyond = np.append(np.cumsum(norms[::-1])[::-1][1:], 0.)
        return products[:int(np.argmax(beyond < tol * norms[0])) + 1]


def _products(w: NDArray[np.complex128], shift: int) -> NDArray[np.complex128]:
    r'''
    Private function. The products :math:`w_j^*(d, o)\,w_{j'}(d - s, o)/M` of
    functions *s* = *shift* slices apart, shape (M, M, 2*h + 1, norb),
    ordered as :math:`[q, j]` with :math:`j' = j - q`: all that a component
    *q* of the potential around the cylinder multiplies.
    '''
    m, extent, _ = w.shape
    moved = np.zeros_like(w)
    moved[:, shift:] = w[:, :extent - shift]
    j = np.arange(m)
    return np.array([w.conj() * moved[(j - q) % m] for q in range(m)]) / m


def _couplings(products: NDArray[np.complex128], columns: NDArray[np.complex128]) -> NDArray[np.complex128]:
    r'''
    Private function. The blocks :math:`\langle X, j|V|X + s, j'\rangle`,
    shape (n, M, M), of the *n* slices X whose Wannier functions fit in
    *columns*, shape (n + 2*h, M, norb): the potential of consecutive cells,
    Fourier transformed around the cylinder.
    '''
    m, _, extent, norb = products.shape
    n = len(columns) - extent + 1
    windows = np.lib.stride_tricks.sliding_window_view(columns, extent, axis=0)      # (n, M, norb, extent)
    out = np.empty((n, m, m), dtype='c16')
    j = np.arange(m)
    for q in range(m):
        left = windows[:, q].transpose(0, 2, 1).reshape(n, extent * norb)
        out[:, j, (j - q) % m] = left @ products[q].reshape(m, extent * norb).T
    return out


def _strip(
    products: list[NDArray[np.complex128]], disorder: float, rng: np.random.Generator, n_batch: int = 16,
) -> Iterator[NDArray[np.complex128]]:
    '''
    Private function. Endless strip of projected disorder: the rows
    (H, V), shape (size, 2*size), of each group of slices, with H its
    Hamiltonian and V its coupling to the next group. A group is as many
    slices as the couplings reach, so that only neighbouring groups are
    coupled. The array is overwritten after *n_batch* groups.
    '''
    m, _, extent, norb = products[0].shape
    n_shift = len(products)
    reach = max(n_shift - 1, 1)
    n, size = n_batch * reach, reach * m
    # [q]: from the potential in the window of a slice to its couplings (shift, j)
    maps = np.stack(products, axis=1).reshape(m, n_shift * m, extent * norb).swapaxes(1, 2).copy()
    j = np.arange(m)
    q = (j[:, None] - j) % m
    rows = np.zeros((n_batch, reach, m, 2 * size), dtype='c16')
    item = rows.itemsize
    # rows as [group, slice a, j, shift, j'], the slice of j' being a + shift
    band = np.lib.stride_tricks.as_strided(
        rows, (n_batch, reach, m, n_shift, m),
        (rows.strides[0], rows.strides[1] + m * item, rows.strides[2], m * item, item))

    def draw(length):
        return np.fft.fft(disorder * (rng.random((length, m, norb)) - 0.5), axis=1).swapaxes(0, 1).reshape(m, -1)

    columns = draw(extent - 1)
    while True:
        columns = np.concatenate([columns[:, columns.shape[1] - (extent - 1) * norb:], draw(n)], axis=1)
        windows = np.lib.stride_tricks.sliding_window_view(columns, extent * norb, axis=1)[:, ::norb]
        block = (windows @ maps).reshape(m, n_batch, reach, n_shift, m)
        for i in j:
            band[:, :, i] = block[q[i], :, :, :, i].transpose(1, 2, 3, 0)
        for a in range(1, reach):
            rows[:, a, :, :a * m] = rows[:, :a, :, a * m:(a + 1) * m].reshape(n_batch, a * m, m).conj().swapaxes(1, 2)
        yield from rows.reshape(n_batch, size, 2 * size)


def _log_greens(
    blocks: Iterator[NDArray[np.complex128]], en: NDArray[np.float64], m: int, ends: NDArray[np.int64],
) -> NDArray[np.float64]:
    r'''
    Private function. The logarithm of the norm of :math:`G_{1n}(E)` between
    the first and the last group of the strips of *n* = *ends* groups of
    *blocks* (_strip), shape (len(ends), n_e), and 0 for *n* = 0.

    The block tridiagonal :math:`H - E` is factorized as
    :math:`R^\dagger D R`, a few slices of *m* states at a time: all but the
    inverses of these small pivots are matrix products, much faster than the
    inverse of a whole group. The pivots are kept exactly Hermitian, without
    which rounding errors grow along the strip. The rows of
    :math:`G_{1n}`, fewer and fewer of which are independent, are rotated and
    those that do not count any more are dropped.
    '''
    first = next(blocks)
    size, n_e = len(first), len(en)
    step = m * max(1, 16 // m)
    diag = np.arange(size)
    schur = np.tile(first[:, :size], (n_e, 1, 1))
    schur[:, diag, diag] -= en[:, None]
    coupling = first[:, size:].copy()
    # rows of D R, their adjoint, and rows of R
    upper = np.zeros((n_e, size, 2 * size), dtype='c16')
    lower = np.zeros((n_e, 2 * size, size), dtype='c16')
    unit = np.zeros_like(upper)
    prop = np.tile(np.eye(size, dtype='c16'), (n_e, 1, 1))
    log, logs = np.zeros(n_e), np.zeros((len(ends), n_e))
    for i in range(1, ends[-1] + 1):
        here = ends == i
        if here.any():
            logs[here] = log + np.log(np.linalg.norm(prop @ np.linalg.inv(schur), axis=(1, 2)))
            if i == ends[-1]:
                break
        for a in range(0, size, step):
            b = min(a + step, size)
            end = min(b + size, 2 * size)
            row = upper[:, a:b, a:end]
            row[:, :, :size - a] = schur[:, a:b, a:]
            row[:, :, size - a:] = coupling[a:b, :end - size]
            if a:
                row -= lower[:, a:b, :a] @ unit[:, :a, a:end]
                prop[:, :, a:b] -= prop[:, :, :a] @ unit[:, :a, a:b]
            pivot = row[:, :, :b - a]
            pivot = np.linalg.inv(pivot + pivot.conj().swapaxes(1, 2))
            pivot = pivot + pivot.conj().swapaxes(1, 2)
            np.matmul(pivot, row[:, :, b - a:], out=unit[:, a:b, b:end])
            np.conjugate(row[:, :, b - a:].swapaxes(1, 2), out=lower[:, b:end, a:b])
        new = next(blocks)
        np.matmul(lower[:, size:], unit[:, :, size:], out=schur)
        np.subtract(new[:, :size], schur, out=schur)
        schur[:, diag, diag] -= en[:, None]
        coupling[:] = new[:, size:]
        prop = prop @ unit[:, :, size:]
        if prop.shape[1] > 1:
            weight, vec = np.linalg.eigh(prop @ prop.conj().swapaxes(1, 2))
            keep = max(1, int(np.sum(weight > 1e-15 * weight[:, -1:], axis=1).max()))
            prop = vec[:, :, -keep:].conj().swapaxes(1, 2) @ prop
        norm = np.linalg.norm(prop, axis=(1, 2))
        prop /= norm[:, None, None]
        log = log + np.log(norm)
    return logs


def hybrid_wannier(
    ks: KSpace, band: int, width: int, n_k: int = 128, twist: float = 0., tol: float = 1e-8,
) -> HybridWannier:
    r'''
    Get the maximally localized hybrid Wannier functions of one isolated
    band of a 2D model, on a cylinder of *width* cells around
    :math:`\mathbf{a}_2`.

    Parameters
    ----------
    ks : :class:`KSpace`
        Hermitian 2D model with orthonormal orbitals.
    band : Integer
        Band index, from 0 at the bottom. It must touch no other band.
    width : Positive integer
        Cells *M* around the cylinder.
    n_k : Positive integer, default 128
        Points along :math:`k_1`. The functions decay exponentially, over a
        distance that grows as the gap closes, and must vanish within
        ``n_k / 2`` cells.
    twist : Real number, default 0
        Phase :math:`\theta` around the cylinder (a flux through it).
    tol : Real number in (0, 1), default 1e-8
        Cells where every function is below *tol* are left out at both ends.

    Returns
    -------
    wannier : :class:`HybridWannier`

    Examples
    --------
    Example usage::

        wan = hybrid_wannier(models.qi_wu_zhang(m=-1.), band=0, width=8)
        wan.localization_length([0., 0.1], n_slices=10 ** 5).localization_length
    '''
    error_handling.kspace(ks, KSpace)
    ks._check_static()
    error_handling.dim_exact(ks.dim, 2)
    error_handling.hermitian_model(ks.is_hermitian())
    error_handling.no_overlap(ks._overlap_hop)
    error_handling.band_index(band, ks.norb)
    error_handling.positive_int(width, 'width')
    error_handling.positive_int(n_k, 'n_k')
    error_handling.nk_min((n_k,), 4)
    error_handling.real_number(twist, 'twist')
    error_handling.open_unit(tol, 'tol')

    k1 = np.arange(n_k) / n_k
    k2 = (np.arange(width) + twist / (2 * np.pi)) / width
    frac = np.array([(a, b) for b in k2 for a in k1])
    en, vn = ks._eigs(frac @ ks.rec_vec_k, eigenvec=True)
    error_handling.isolated_bands(en, [band])
    v = vn[:, :, band].reshape(width, n_k, ks.norb)

    # overlaps of neighbours along k1, with the positions along a1 (in cells)
    r1 = ks.orbital_positions() @ np.asarray(ks.rec_vec[0]) / (2 * np.pi)
    links = np.einsum('jko,jko,o->jk', v.conj(), np.roll(v, -1, axis=1), np.exp(-2j * np.pi * r1 / n_k))
    angles = np.angle(links)
    berry = angles.sum(axis=1)
    berry -= 2 * np.pi * np.round(berry / (2 * np.pi))
    gauge = np.exp(1j * (np.outer(berry, k1) - np.cumsum(angles, axis=1) + angles))
    # w(d) = sum_k e^{2 pi i k d} g_k v_k / n_k, for d from -half to half
    w = np.fft.ifft(gauge[:, :, None] * v, axis=1)
    half = (n_k - 1) // 2
    w = w[:, np.arange(-half, half + 1)]
    size = np.abs(w).max(axis=(0, 2))
    error_handling.wannier_tails(max(size[0], size[-1]), tol)
    far = np.maximum(size, size[::-1])[half:]
    reach = int(np.flatnonzero(far >= tol)[-1])
    w = w[:, half - reach:half + reach + 1]
    x = np.arange(-reach, reach + 1)[:, None] + r1
    density = np.abs(w) ** 2
    centers = np.sum(density * x, axis=(1, 2))
    variances = np.sum(density * x ** 2, axis=(1, 2)) - centers ** 2
    return HybridWannier(w, centers, variances)
