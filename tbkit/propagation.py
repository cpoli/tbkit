r"""
Time evolution of a wavefunction on a finite lattice.

*get_propagation* solves the Schrodinger equation and stores the wavefunction
at every step in *Propagation.prop*. The other methods plot it or animate it.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sparse
import scipy.sparse.linalg as spla
import scipy.linalg as sla
from scipy.fft import dct
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
import os
import tbkit.error_handling as error_handling
import tbkit.kpm as kpm
from tbkit.lattice import Lattice



#: Up to this many sites (and for at least as many steps as sites), steps
#: under a fixed Hamiltonian use the dense Crank-Nicolson propagator,
#: advanced a block of steps per matrix product (*_evolve*).
_DENSE_MAX = 256
#: The same for a Hermitian Hamiltonian, whose alternative (Chebyshev
#: windows, *_chebyshev_steps*) is faster than sparse LU.
_DENSE_MAX_HERMITIAN = 160
#: Pumping solves its interpolated steps in LAPACK band storage when the
#: Hamiltonians' lower plus upper bandwidth is at most this; else sparse LU.
_BAND_MAX = 64
#: Larger Hermitian Hamiltonians: steps per Chebyshev window of *_evolve*
#: chosen so that the window spans about this much scaled phase
#: (:math:`a\,dz\,W`, *a* the half-width of the spectrum), within
#: [8, 128]; coefficients below *_CHEB_TOL* are dropped.
_CHEB_PHASE = 10.
_CHEB_TOL = 1e-14
#: ... and are used only with at most this many sparse products per step
#: (large :math:`a\,dz`, where the poles of the Crank-Nicolson step come
#: close to the spectrum); else sparse LU.
_CHEB_PRODUCTS = 4


def _cn_matrix(ham, dz: float):
    r'''
    Private function. The Crank-Nicolson matrix
    :math:`A = i - \tfrac{dz}{2}H` (sparse CSC). One step is
    :math:`\psi \mapsto A^{-1}(i + \tfrac{dz}{2}H)\psi = 2i A^{-1}\psi - \psi`,
    since :math:`i + \tfrac{dz}{2}H = 2i - A`: one solve, no product with *H*.
    '''
    ham = sparse.csc_matrix(ham, dtype='c16')
    return (sparse.identity(ham.shape[0], dtype='c16', format='csc') * 1j - 0.5 * dz * ham).tocsc()


def _normalize(rows):
    '''Private function. Normalize each row (state) in place.'''
    real = rows.view('f8')
    rows *= (1 / np.sqrt(np.einsum('...i,...i->...', real, real)))[..., None]


def _interpolated_solver(mats):
    r'''
    Private function. Solver of :math:`((1-c)A_j + cA_{j+1})x = b` for the
    Crank-Nicolson matrices *mats* of a pumping, with a fresh factorization
    per call. Banded matrices (lower plus upper bandwidth at most
    *_BAND_MAX*, as for chains) go to *scipy.linalg.solve_banded*, whose
    cost grows only linearly with the number of sites; others to sparse LU.
    '''
    coos = [a.tocoo() for a in mats]
    offsets = np.concatenate([coo.col - coo.row for coo in coos])
    upper, lower = max(int(offsets.max()), 0), max(int(-offsets.min()), 0)
    if lower + upper > _BAND_MAX:
        return lambda j, c, b: spla.splu(((1-c) * mats[j] + c * mats[j+1]).tocsc()).solve(b)
    bands = []
    for coo in coos:
        ab = np.zeros((lower + upper + 1, coo.shape[1]), 'c16')
        np.add.at(ab, (upper + coo.row - coo.col, coo.col), coo.data)
        bands.append(ab)
    return lambda j, c, b: sla.solve_banded(
        (lower, upper), (1-c) * bands[j] + c * bands[j+1], b, overwrite_ab=True, check_finite=False)


def _cn_chebyshev(a: float, b: float, dz: float, w: int) -> NDArray[np.complex128]:
    r'''
    Private function. Chebyshev coefficients ``C[k-1, m]`` of
    :math:`f(E)^k`, :math:`k = 1 \dots w`, in the scaled energy
    :math:`x = (E - b)/a`, where
    :math:`f(E) = (1 - \tfrac{i}{2}E\,dz)/(1 + \tfrac{i}{2}E\,dz)` is the
    Crank-Nicolson step. All of them from one DCT of the values at the
    Chebyshev nodes, sampled finely enough that the dropped tail
    (below *_CHEB_TOL*) is resolved.
    '''
    order = a * dz * w
    n_nodes = 2 * int(order + 10 * order ** (1/3) + 30)
    while True:
        x = np.cos(np.pi * (np.arange(n_nodes) + 0.5) / n_nodes)
        f = (1 - 0.5j * dz * (a * x + b)) / (1 + 0.5j * dz * (a * x + b))
        coef = dct(f[:, None] ** np.arange(1, w + 1), type=2, axis=0) / n_nodes
        coef[0] /= 2
        kept = np.nonzero(np.abs(coef).max(axis=1) > _CHEB_TOL)[0]
        m = int(kept[-1]) + 1 if len(kept) else 1
        if m < n_nodes // 2:
            return np.ascontiguousarray(coef[:m].T)
        n_nodes *= 2


def _chebyshev_steps(ham, dz: float, out, norm: bool) -> bool:
    r'''
    Private function. *_evolve* for a Hermitian *ham*: :math:`W` steps are
    :math:`f(H)^k\psi = \sum_m C_{km}T_m(\tilde H)\psi` (*_cn_chebyshev*),
    so a window costs the :math:`M` vectors :math:`T_m(\tilde H)\psi` of the
    recursion (*kpm._Operator*, about :math:`a\,dz\,W + 20` sparse products)
    plus one matrix product for all its states, instead of :math:`W` sparse
    LU solves. :math:`|f| = 1` on the spectrum, and the truncation error per
    window is about *_CHEB_TOL*: the same states as stepping to about
    :math:`10^{-13}`. Returns False, *out* untouched, when that takes more
    than *_CHEB_PRODUCTS* sparse products per step.
    '''
    steps, n = out.shape
    e_min, e_max = kpm.spectral_bounds(ham)
    if e_max - e_min < 1e-9:  # a multiple of the identity: widen the window
        e_min, e_max = e_min - 1., e_max + 1.
    op, a, b = kpm._rescale(ham, (e_min, e_max))  # op: 2 H~
    w_max = min(int(np.clip(_CHEB_PHASE / (a * dz), 8, 128)), steps - 1)
    coef = _cn_chebyshev(a, b, dz, w_max)
    if coef.shape[1] > _CHEB_PRODUCTS * w_max:
        return False
    vec = np.empty((coef.shape[1], n, 1), 'c16')
    for s in range(0, steps - 1, w_max):
        w = min(w_max, steps - 1 - s)
        vec[0, :, 0] = out[s]
        if len(vec) > 1:
            vec[1] = 0.
            op.add(vec[0], vec[1])
            vec[1] *= 0.5
        for j in range(2, len(vec)):
            vec[j] = vec[j-2]
            op.add(vec[j-1], vec[j], negate=True)  # T_j = 2 H~ T_{j-1} - T_{j-2}
        np.matmul(coef[:w], vec[:, :, 0], out=out[s+1:s+1+w])
        if norm:
            _normalize(out[s+1:s+1+w])
    return True


def _evolve(ham, dz: float, out, norm: bool) -> None:
    r'''
    Private function. Fill ``out[1:]`` (one state per row) with
    Crank-Nicolson steps of *dz* from ``out[0]`` under the fixed *ham*.
    Up to *_DENSE_MAX* (Hermitian: *_DENSE_MAX_HERMITIAN*) sites and for at least as many steps
    as sites (else its :math:`O(n^3)` setup does not pay), the dense propagator
    :math:`U = 2iA^{-1} - 1` (*A* of *_cn_matrix*) advances blocks of
    :math:`m \approx \sqrt{steps}`
    states at once (``out[s:s+m] = out[s-m:s] @ (U^m)^T``), which equals
    stepping to rounding error. Renormalizing a block of already normalized
    states equals renormalizing at each step, since *U* is linear.
    Otherwise a Hermitian *ham* goes to *_chebyshev_steps*, and any other
    (or a Hermitian one for too large a step) is factorized once (sparse LU) and solved at each step.
    '''
    steps, n = out.shape
    if steps < 2:
        return
    ham = sparse.csr_matrix(ham, dtype='c16')
    hermitian = not (abs(ham - ham.conj().T) > 1e-12).nnz
    if n <= (_DENSE_MAX_HERMITIAN if hermitian else _DENSE_MAX) and steps >= n:
        eye = np.eye(n, dtype='c16')
        ut = (2j * np.linalg.solve(_cn_matrix(ham, dz).toarray(), eye) - eye).T
        m = min(max(1, int(np.sqrt(steps))), steps - 1)
        for i in range(1, m + 1):
            out[i] = out[i-1] @ ut
            if norm:
                _normalize(out[i])
        wt = np.linalg.matrix_power(ut, m)
        for s in range(m + 1, steps, m):
            e = min(s + m, steps)
            out[s:e] = out[s-m:e-m] @ wt
            if norm:
                _normalize(out[s:e])
        return
    if hermitian and _chebyshev_steps(ham, dz, out, norm):
        return
    solve = spla.splu(_cn_matrix(ham, dz)).solve
    for i in range(1, steps):
        out[i] = 2j * solve(out[i-1]) - out[i-1]
        if norm:
            _normalize(out[i])


#################################
# CLASS PROPAGATION
#################################


class Propagation():
    r'''
    Get lattice time evolution. The time-dependent Schrodinger equation
    :math:`i\,\partial_z\psi = H\psi` is solved by the Crank-Nicolson method,

    .. math::

        \psi(z+dz) = \left(1 + \tfrac{i}{2}H\,dz\right)^{-1}
                     \left(1 - \tfrac{i}{2}H\,dz\right)\psi(z)\, ,

    unitary for a Hermitian :math:`H`. The matrix
    :math:`1 + \tfrac{i}{2}H\,dz` is factorized once per Hamiltonian
    (sparse LU, *scipy.sparse.linalg.splu*) and never inverted; as
    :math:`1 - \tfrac{i}{2}H\,dz = 2 - (1 + \tfrac{i}{2}H\,dz)`, each step
    costs only two sparse triangular solves. Small systems (up to 256 sites,
    160 for a Hermitian :math:`H`, run for at least as many steps as sites)
    instead apply the dense one-step propagator to blocks of steps at once
    (matrix products), the same evolution to rounding error. Larger
    Hermitian systems need no factorization: a window of up to 128 steps,
    :math:`f(H)^k\psi` with :math:`f` the Crank-Nicolson step, is one
    Chebyshev expansion (a few dozen sparse products) and one matrix
    product, the same states as stepping to about :math:`10^{-13}`.
    *get_propagation* also takes ``method='chebyshev'``: the exact evolution
    :math:`e^{-iH\,dz}` from its Chebyshev expansion
    (*tbkit.kpm.time_evolution*), for Hermitian Hamiltonians, with no
    factorization at all and no time-step error.

    Parameters
    ----------
    lat : **Lattice** instance
    '''

    def __init__(self, lat: Lattice) -> None:
        error_handling.lat(lat)
        self.lat = lat
        self.prop: NDArray[np.complex128] = np.array([], 'c16')

    def get_propagation(
        self, ham: sparse.spmatrix, psi_init: NDArray, steps: int, dz: float, norm: bool = False,
        method: str = 'crank-nicolson',
    ) -> None:
        r'''
        Get the time evolution.

        Parameters
        ----------
        ham : sparse.csr_matrix
            Tight-Binding Hamiltonian.
        psi_init : np.ndarray
            Initial state.
        steps : Positive Integer
            Number of steps.
        dz : Positive number
            Step.
        norm : Boolean, default False
            Renormalize the state to
            :math:`\sum_i|\psi_i|^2 = 1` at each step. The Crank-Nicolson
            step is unitary, so this only matters for a non-Hermitian
            Hamiltonian (gain/loss), where the norm is not conserved.
        method : String, default 'crank-nicolson'
            'crank-nicolson' (one
            sparse LU factorization; any Hamiltonian, Hermitian or not) or
            'chebyshev' (the exact :math:`e^{-iH\,dz}` of
            *tbkit.kpm.time_evolution*; Hermitian Hamiltonians only).
        '''
        error_handling.empty_ham(ham)
        error_handling.ndarray(psi_init, 'psi_init', self.lat.sites)
        error_handling.positive_int(steps, 'steps')
        error_handling.positive_real(dz, 'dz')
        error_handling.boolean(norm, 'norm')
        error_handling.prop_method(method)
        self.steps = steps
        self.dz = dz
        if method == 'chebyshev':
            self.prop = kpm.time_evolution(ham, psi_init, self.dz * np.arange(self.steps))
            if norm:
                self.prop /= np.linalg.norm(self.prop, axis=0)
            return
        # Time-major buffer: each step writes one contiguous row.
        out = np.empty((self.steps, self.lat.sites), 'c16')
        out[0] = psi_init
        _evolve(ham, self.dz, out, norm)
        self.prop = out.T

    def get_pumping(
        self, hams: list[sparse.spmatrix], psi_init: NDArray, steps: int, dz: float, norm: bool = True,
    ) -> None:
        r'''
        Get the time evolution with adiabatic pumpings.

        Parameters
        ----------
        hams : List of sparse.csr_matrices
            Tight-Binding Hamiltonians.
        psi_init : np.ndarray
            Initial state.
        steps : Positive integer
            Number of steps.
        dz : Positive number
            Step.
        norm : Boolean, default True
            Renormalize the state to
            :math:`\sum_i|\psi_i|^2 = 1` at each step.

        Notes
        -----
        The *steps* are split into ``len(hams) + 1`` equal stages: evolution
        under ``hams[0]``, then ``len(hams) - 1`` stages each interpolating
        linearly from ``hams[j]`` to ``hams[j+1]``, then evolution under
        ``hams[-1]`` for the remaining steps. With fewer than
        ``len(hams) + 1`` steps the stages are empty: the state evolves under
        ``hams[-1]`` from the first step on.
        '''
        error_handling.get_pump(hams)
        error_handling.ndarray(psi_init, 'psi_init', self.lat.sites)
        error_handling.positive_int(steps, 'steps')
        error_handling.positive_real(dz, 'dz')
        error_handling.boolean(norm, 'norm')
        self.steps = steps
        self.dz = dz
        no = len(hams)
        out = np.empty((self.steps, self.lat.sites), 'c16')
        out[0] = psi_init
        delta = self.steps // (1 + no)
        # before pumping
        if delta > 1:
            _evolve(hams[0], self.dz, out[:delta], norm)
        # pumping: one solve per interpolated Hamiltonian; the CN matrix of
        # (1-c) H_j + c H_{j+1} is (1-c) A_j + c A_{j+1}.
        c = np.linspace(0, 1, delta)
        if delta and no > 1:
            solve = _interpolated_solver([_cn_matrix(ham, self.dz) for ham in hams])
        for j in range(0, no-1):
            for i in range(0, delta):
                k = (j+1)*delta + i
                out[k] = 2j * solve(j, c[i], out[k-1]) - out[k-1]
                if norm:
                    _normalize(out[k])
        # after pumping, under hams[-1] (what the last pumping step ends on).
        # Start at 1 at least: with delta == 0 there were no stages, and
        # index no*delta - 1 = -1 would overwrite the initial state.
        start = max(no*delta, 1)
        if start < self.steps:
            _evolve(hams[-1], self.dz, out[start-1:], norm)
        self.prop = out.T

    def plt_propagation_1d(
        self, prop_type: str = 'real', fs: float = 20, figsize: tuple[float, float] | None = None,
    ) -> Figure:
        '''
        Plot time evolution for 1D systems.

        Parameters
        ----------
        prop_type : String, default 'real'
            Plot the real part
            ('real'), the imaginary part ('imag'), or the intensity ('norm').
        fs : Positive number, default 20
            Fontsize.
        figsize : Tuple, default None
            Figure size.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.prop, 'get_propagation or get_pumping')
        error_handling.positive_real(fs, 'fs')
        error_handling.prop_type(prop_type)
        error_handling.tuple_2elem(figsize, 'figsize')
        fig, ax = plt.subplots(figsize=figsize)
        plt.ylabel('n', fontsize=fs)
        plt.xlabel('z', fontsize=fs)
        if prop_type == 'real':
            color = self.prop_smooth_1d(self.prop.real)
            max_val = max(np.max(color), -np.min(color))
            ticks = [-max_val, max_val]
            cmap = 'seismic'
        elif prop_type == 'imag':
            color = self.prop_smooth_1d(self.prop.imag)
            max_val = max(np.max(color), -np.min(color))
            ticks = [-max_val, max_val]
            cmap = 'seismic'
        else:
            color = self.prop_smooth_1d(np.abs(self.prop) ** 2)
            ticks = [0., np.max(color[:, -1])]
            cmap = 'hot'
        extent = (-0, self.steps*self.dz, self.lat.sites-.5, -.5)
        interpolation = 'nearest'
        im = plt.imshow(color, cmap=cmap, aspect='auto',
                                  interpolation=interpolation, extent=extent,
                                  vmin=ticks[0], vmax=ticks[-1])
        for label in ax.xaxis.get_majorticklabels():
            label.set_fontsize(fs)
        for label in ax.yaxis.get_majorticklabels():
            label.set_fontsize(fs)
        ax.get_yaxis().set_major_locator(plt.MaxNLocator(integer=True))
        if prop_type == 'norm':
            cbar = fig.colorbar(im, ticks=ticks)
            cbar.ax.set_yticklabels(['0','max'])
        else:
            cbar = fig.colorbar(im, ticks=[ticks[0], 0, ticks[1]])
            cbar.ax.set_yticklabels(['min', '0','max'])
        cbar.ax.tick_params(labelsize=fs)
        return fig

    def prop_smooth_1d(self, prop: NDArray, a: float = 10, no: int = 40) -> NDArray:
        r'''
        Private function. Used in *plt_propagation_1d*.
        Smooth propagation for 1D systems.
        Perform Gaussian interpolation :math:`e^{-a(x-x_i)^2}`,

        Parameters
        ----------
        prop
            Propagation.
        a
            Default value 10. Gaussian Parameter.
        no
            Default value 40. Number of points of each Gaussian.

        Returns
        -------
        smooth
            Smoothed propagation.
        '''
        func = np.exp(- a * np.linspace(-0.5, 0.5, no) ** 2) 
        smooth = np.asarray(prop, dtype='f8')[:, None, :] * func[None, :, None]
        return smooth.reshape(self.lat.sites * no, self.steps)

    def get_animation(
        self, s: float = 300., fs: float = 20., prop_type: str = 'real',
        figsize: tuple[float, float] | None = None,
    ) -> FuncAnimation:
        '''
        Get time evolution animation.

        Parameters
        ----------
        s : Positive number, default 300
            Circle size.
        fs : Positive number, default 20
            Fontsize.
        prop_type : String, default 'real'
            Plot the real part
            ('real'), the imaginary part ('imag'), or the intensity ('norm').
        figsize : Tuple, default None
            Figsize.

        Returns
        -------
        ani
            Animation.
        '''
        error_handling.empty_ndarray(self.prop, 'get_propagation or get_pumping')
        error_handling.positive_real(s, 's')
        error_handling.positive_real(fs, 'fs')
        error_handling.prop_type(prop_type)
        error_handling.tuple_2elem(figsize, 'figsize')
        if os.name == 'posix':
            blit = False
        else:
            blit = True
        if prop_type == 'real':
            color = self.prop.real
            max_val = max(np.max(color), -np.min(color))
            ticks: list[float] = [-max_val, max_val]
            cmap = 'seismic'
        elif prop_type == 'imag':
            color = self.prop.imag
            max_val = max(np.max(color), -np.min(color))
            ticks = [-max_val, max_val]
            cmap = 'seismic'
        else:
            color = np.abs(self.prop) ** 2
            ticks = [0., np.max(color)]
            cmap = 'Reds'
        fig, ax = plt.subplots(figsize=figsize)
        plt.xlim(np.min(self.lat.coor['x'])-1., np.max(self.lat.coor['x'])+1.)
        plt.ylim(np.min(self.lat.coor['y'])-1., np.max(self.lat.coor['y'])+1.)
        scat = plt.scatter(self.lat.coor['x'], self.lat.coor['y'], c=color[:, 0],
                                   s=s, vmin=ticks[0], vmax=ticks[1],
                                   cmap=plt.get_cmap(cmap))
        frame = plt.gca()
        frame.get_xaxis().set_ticks([])
        frame.get_yaxis().set_ticks([])
        ax.set_aspect('equal')
        if prop_type == 'norm':
            cbar = fig.colorbar(scat, ticks=ticks)
            cbar.ax.set_yticklabels(['0','max'])
        else:
            cbar = fig.colorbar(scat, ticks=[ticks[0], 0, ticks[1]])
            cbar.ax.set_yticklabels(['min', '0','max'])

        def update(i, color, scat):
            scat.set_array(color[:, i])
            return scat,

        ani = FuncAnimation(fig, update, frames=self.steps,
                                                  fargs=(color, scat), blit=blit, repeat=False)
        return ani

    def get_animation_nb(
        self, s: float = 300., fs: float = 20., prop_type: str = 'real',
        figsize: tuple[float, float] | None = None,
    ) -> FuncAnimation:
        '''
        Get time evolution animation for iPython notebooks.

        Parameters
        ----------
        s : Positive number, default 300
            Circle size.
        fs : Positive number, default 20
            Fontsize.
        prop_type : String, default 'real'
            Plot the real part
            ('real'), the imaginary part ('imag'), or the intensity ('norm').
        figsize : Tuple, default None
            Figsize.

        Returns
        -------
        ani
            Animation.
        '''
        error_handling.empty_ndarray(self.prop, 'get_propagation or get_pumping')
        error_handling.positive_real(s, 's')
        error_handling.positive_real(fs, 'fs')
        error_handling.prop_type(prop_type)
        error_handling.tuple_2elem(figsize, 'figsize')
        if prop_type == 'real' or prop_type == 'imag':
            color = self.prop.real if prop_type == 'real' else self.prop.imag
            max_val = max(np.max(color), -np.min(color))
            ticks: list[float] = [-max_val, max_val]
            cmap = 'seismic'
        else:
            color = np.abs(self.prop) ** 2
            ticks = [0., np.max(color)]
            cmap = 'Reds'
        fig = plt.figure(figsize=figsize)
        ax = plt.axes(xlim=(np.min(self.lat.coor['x']-.5), np.max(self.lat.coor['x']+.5)), 
                             ylim=(np.min(self.lat.coor['y']-.5), np.max(self.lat.coor['y']+.5)))
        ax.set_aspect('equal')
        frame = plt.gca()
        frame.get_xaxis().set_ticks([])
        frame.get_yaxis().set_ticks([])
        scat = plt.scatter(self.lat.coor['x'], self.lat.coor['y'], c=color[:, 0],
                                    s=s, vmin=ticks[0], vmax=ticks[1],
                                    cmap=cmap)
        if prop_type == 'real' or prop_type == 'imag':
            cbar = fig.colorbar(scat, ticks=[ticks[0], 0, ticks[1]])
            cbar.ax.set_yticklabels(['min', '0','max'])
        else:
            cbar = fig.colorbar(scat, ticks=[0, ticks[1]])
            cbar.ax.set_yticklabels(['0','max'])

        def init():
            scat.set_array(color[:, 0])
            return scat,

        def animate(i):
            scat.set_array(color[:, i])    
            return scat,

        return FuncAnimation(fig, animate, init_func=init,
                                   frames=self.steps, interval=120, blit=True)

    def plt_prop_dimer(self, lw: float = 5, fs: float = 20) -> Figure:
        '''
        Plot time evolution for dimers.

        Parameters
        ----------
        lw : Positive number, default 5
            Linewidth.
        fs : Positive number, default 20
            Fontsize.

        Returns
        -------
        fig : Figure
        '''
        error_handling.empty_ndarray(self.prop, 'get_propagation or get_pumping')
        error_handling.positive_real(lw, 'lw')
        error_handling.positive_real(fs, 'fs')
        color = ['b', 'r']
        fig, ax = plt.subplots()
        z = self.dz * np.arange(self.steps)
        for i, c in zip([0, 1], color):
            plt.plot(z, np.abs(self.prop[i, :])**2, c, lw=lw)
        plt.title('Intensity', fontsize=fs)
        plt.xlabel('$z$', fontsize=fs)
        plt.ylabel(r'$|\psi_j|^2$', fontsize=fs)
        plt.xlim(0, z[-1])
        return fig


# Backward-compatible lowercase alias (pre-0.2 API).
propagation = Propagation
