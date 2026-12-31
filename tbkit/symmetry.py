# Copyright 2014 Charles Poli.
#
# This file is part of TBKIT.  It is subject to the license terms in the
# LICENSE file found in the top-level directory of this distribution and at
# https://github.com/cpoli/tbkit.

r'''
Crystal symmetry of a Bloch Hamiltonian (:class:`tbkit.kspace.KSpace`).

A space-group operation :math:`g = \{R|\boldsymbol\tau\}` (a rotation or
reflection :math:`R`, a translation :math:`\boldsymbol\tau`, a matrix
:math:`D` on the orbitals of a site, possibly times complex conjugation) is
an :class:`Operation`. It sends the orbital :math:`s` of the home cell to
the orbital :math:`\pi(s)` of the cell :math:`\mathbf{L}_s`,
:math:`R\boldsymbol\tau_s + \boldsymbol\tau = \boldsymbol\tau_{\pi(s)} +
\mathbf{L}_s`, so that in the periodic gauge of *KSpace*

.. math::

    U_g(\mathbf{k})_{\pi(s), s} = D\, e^{-i g\mathbf{k}\cdot\mathbf{L}_s},\qquad
    H(g\mathbf{k}) = U_g(\mathbf{k})\, H(\mathbf{k})\, U_g(\mathbf{k})^\dagger

(with :math:`H^*(\mathbf{k})` and :math:`g\mathbf{k} = -R\mathbf{k}` for an
antiunitary operation). On this representation are built:

* :func:`find_symmetries`: the operations of the Bravais lattice that are
  symmetries of the model, as ``qsymm.symmetries`` does;
* :func:`irreps`: the irreducible representations of the bands at a
  k-point (Bouckaert, Smoluchowski and Wigner, Phys. Rev. 50, 58 (1936)),
  from the character tables of the 2D and 3D point groups and of their
  double groups; *KSpace.plot_bands* writes them on the bands;
* the symmetry indicators :func:`rotation_indicator` (the Chern number
  modulo :math:`n` from the :math:`C_n` eigenvalues, Fang, Gilbert and
  Bernevig, Phys. Rev. B 86, 115112 (2012)), :func:`inversion_indicators`
  (Khalaf, Po, Vishwanath and Watanabe, Phys. Rev. X 8, 031070 (2018)) and
  :func:`corner_charge` (of a :math:`C_n`-symmetric insulator, Benalcazar,
  Li and Hughes, Phys. Rev. B 99, 245151 (2019));
* :func:`irreducible_mesh`: the k-points of a mesh that the symmetries
  leave independent, and their weights;
* :func:`symmetrize`: the group average of the hoppings, as
  ``TBmodels.Model.symmetrize``.
'''

from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

import tbkit.error_handling as error_handling
from tbkit.kspace import KSpace, PAULI

PI = np.pi
TOL = 1e-6  # positions, rotation matrices and fractional coordinates
_I_SIGMA_Y = 1j * PAULI['y']  # the spin part of time reversal, T = i sigma_y K


class Operation():
    r'''
    A space-group operation :math:`g = \{R|\boldsymbol\tau\}`:
    :math:`\mathbf{r} \to R\mathbf{r} + \boldsymbol\tau`, possibly
    antiunitary (times complex conjugation, e.g. time reversal).

    Parameters
    ----------
    rotation : Real ndarray, shape (space_dim, space_dim)
        Orthogonal matrix :math:`R`
        (a rotation, a reflection or the inversion), in the Cartesian frame
        of *prim_vec*. See :func:`rotation` and :func:`mirror`.
    translation : Real ndarray, shape (space_dim,), default None (zero)
        :math:`\boldsymbol\tau`. A rotation about a point
        :math:`\mathbf{c}` has :math:`\boldsymbol\tau = \mathbf{c} - R\mathbf{c}`
        (see :meth:`about`). *irreps* and the indicators need it so, not
        reduced modulo a lattice vector: :math:`\{R|\boldsymbol\tau +
        \mathbf{L}\}` is another element of the space group, whose
        characters differ by :math:`e^{-i\mathbf{k}\cdot\mathbf{L}}`.
    orbitals : Complex ndarray, default None
        Unitary matrix :math:`D` on the
        orbitals at one position of the unit cell (the entries of
        *unit_cell* that share a position, in their order, each twice,
        site-major, if ``spin=True``): orbital :math:`a` of a position goes
        to :math:`\sum_b D_{ba}\,b` at the image position. None: the
        identity on the orbitals and, if ``spin=True``, the spin-1/2
        rotation of :math:`\det(R)R` (times :math:`i\sigma_y` if
        *antiunitary*, so that the antiunitary identity is time reversal).
        Given, it must include the spin part.
    antiunitary : Boolean, default False
    name : String, default None (from the rotation)

    Examples
    --------
    Example usage::

        c3 = Operation.about(rotation(2 * np.pi / 3), center)   # C3 about a hexagon centre
        mx = Operation(mirror((1., 0.)))                         # x -> -x
        time_reversal = Operation(np.eye(2), antiunitary=True)
        ks.symmetry_error(c3)
    '''

    _name: str | None

    def __init__(
        self, rotation: ArrayLike, translation: ArrayLike | None = None, orbitals: ArrayLike | None = None,
        antiunitary: bool = False, name: str | None = None,
    ) -> None:
        error_handling.operation(rotation, translation, orbitals, antiunitary, name)
        self.rotation = np.array(rotation, dtype='f8')
        d = len(self.rotation)
        self.translation = np.zeros(d) if translation is None else np.array(translation, dtype='f8')
        self.orbitals = None if orbitals is None else np.array(orbitals, dtype='c16')
        self.antiunitary = antiunitary
        self.name = name

    @property
    def name(self) -> str:
        '''
        The name given, or one made from the rotation (computed when first read).
        '''
        if self._name is None:
            self._name = _name(self.rotation, self.antiunitary)
        return self._name

    @name.setter
    def name(self, value: str | None) -> None:
        self._name = value

    @classmethod
    def _unchecked(
        cls, rotation: NDArray[np.float64], translation: NDArray[np.float64],
        orbitals: NDArray[np.complex128] | None, antiunitary: bool,
    ) -> Operation:
        '''
        Private method. An operation from arrays already checked (a product of
        operations), without the checks of *__init__*.
        '''
        op = cls.__new__(cls)
        op.rotation, op.translation, op.orbitals, op.antiunitary, op._name = (
            rotation, translation, orbitals, antiunitary, None)
        return op

    @classmethod
    def about(
        cls, rotation: ArrayLike, center: ArrayLike, orbitals: ArrayLike | None = None,
        antiunitary: bool = False, name: str | None = None,
    ) -> Operation:
        r'''
        The operation :math:`R` about the point *center* :math:`\mathbf{c}`:
        :math:`\boldsymbol\tau = \mathbf{c} - R\mathbf{c}`. Other
        parameters: see :class:`Operation`.

        Parameters
        ----------
        rotation : Array, shape (dim, dim)
            The orthogonal matrix :math:`R`.
        center : Array, shape (dim,)
            The fixed point :math:`\mathbf{c}`.
        orbitals : Array, default None
            Action on the orbitals.
        antiunitary : Boolean, default False
            Combine the operation with time reversal.
        name : String, default None
            Label of the operation.

        Returns
        -------
        op : **Operation** instance
        '''
        error_handling.operation(rotation, None, orbitals, antiunitary, name)
        rot = np.array(rotation, dtype='f8')
        c = np.array(center, dtype='f8')
        error_handling.ndarray(c, 'center', len(rot))
        return cls(rot, c - rot @ c, orbitals, antiunitary, name)

    def __matmul__(self, other: Operation) -> Operation:
        r'''
        The product :math:`g_1 g_2` (*other* first): :math:`\{R_1R_2|R_1\boldsymbol\tau_2 +
        \boldsymbol\tau_1\}`, :math:`D_1 D_2` (:math:`D_1 D_2^*` if :math:`g_1`
        is antiunitary). With ``orbitals=None`` and spin, the spin part of the
        product is fixed up to a sign (the double group is not followed).
        '''
        error_handling.compose(self, other)
        orb = None
        if self.orbitals is not None and other.orbitals is not None:
            orb = self.orbitals @ (other.orbitals.conj() if self.antiunitary else other.orbitals)
        return Operation._unchecked(self.rotation @ other.rotation,
                                    self.rotation @ other.translation + self.translation,
                                    orb, self.antiunitary != other.antiunitary)

    def __pow__(self, n: int) -> Operation:
        '''
        :math:`g^n`, *n* a positive integer.
        '''
        error_handling.positive_int(n, 'n')
        out = self
        for _ in range(n - 1):
            out = self @ out
        return out

    def __repr__(self) -> str:
        return 'Operation({}, translation={})'.format(self.name, np.round(self.translation, 6).tolist())


def rotation(angle: float, axis: ArrayLike | None = None) -> NDArray[np.float64]:
    r'''
    The matrix of a counterclockwise rotation by *angle* (radians): 2x2 in
    the plane, or 3x3 about *axis*.

    Parameters
    ----------
    angle : Real number
    axis : Real ndarray of 3 numbers, default None (a 2D rotation)

    Returns
    -------
    R : Real ndarray, shape (2, 2) or (3, 3)
    '''
    error_handling.real_number(angle, 'angle')
    if axis is None:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])
    n = np.array(axis, dtype='f8')
    error_handling.ndarray(n, 'axis', 3)
    error_handling.nonzero_vector(n, 'axis')
    return Rotation.from_rotvec(angle * n / np.linalg.norm(n)).as_matrix()


def mirror(normal: ArrayLike) -> NDArray[np.float64]:
    r'''
    The matrix :math:`1 - 2\hat{\mathbf{n}}\hat{\mathbf{n}}^T` of the
    reflection through the line (2D) or plane (3D) normal to *normal*.

    Parameters
    ----------
    normal : Real ndarray of 2 or 3 numbers

    Returns
    -------
    R : Real ndarray, shape (len(normal), len(normal))
    '''
    n = np.array(normal, dtype='f8')
    error_handling.nonzero_vector(n, 'normal')
    n = n / np.linalg.norm(n)
    return np.eye(len(n)) - 2 * np.outer(n, n)


def _proper(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    '''
    Private function. The proper rotation det(R) R, embedded in 3D (a 2D
    operation acts on the plane z = 0 and leaves z unchanged: a 2D mirror
    is a vertical mirror plane).
    '''
    r3 = np.eye(3)
    d = len(rot)
    r3[:d, :d] = rot
    return np.linalg.det(r3) * r3


def _su2(rot: NDArray[np.float64]) -> NDArray[np.complex128]:
    r'''
    Private function. The spin-1/2 matrix :math:`e^{-i\theta\hat{\mathbf{n}}\cdot\boldsymbol\sigma/2}`
    of the proper part of *rot* (one of its two signs).
    '''
    x, y, z, w = Rotation.from_matrix(_proper(rot)).as_quat()
    return w * PAULI['0'] - 1j * (x * PAULI['x'] + y * PAULI['y'] + z * PAULI['z'])


def _angle_axis(rot: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    '''
    Private function. Angle in [0, pi] and unit axis of the proper part of *rot*.
    '''
    vec = Rotation.from_matrix(_proper(rot)).as_rotvec()
    angle = float(np.linalg.norm(vec))
    if angle < TOL:
        return 0., np.array([0., 0., 1.])
    return angle, vec / angle


def _name(rot: NDArray[np.float64], antiunitary: bool) -> str:
    '''
    Private function. A name for an operation: 'E', 'C3', 'C3^-1', 'M(30)'
    (a mirror line at 30 degrees), 'I', 'S4[0 0 1]', ... and ' T' if antiunitary.
    '''
    det = np.linalg.det(rot)
    angle, axis = _angle_axis(rot)
    if len(rot) == 2:
        theta = float(np.arctan2(rot[1, 0], rot[0, 0]))
        if det < 0:
            name = 'M({:g})'.format(round(np.degrees(theta / 2) % 180., 3))
        elif abs(theta) < TOL:
            name = 'E'
        else:
            n = int(round(2 * PI / abs(theta)))
            name = 'C{}'.format(n) + ('^-1' if theta < 0 and n > 2 else '')
    else:
        big = axis[np.argmax(np.abs(axis))]
        ax = '[{}]'.format(' '.join('{:g}'.format(round(c / big, 3) + 0.) for c in axis))
        n = int(round(2 * PI / angle)) if angle > TOL else 1
        if det > 0:
            name = 'E' if n == 1 else 'C{}{}'.format(n, ax)
        elif n == 1:
            name = 'I'
        elif n == 2:
            name = 'M' + ax
        else:  # -R = C_n: S_2n for odd n, S_(n/2) for n = 2 mod 4, S_n otherwise
            name = 'S{}{}'.format(2 * n if n % 2 else (n // 2 if n % 4 == 2 else n), ax)
    return name + (' T' if antiunitary else '')


class _Action():
    '''
    Private class. How an operation acts on the orbitals of a KSpace: the
    position blocks (orbital indices sharing a position), the permutation
    of the blocks, the lattice vectors L_s (integers and Cartesian), and the
    matrix D of each block.
    '''

    def __init__(self, ks: KSpace, op: Operation, blocks: tuple | None = None) -> None:
        '''
        *blocks*: the result of *_position_blocks(ks)* and the pseudo-inverse
        of the primitive vectors, when several operations act on one model.
        '''
        error_handling.is_operation(op)
        error_handling.operation_space(op, ks.space_dim)
        a = np.array(ks.lat.prim_vec, dtype='f8')
        pos, entries, pinv = (*_position_blocks(ks), np.linalg.pinv(a)) if blocks is None else blocks
        diff = (pos @ op.rotation.T + op.translation)[:, None, :] - pos[None, :, :]
        frac = diff @ pinv
        ints = np.round(frac)
        ok = np.all(np.abs(frac - ints) < TOL, axis=2) & np.all(np.abs(ints @ a - diff) < TOL, axis=2)
        error_handling.maps_lattice(ok)
        self.perm = np.argmax(ok, axis=1)
        self.L = ints[np.arange(len(pos)), self.perm].astype(int)
        self.L_cart = self.L @ a
        self.positions = pos
        self.idx = [np.array([2 * e + s for e in ent for s in range(2)] if ks.spin else ent) for ent in entries]
        self.tags = [tuple(ks.tags[ent]) for ent in entries]
        sizes = [len(i) for i in self.idx]
        error_handling.block_sizes(sizes, self.perm, None if op.orbitals is None else len(op.orbitals))
        if op.orbitals is not None:
            self.D = [op.orbitals] * len(pos)
        elif ks.spin:
            s = _su2(op.rotation) @ (_I_SIGMA_Y if op.antiunitary else PAULI['0'])
            self.D = [np.kron(np.eye(n // 2), s) for n in sizes]
        else:
            self.D = [np.eye(n) for n in sizes]


def _position_blocks(ks: KSpace) -> tuple[NDArray[np.float64], list[list[int]]]:
    '''
    Private function. The distinct positions of the unit cell (in order of
    first appearance) and the sites at each, as *np.allclose* (atol TOL)
    against the first site of each position.
    '''
    tau = np.array([dic['r0'] for dic in ks.lat.unit_cell], dtype='f8').reshape(ks.n_sites, -1)
    keys = np.empty_like(tau)
    entries: list[list[int]] = []
    for e, r in enumerate(tau):
        p = keys[:len(entries)]
        hit = np.flatnonzero(np.all(np.abs(r - p) <= TOL + 1e-5 * np.abs(p), axis=1))
        if len(hit):
            entries[hit[0]].append(e)
        else:
            keys[len(entries)] = r
            entries.append([e])
    return keys[:len(entries)], entries


def _image(ks: KSpace, op: Operation, k: NDArray[np.float64]) -> NDArray[np.float64]:
    r'''
    Private function. The images :math:`g\mathbf{k}` (Cartesian) of the
    k-points *k* (shape (nk, dim), coordinates of *get_ham*).
    '''
    return (-1. if op.antiunitary else 1.) * (np.atleast_2d(k) @ ks.k_basis.T) @ op.rotation.T


def _representations(
    ks: KSpace, op: Operation, k: NDArray[np.float64], blocks: tuple | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    r'''
    Private function. The matrices :math:`U_g(\mathbf{k})` (shape (nk, norb,
    norb)) at the k-points *k* (shape (nk, dim), coordinates of *get_ham*),
    and the images :math:`g\mathbf{k}` (same coordinates). *blocks*: see *_Action*.
    '''
    act = _Action(ks, op, blocks)
    gk = _image(ks, op, k)
    phase = np.exp(-1j * gk @ act.L_cart.T)
    u = np.zeros((len(gk), ks.norb, ks.norb), dtype='c16')
    for b, target in enumerate(act.perm):
        u[:, act.idx[target][:, None], act.idx[b][None, :]] = phase[:, b, None, None] * act.D[b][None]
    return u, gk @ ks.k_basis


def _errors(
    ks: KSpace, ops: list[Operation], k: NDArray[np.float64], sign: float = 1., transpose: bool = False,
) -> list[float]:
    r'''
    Private function. *KSpace.symmetry_error* of each operation of *ops*
    over the k-points *k* (shape (nk, dim), coordinates of *get_ham*):
    :math:`H(\mathbf{k})` once, and :math:`H(g\mathbf{k})` once per distinct
    image (the operations sharing :math:`\pm R`), several images per call
    of *_bloch_ham* within a memory budget. :math:`U_g(\mathbf{k})` is the
    constant orbital matrix times the phases of the source orbitals.
    '''
    blocks = (*_position_blocks(ks), np.linalg.pinv(np.array(ks.lat.prim_vec, dtype='f8')))
    actions = [_Action(ks, op, blocks) for op in ops]
    k_cart = k @ ks.k_basis.T
    ham = ks._bloch_ham(k_cart)
    ham = ham.transpose(0, 2, 1) if transpose else ham
    images: dict = {}
    for n, op in enumerate(ops):
        images.setdefault((op.antiunitary, _key(op.rotation)), []).append(n)
    groups = list(images.values())
    per_call = max(1, (1 << 22) // max(1, len(k) * ks.norb ** 2))
    out = [0.] * len(ops)
    for c in range(0, len(groups), per_call):
        chunk = groups[c:c + per_call]
        gk = np.vstack([_image(ks, ops[g[0]], k) for g in chunk]) @ ks.k_basis @ ks.k_basis.T
        h_img = ks._bloch_ham(gk).reshape(len(chunk), len(k), ks.norb, ks.norb)
        for h_g, g in zip(h_img, chunk):
            gk_g = _image(ks, ops[g[0]], k)
            for n in g:
                op, act = ops[n], actions[n]
                u0 = np.zeros((ks.norb, ks.norb), dtype='c16')
                L = np.zeros((ks.norb, ks.space_dim))  # L_s of the block of each source orbital
                for b, target in enumerate(act.perm):
                    u0[np.ix_(act.idx[target], act.idx[b])] = act.D[b]
                    L[act.idx[b]] = act.L_cart[b]
                ph = np.exp(-1j * gk_g @ L.T)
                h = ham.conj() if op.antiunitary else ham
                rhs = u0 @ (ph[:, :, None] * h * ph.conj()[:, None, :]) @ u0.conj().T
                out[n] = float(np.max(np.abs(h_g - sign * rhs)))
    return out


def representation(ks: KSpace, op: Operation, k: ArrayLike) -> NDArray[np.complex128]:
    r'''
    Get the matrix :math:`U_g(\mathbf{k})` of an operation on the Bloch
    basis of *ks* (periodic gauge), which sends :math:`\mathbf{k}` to
    :math:`g\mathbf{k}` (see the module docstring).

    Parameters
    ----------
    ks : **KSpace** instance
    op : :class:`Operation`
    k : k-point (coordinates of *KSpace.get_ham*)

    Returns
    -------
    U : Complex ndarray, shape (norb, norb)
    '''
    error_handling.k_vector(k, 'k', ks.dim)
    return _representations(ks, op, np.array(k, dtype='f8')[None])[0][0]


def _lattice_rotations(a: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    '''
    Private function. The orthogonal matrices that map the lattice of the
    rows of *a* (dim = space_dim) onto itself: the point group of the
    Bravais lattice.
    '''
    d = len(a)
    combos = np.array(list(itertools.product(range(-2, 3), repeat=d)))
    vecs = combos @ a
    norms = np.linalg.norm(vecs, axis=1)
    cands = [vecs[np.abs(norms - np.linalg.norm(v)) < TOL] for v in a]
    inv = np.linalg.inv(a.T)
    # every combination of the candidate images of the a_i, in itertools.product order
    grids = np.meshgrid(*[np.arange(len(c)) for c in cands], indexing='ij')
    combos = np.stack([c[g.ravel()] for c, g in zip(cands, grids)], axis=1)  # (n, d images, space)
    rots = combos.transpose(0, 2, 1) @ inv
    orth = np.all(np.abs(rots @ rots.transpose(0, 2, 1) - np.eye(d)) <= TOL + 1e-5 * np.eye(d), axis=(1, 2))
    rots = rots[orth]
    # first of each set of equal matrices (np.allclose with atol TOL)
    close = np.all(np.abs(rots[:, None] - rots[None]) <= TOL + 1e-5 * np.abs(rots[None]), axis=(2, 3))
    keep = ~np.any(np.tril(close, -1), axis=1)
    return list(rots[keep])


def _structure_translations(act_data: tuple, rot: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    '''
    Private function. The translations t (one per class modulo the lattice)
    for which {rot|t} maps the positions of the unit cell onto positions
    with as many orbitals (the tags are not compared: a sublattice mass is
    found broken by the Hamiltonian, not by its tags). *act_data* =
    (positions, orbitals per position, lattice rows).
    '''
    pos, tags, a = act_data
    pinv = np.linalg.pinv(a)
    out: list[NDArray[np.float64]] = []
    for target in range(len(pos)):
        t = pos[target] - rot @ pos[0]
        f = t @ pinv
        t = (f - np.floor(f + TOL)) @ a + (t - f @ a)  # reduced into the cell (component off the lattice kept)
        diff = (pos @ rot.T + t)[:, None, :] - pos[None, :, :]
        frac = diff @ pinv
        ok = np.all(np.abs(frac - np.round(frac)) < TOL, axis=2) & np.all(
            np.abs(np.round(frac) @ a - diff) < TOL, axis=2)
        match = [np.flatnonzero(row) for row in ok]
        if all(len(m) == 1 and len(tags[int(m[0])]) == len(tags[s]) for s, m in enumerate(match)) and not any(
                _lattice_vector(t - u, a) for u in out):
            out.append(t)
    return out


def _lattice_vector(v: NDArray[np.float64], a: NDArray[np.float64]) -> bool:
    '''
    Private function. Whether *v* is a lattice vector of the rows of *a*.
    '''
    f = v @ np.linalg.pinv(a)
    return bool(np.all(np.abs(f - np.round(f)) < TOL) and np.allclose(np.round(f) @ a, v, atol=TOL))


def _origin(cosets: list, a: NDArray[np.float64]) -> NDArray[np.float64] | None:
    r'''
    Private function. A point :math:`\mathbf{c}` about which every rotation
    of *cosets* ((R, t) pairs) is a symmetry of the structure, :math:`\{R|\mathbf{c} -
    R\mathbf{c}\}` in the class of one of its t: the group is symmorphic
    with origin :math:`\mathbf{c}`. Tried on the points of fractional
    coordinates n/12 (every Wyckoff position of highest symmetry), the
    closest to the origin first. None if there is none (a nonsymmorphic group).
    '''
    d = len(a)
    grid = np.array(list(itertools.product(np.arange(12) / 12, repeat=d))) @ a
    grid = grid[np.argsort(np.linalg.norm(grid, axis=1), kind='stable')]
    good = np.ones(len(grid), bool)
    rots: dict = {}
    for rot, t in cosets:
        rots.setdefault(_key(rot), []).append((rot, t))
    for group in rots.values():
        hit = np.zeros(len(grid), bool)
        for rot, t in group:
            diff = grid - grid @ rot.T - t
            f = diff @ np.linalg.inv(a)
            hit |= np.all(np.abs(f - np.round(f)) < TOL, axis=1)
        good &= hit
    return grid[np.argmax(good)] if good.any() else None


def _key(rot: NDArray[np.float64]) -> tuple:
    '''
    Private function. A hashable key of a rotation matrix.
    '''
    return tuple(np.round(rot, 6).ravel() + 0.)


def find_symmetries(
    ks: KSpace, orbitals: Callable | None = None, antiunitary: bool = True, nk: int = 5, tol: float = 1e-8,
) -> list[Operation]:
    r'''
    Find the space-group operations of a model: the operations of its
    Bravais lattice, combined with the translations that map every
    position of the unit cell onto one with as many orbitals, that leave :math:`H(\mathbf{k})`
    invariant (*KSpace.symmetry_error* below *tol*), as
    ``qsymm.symmetries`` does. For a symmorphic structure, every operation
    is a rotation about the same point (a site, a bond centre, the centre of
    a hexagon...), the one closest to the origin: the form *irreps* needs.
    Lattice translations are not listed: the result is one operation per
    element of the point group (times time reversal).

    Parameters
    ----------
    ks : **KSpace** instance, whose lattice fills its space (dim = space_dim)
    orbitals : Callable, default None
        ``orbitals(R)`` returns the matrix
        on the orbitals at one position (without spin) for the rotation
        :math:`R`, e.g. ``lambda R: scipy.linalg.block_diag(1., R)`` for an s
        and two p orbitals at each site; with ``spin=True``, the
        :math:`D` of :class:`Operation` is its Kronecker product with the
        spin-1/2 rotation. None: the identity on the orbitals (and the
        spin-1/2 rotation if ``spin=True``).
    antiunitary : Boolean, default True
        Also look for antiunitary
        operations (time reversal, alone or times a rotation): with spin,
        :math:`D\,i\sigma_y` on every site.
    nk : Positive integer, default 5
        Points per direction of the test mesh of *symmetry_error*.
    tol : Positive real, default 1e-8

    Returns
    -------
    ops : List of :class:`Operation`
        The unitary ones first, each group
        in the order of the lattice operations; the identity first.

    Examples
    --------
    Example usage::

        ops = find_symmetries(graphene)          # 24: C6v, and each times time reversal
        [op.name for op in ops if not op.antiunitary]
    '''
    error_handling.full_dim(ks.dim, ks.space_dim)
    error_handling.callable_or_none(orbitals, 'orbitals')
    error_handling.boolean(antiunitary, 'antiunitary')
    error_handling.positive_int(nk, 'nk')
    error_handling.positive_real(tol, 'tol')
    a = np.array(ks.lat.prim_vec, dtype='f8')
    act = _Action(ks, Operation(np.eye(ks.space_dim)))
    rots = _lattice_rotations(a)
    rots.sort(key=lambda r: (-round(np.linalg.det(r)), -np.trace(r)))
    data = (act.positions, act.tags, a)
    cosets = [(rot, t) for rot in rots for t in _structure_translations(data, rot)]
    origin = _origin(cosets, a)
    unitary, anti = [], []
    for rot, t in cosets:
        if origin is not None:
            t0 = origin - rot @ origin
            t = t0 if _lattice_vector(t - t0, a) else t
        orb = None if orbitals is None else np.asarray(orbitals(rot), dtype='c16')
        if orb is not None and ks.spin:
            orb = np.kron(orb, _su2(rot))
        unitary.append(Operation(rot, t, orb))
        if antiunitary:
            if orb is not None and ks.spin:
                orb = orb @ np.kron(np.eye(len(orb) // 2), _I_SIGMA_Y)
            anti.append(Operation(rot, t, orb, antiunitary=True))
    cands = unitary + anti
    errs = _errors(ks, cands, ks._symmetry_mesh(nk, 0))
    unitary = [op for op, e in zip(cands, errs) if e < tol and not op.antiunitary]
    anti = [op for op, e in zip(cands, errs) if e < tol and op.antiunitary]
    return unitary + anti


def _invariant(ks: KSpace, op: Operation, k: NDArray[np.float64]) -> bool:
    '''
    Private function. Whether the operation leaves the k-point invariant
    (modulo a reciprocal lattice vector).
    '''
    gk = _image(ks, op, k[None])[0] @ ks.k_basis
    vecs = np.array(ks.lat.prim_vec, dtype='f8') @ ks.k_basis
    f = (gk - k) @ vecs.T / (2 * PI)
    return bool(np.all(np.abs(f - np.round(f)) < TOL))


# Character tables. Each irrep is a function of an element's descriptor.
# 2D: ('rot', theta) with theta the counterclockwise angle, or ('mir', s)
# with s = +1 for the class sigma_v (the mirror lines closest to a_1) and
# -1 for sigma_d.
def _table_2d(n: int, mirrors: bool) -> list[tuple[str, Callable]]:
    '''
    Private function. Irreps of the 2D point groups C_n and C_nv.
    '''
    def rot(f):
        return lambda d: f(d[1]) if d[0] == 'rot' else None

    if not mirrors:
        table: list[tuple[str, Callable]] = [('A', rot(lambda t: 1.))]
        if n % 2 == 0:
            table.append(('B', rot(lambda t: np.exp(1j * n * t / 2))))
        orders = [m for m in range(1, (n - 1) // 2 + 1)]
        for m in orders:
            suffix = str(m) if len(orders) > 1 else ''
            table.append(('¹E' + suffix, rot(lambda t, m=m: np.exp(1j * m * t))))
            table.append(('²E' + suffix, rot(lambda t, m=m: np.exp(-1j * m * t))))
        return table
    if n == 1:
        return [("A'", lambda d: 1.), ("A''", lambda d: 1. if d[0] == 'rot' else -1.)]

    def irrep(fr, fm):
        return lambda d: fr(d[1]) if d[0] == 'rot' else fm(d[1])

    table = [('A1', irrep(lambda t: 1., lambda s: 1.)), ('A2', irrep(lambda t: 1., lambda s: -1.))]
    if n % 2 == 0:
        table.append(('B1', irrep(lambda t: np.cos(n * t / 2), lambda s: s)))
        table.append(('B2', irrep(lambda t: np.cos(n * t / 2), lambda s: -s)))
    orders = [m for m in range(1, (n - 1) // 2 + 1)]
    for m in orders:
        table.append(('E' + (str(m) if len(orders) > 1 else ''),
                          irrep(lambda t, m=m: 2 * np.cos(m * t), lambda s: 0.)))
    return table


# Cubic groups, by the class of the proper part P = det(R) R in O:
# E, C3 (8), C2' (6, about face diagonals), C4 (6), C2 (3, about the cube axes)
_O_TABLE = {'A1': (1, 1, 1, 1, 1), 'A2': (1, 1, -1, -1, 1), 'E': (2, -1, 0, 0, 2),
                  'T1': (3, 0, -1, 1, -1), 'T2': (3, 0, 1, -1, -1)}
_O_CLASSES = ('E', 'C3', "C2'", 'C4', 'C2')
_W = np.exp(2j * PI / 3)
# T: E, C3 (+120 degrees about [111], [1-1-1], ...), C3^2, C2
_T_TABLE = {'A': (1, 1, 1, 1), '¹E': (1, _W, _W.conjugate(), 1), '²E': (1, _W.conjugate(), _W, 1),
                  'T': (3, 0, 0, -1)}
_T_CLASSES = ('E', 'C3', 'C3^2', 'C2')


def _cubic_class(rot: NDArray[np.float64]) -> str | None:
    '''
    Private function. The class (in O, or T for 'C3'/'C3^2') of the proper
    part of a cubic operation, None if its axis is not a cube axis, face
    diagonal or body diagonal of the Cartesian frame.
    '''
    angle, axis = _angle_axis(rot)
    if angle < TOL:
        return 'E'
    mags = np.sort(np.round(np.abs(axis) * np.sqrt(3), 6))
    order = int(round(2 * PI / angle))
    if order == 3 and np.allclose(mags, 1.):
        return 'C3' if np.prod(np.sign(axis)) > 0 else 'C3^2'
    if order in (2, 4) and np.allclose(mags, [0., 0., np.sqrt(3)]):
        return 'C4' if order == 4 else 'C2'
    if order == 2 and np.allclose(mags, [0., np.sqrt(1.5), np.sqrt(1.5)]):
        return "C2'"
    return None


def _principal(rots: list[NDArray[np.float64]], a: NDArray[np.float64]) -> tuple | None:
    '''
    Private function. The axes of a 2D or axial 3D point group: the unit
    principal axis p, the order n of the rotations about it in the group of
    the proper parts det(R) R, and the reference axis e in the plane normal
    to p: the twofold axis (normal of the mirror for a group C_nv) of the
    class sigma_v or C2' (see *irreps*). None if several axes have an order
    above 2 (cubic groups).
    '''
    pairs = [_angle_axis(rot) for rot in rots]
    dets = [np.linalg.det(rot) for rot in rots]
    if len(rots[0]) == 2:
        p = np.array([0., 0., 1.])
    else:
        main = [ax for t, ax in pairs if TOL < t < PI - 1e-3]
        if any(abs(ax @ main[0]) < 1 - 1e-4 for ax in main):
            return None
        # without an axis of higher order, a proper twofold axis goes first, then the one closest to z
        twofold = sorted(((d > 0, round(abs(ax[2]), 6), round(abs(ax[1]), 6), k) for k, ((t, ax), d)
                          in enumerate(zip(pairs, dets)) if t > PI - 1e-3), reverse=True)
        p = main[0] if main else (pairs[twofold[0][-1]][1] if twofold else np.array([0., 0., 1.]))
        p = p * np.sign(p[np.flatnonzero(np.abs(p) > 1e-6)[-1]])
    about = [t < TOL or abs(ax @ p) > 1 - 1e-4 for t, ax in pairs]
    n = len({tuple(np.round(_proper(rot), 4).ravel() + 0.) for rot, c in zip(rots, about) if c})
    a3 = np.zeros((len(a), 3))
    a3[:, :a.shape[1]] = a
    flat = a3 - np.outer(a3 @ p, p)
    ref = flat[np.flatnonzero(np.linalg.norm(flat, axis=1) > 1e-3)[0]]
    perp = [(ax, d) for (_, ax), d, c in zip(pairs, dets, about) if not c]
    if any(d > 0 for _, d in perp):
        lines = [ax for ax, d in perp if d > 0]
    else:  # C_nv: the mirror line closest to a_1, so the normal closest to p x a_1
        lines, ref = [ax for ax, _ in perp], np.cross(p, ref)
    if len(rots[0]) == 3 and n == 2 and any(d > 0 for _, d in perp):
        ref = np.eye(3)[0]  # D2: B3 is even about the axis closest to x
    e = max(lines, key=lambda ax: round(abs(ax @ ref), 6)) if lines else ref / np.linalg.norm(ref)
    return p, n, e


def _axial_group(rots: list[NDArray[np.float64]], a: NDArray[np.float64]):
    '''
    Private function. *_point_group* of the 3D groups with one principal axis:
    the irreps of the proper group of the matrices det(R) R (C_n or D_n),
    with the labels of the group itself.
    '''
    axes = _principal(rots, a)
    if axes is None:
        return None
    p, n, e = axes
    e2 = np.cross(p, e)
    parity = np.array([np.linalg.det(rot) for rot in rots])
    has_inv = any(np.allclose(rot, -np.eye(3), atol=TOL) for rot in rots)
    desc, about = [], []
    for rot in rots:
        t, ax = _angle_axis(rot)
        about.append(t < TOL or abs(ax @ p) > 1 - 1e-4)
        if about[-1]:
            desc.append(('rot', t * float(np.sign(ax @ p))))
        else:
            k = int(round(float(np.arctan2(ax @ e2, ax @ e)) * n / PI))
            desc.append(('mir', 1. if k % 2 == 0 else -1.))
    dihedral = not all(about)
    improper = [c for c, d in zip(about, parity) if d < 0]
    if has_inv:
        name = ({2: 'D2h', 3: 'D3d', 4: 'D4h', 6: 'D6h'} if dihedral
                else {1: 'Ci', 2: 'C2h', 3: 'S6', 4: 'C4h', 6: 'C6h'})[n]
    elif not improper:
        name = ('D{}' if dihedral else 'C{}').format(n)
    elif not dihedral:
        name = {2: 'Cs', 4: 'S4', 6: 'C3h'}[n]
    else:
        name = {4: 'D2d', 6: 'D3h'}[n] if any(improper) else 'C{}v'.format(n)
    table = [(label, np.array([f(d) for d in desc], dtype='c16')) for label, f in (
        _table_2d(n, True) if dihedral else _table_2d(n, False))]
    if name in ('D2', 'D2h'):
        new = {'A1': 'A', 'A2': 'B1', 'B1': 'B3', 'B2': 'B2'}
        table = [(new[label], chi) for label, chi in table]
    elif name in ('Cs', 'C3h', 'D3h'):
        # sigma_h = - C2 about p: ' (even) or '' (odd)
        flip = next(k for k, (c, d) in enumerate(zip(about, parity)) if c and d < 0 and abs(
            _angle_axis(rots[k])[0] - PI) < 1e-3)
        new = {'A': 'A', 'B': 'A', 'A1': 'A1', 'A2': 'A2', 'B1': 'A1', 'B2': 'A2', 'E1': 'E', 'E2': 'E',
               '¹E1': '¹E', '²E1': '²E', '¹E2': '²E', '²E2': '¹E'}  # exp(2i t) = exp(-i t) at t = 120 degrees
        table = [(new[label] + ("'" if chi[flip].real > 0 else "''"), chi) for label, chi in table]
    if has_inv:
        table = [(label + g, chi * sign) for label, chi in table for g, sign in (('g', 1.), ('u', parity))]
    return name, table


def _double_group(rots: list[NDArray[np.float64]], a: NDArray[np.float64], irreps: list) -> list:
    r'''
    Private function. The irreps of the double group (spin 1/2) as (label,
    characters over *rots*), each operation being lifted to the matrix
    *_su2* of its proper part, as *_Action* does. *irreps*: those of
    *_point_group*.
    '''
    u = np.array([_su2(rot) for rot in rots])
    half = np.real(np.einsum('gii->g', u)) / 2                   # cos(theta / 2)
    vec = np.real(0.5j * np.einsum('gij,nji->gn', u, np.array([PAULI[c] for c in 'xyz'])))  # sin(theta / 2) n
    axes = _principal(rots, a)
    has_inv = len(rots[0]) == 3 and any(np.allclose(rot, -np.eye(3), atol=TOL) for rot in rots)
    if axes is None:
        single = {label.rstrip('g') if has_inv else label: chi for label, chi in irreps if label[-1] != 'u'}
        if 'A2' in single:
            out = [('E1/2', 2 * half), ('E5/2', 2 * half * single['A2']), ('G3/2', 2 * half * single['E'])]
        else:
            out = [('E1/2', 2 * half), ('¹G3/2', 2 * half * single['¹E']), ('²G3/2', 2 * half * single['²E'])]
    else:
        p, n, e = axes
        phi = np.arctan2(vec @ p, half)                              # theta / 2 about p, with the lift
        alpha = np.arctan2(vec @ np.cross(p, e), vec @ e)
        about = np.linalg.norm(np.cross(vec, p), axis=1) < 1e-4
        out = []
        for m in range(1, n + 1, 2):  # j = m / 2
            if m == n:  # j and -j are one irrep of C_n; D_n splits their pair
                axial = np.cos(n * phi)
                if np.all(about):
                    out.append(('A{}/2'.format(m), axial + 0j))
                else:
                    perp = (-1j) ** n * np.cos(n * alpha)
                    out += [(c + 'E{}/2'.format(m), np.where(about, axial, sign * perp))
                            for c, sign in (('¹', 1.), ('²', -1.))]
            elif np.all(about):
                out += [('¹E{}/2'.format(m), np.exp(1j * m * phi)), ('²E{}/2'.format(m), np.exp(-1j * m * phi))]
            else:
                out.append(('E{}/2'.format(m), np.where(about, 2 * np.cos(m * phi), 0.) + 0j))
    if has_inv:
        parity = np.array([np.linalg.det(rot) for rot in rots])
        out = [(label + g, chi * sign) for label, chi in out for g, sign in (('g', 1.), ('u', parity))]
    return out


def _small_phases(
    k: NDArray[np.float64], rots: list[NDArray[np.float64]], t: NDArray[np.float64],
) -> NDArray[np.complex128] | None:
    r'''
    Private function. The phases :math:`e^{i\mathbf{k}\cdot\mathbf{w}_g}`
    that turn the matrices :math:`U_g(\mathbf{k})` of a little group into a
    representation of its point group, :math:`\mathbf{w}_g =
    \boldsymbol\tau_g - (\mathbf{c} - R_g\mathbf{c})`; None if they form
    a projective one: :math:`(\mathbf{k} - R_g^{-1}\mathbf{k})\cdot
    \mathbf{w}_h` is a multiple of :math:`2\pi` for every pair about no
    centre :math:`\mathbf{c}` tried. *k* is Cartesian.
    '''
    lhs = np.array([np.eye(len(k)) - rot for rot in rots])
    shift = np.array([k - k @ rot for rot in rots])
    centres = [np.linalg.lstsq(np.concatenate(lhs), t.ravel(), rcond=None)[0]]
    centres += [np.linalg.lstsq(m, x, rcond=None)[0] for m, x in zip(lhs, t)]
    for c in centres:
        w = t - lhs @ c
        turns = shift @ w.T / (2 * PI)
        if np.all(np.abs(turns - np.round(turns)) < TOL):
            return np.exp(1j * w @ k)
    return None


def _point_group(rots: list[NDArray[np.float64]], a: NDArray[np.float64]):
    '''
    Private function. The name of the point group of the matrices *rots*
    and its irreps, as (name, [(label, characters over rots)]), or None if
    it is not tabulated (cubic groups whose axes are not x, y, z).
    '''
    if len(rots[0]) == 2:
        dets = [np.linalg.det(r) for r in rots]
        n = sum(d > 0 for d in dets)
        mirrors = n < len(rots)
        lines = [float(np.arctan2(r[1, 0], r[0, 0]) / 2) % PI for r, d in zip(rots, dets) if d < 0]
        alpha = float(np.arctan2(a[0, 1], a[0, 0])) % PI
        dist = [min(abs(phi - alpha) % PI, PI - abs(phi - alpha) % PI) for phi in lines]
        phi0 = lines[int(np.argmin(dist))] if mirrors else 0.
        desc = []
        for r, d in zip(rots, dets):
            if d > 0:
                desc.append(('rot', float(np.arctan2(r[1, 0], r[0, 0]))))
            else:
                phi = float(np.arctan2(r[1, 0], r[0, 0]) / 2)
                desc.append(('mir', 1. if int(round((phi - phi0) * n / PI)) % 2 == 0 else -1.))
        name = ('C{}v'.format(n) if n > 1 else 'Cs') if mirrors else 'C{}'.format(n)
        return name, [(label, np.array([f(x) for x in desc], dtype='c16'))
                             for label, f in _table_2d(n, mirrors)]
    axial = _axial_group(rots, a)
    if axial is not None:
        return axial
    found = [_cubic_class(r) for r in rots]
    det3 = np.array([np.linalg.det(r) for r in rots])
    if None in found or sum(c in ('C3', 'C3^2') for c, d in zip(found, det3) if d > 0) != 8:
        return None
    classes = [str(c) for c in found]
    parity = np.where(det3 > 0, 1., -1.)
    proper = bool(np.all(det3 > 0))
    has_inv = any(np.allclose(r, -np.eye(3), atol=TOL) for r in rots)
    out = []
    if not any(c in ('C4', "C2'") for c in classes):
        name = 'T' if proper else 'Th'
        idx = [_T_CLASSES.index(c) for c in classes]
        for label, row in _T_TABLE.items():
            chi = np.array([row[i] for i in idx], dtype='c16')
            if proper:
                out.append((label, chi))
            else:
                out += [(label + 'g', chi), (label + 'u', chi * parity)]
        return name, out
    name = 'O' if proper else ('Oh' if has_inv else 'Td')
    idx = [_O_CLASSES.index(c.replace('^2', '')) for c in classes]  # C3 and C3^2 are one class in O
    for label, row_o in _O_TABLE.items():
        chi = np.array([row_o[i] for i in idx], dtype='c16')
        if name == 'Oh':
            out += [(label + 'g', chi), (label + 'u', chi * parity)]
        else:
            out.append((label, chi))
    return name, out


class Irreps():
    r'''
    The irreducible representations of the bands at a k-point, see *irreps*.

    Attributes
    ----------
    k : Real ndarray, the k-point
    group : String
        Point group of the little group (Schoenflies: 'C6v', 'C3v', 'Oh', ...).
    operations : List of :class:`Operation`
        The little group of *k*.
    energies : Real ndarray
        Energy of each level (group of degenerate bands).
    bands : List of lists of band indices, one per level
    labels : List of strings, one per level
        The irrep (Mulliken label), or a sum
        such as 'A1+B2' for an accidental degeneracy.
    characters : Complex ndarray, shape (n_levels, n_operations)
    '''

    def __init__(self, k, group, operations, energies, bands, labels, characters) -> None:
        self.k = k
        self.group = group
        self.operations = operations
        self.energies = energies
        self.bands = bands
        self.labels = labels
        self.characters = characters


def _irreps(ks: KSpace, k: NDArray[np.float64], ops: list[Operation], deg_tol: float) -> Irreps | None:
    '''
    Private function. *irreps*, or None if the point group of the little
    group is not tabulated, or acts projectively.
    '''
    little = [op for op in ops if not op.antiunitary and _invariant(ks, op, k)]
    rots = [op.rotation for op in little]
    a = np.array(ks.lat.prim_vec, dtype='f8')
    phases = _small_phases(ks.k_basis @ k, rots, np.array([op.translation for op in little]))
    table = _point_group(rots, a)
    if phases is None or table is None:
        return None
    name, irreps = table
    if ks.spin:
        irreps = _double_group(rots, a, irreps)
    en, vec = ks._eigs(k[None], eigenvec=True)
    en, vec = en[0].real, vec[0]
    blocks = (*_position_blocks(ks), np.linalg.pinv(a))
    us = np.array([_representations(ks, op, k[None], blocks)[0][0] * z for op, z in zip(little, phases)])
    levels = np.split(np.arange(ks.norb), np.flatnonzero(np.diff(en) > deg_tol) + 1)
    chars = np.array([np.einsum('ia,gij,ja->g', vec[:, lv].conj(), us, vec[:, lv]) for lv in levels])
    chi = np.array([c for _, c in irreps])
    mult = (chi.conj() @ chars.T).T / len(little)
    error_handling.multiplicities(mult)
    labels = []
    for row in np.round(mult.real).astype(int):
        labels.append('+'.join(('{}'.format(m) if m > 1 else '') + label
                                         for (label, _), m in zip(irreps, row) if m))
    return Irreps(k, name, little, np.array([en[lv].mean() for lv in levels]),
                       [lv.tolist() for lv in levels], labels, chars)


def irreps(
    ks: KSpace, k: ArrayLike, ops: list[Operation] | None = None, deg_tol: float = 1e-6,
) -> Irreps:
    r'''
    Get the irreducible representations of the bands at a k-point
    (Bouckaert, Smoluchowski and Wigner, Phys. Rev. 50, 58 (1936)): the
    little group of :math:`\mathbf{k}` (the unitary operations with
    :math:`g\mathbf{k} = \mathbf{k}` modulo a reciprocal lattice vector),
    the characters :math:`\chi(g) = \mathrm{Tr}\,V^\dagger U_g(\mathbf{k})V`
    on each level :math:`V` (degenerate bands within *deg_tol*), and their
    decomposition on the character table of the point group.

    Tabulated: the ten 2D point groups and the 32 3D ones (the cubic ones
    with the cube axes along x, y, z; the others about any axis), and
    their double groups if ``spin=True``. Conventions:

    * in C4v and C6v (and C2v), :math:`\sigma_v` is the class of the mirror
      lines closest to :math:`\mathbf{a}_1` (B1 is even under it); in D4,
      D6, D4h, D6h, D2d and D3h, :math:`C_2'` is the class of the twofold
      axes closest to it (B1, or A1 of D3h, is even under it). In D2 and D2h,
      B1, B2 and B3 are even about the axes closest to z, y and x;
    * the complex pairs of the cyclic groups are ¹E (:math:`\chi(C_n) =
      e^{2\pi i/n}`, :math:`C_n` counterclockwise about the axis, whose
      last nonzero component is positive) and ²E; in T, :math:`C_3`
      is the counterclockwise rotation about [111];
    * double groups are labelled by the angular momentum :math:`j` about the
      axis: E1/2, E3/2, ... and, one-dimensional, ¹E1/2 (:math:`\chi =
      e^{ij\theta}`), ²E1/2, A3/2 (:math:`j = 3/2` of C3); in the cubic
      groups, E1/2, E5/2 and G3/2 are :math:`\Gamma_6`, :math:`\Gamma_7` and
      :math:`\Gamma_8`. Operations with explicit *orbitals* need the sign
      of the spin rotation that *find_symmetries* takes.

    An operation with a fractional translation (glide, screw) counts with
    the phase :math:`e^{i\mathbf{k}\cdot\mathbf{w}}` of that translation,
    which covers every point inside the zone. On its boundary the little
    group of a nonsymmorphic structure can be projective (bands stick
    together there): not covered, a ValueError.

    Parameters
    ----------
    ks : **KSpace** instance, Hermitian, 2D or 3D (dim = space_dim)
    k : k-point (coordinates of *get_ham*)
    ops : List of :class:`Operation`, default None (*find_symmetries*)
    deg_tol : Positive real, default 1e-6
        Energies closer than this are one level.

    Returns
    -------
    result : :class:`Irreps`

    Examples
    --------
    Example usage::

        res = irreps(graphene, K)
        res.group, res.labels      # 'C3v', ['E'] (the Dirac point)
    '''
    error_handling.full_dim(ks.dim, ks.space_dim)
    error_handling.dim_irreps(ks.dim)
    error_handling.hermitian_model(ks.is_hermitian())
    error_handling.no_overlap(ks._overlap_hop)
    error_handling.k_vector(k, 'k', ks.dim)
    error_handling.positive_real(deg_tol, 'deg_tol')
    ops = find_symmetries(ks, antiunitary=False) if ops is None else ops
    error_handling.operations(ops)
    res = _irreps(ks, np.array(k, dtype='f8'), ops, deg_tol)
    error_handling.tabulated(res)
    assert res is not None
    return res


def _rotation_data(ks: KSpace, op: Operation, bands: list[int]) -> tuple[int, float, list, Callable]:
    r'''
    Private function. For a rotation :math:`C_n` of a 2D model: :math:`n`,
    the signed angle, the points with a nontrivial stabilizer, one per
    orbit, as (k, s) with :math:`C_n^s` the rotation that keeps k, and the
    function ``eig(s, k)``: the eigenvalues of :math:`C_n^s` on *bands* at k.
    '''
    error_handling.dim_exact(ks.dim, 2)
    error_handling.full_dim(ks.dim, ks.space_dim)
    error_handling.is_operation(op)
    error_handling.proper_rotation(op)
    error_handling.band_indices(bands, ks.norb)
    error_handling.is_symmetry(ks.symmetry_error(op), 1e-8)
    theta = float(np.arctan2(op.rotation[1, 0], op.rotation[0, 0]))
    n = int(round(2 * PI / abs(theta)))
    rec = ks.rec_vec_k
    blocks = (*_position_blocks(ks), np.linalg.pinv(np.array(ks.lat.prim_vec, dtype='f8')))
    cache: dict = {}

    def eig(power, k):
        key = (power, tuple(k))
        if key not in cache:
            v = ks._subspaces(k[None], bands)[0]
            u = _representations(ks, op ** power, k[None], blocks)[0][0]
            m = v.conj().T @ u @ v
            error_handling.invariant_bands(np.linalg.svd(m, compute_uv=False))
            cache[key] = np.linalg.eigvals(m)
        return cache[key]

    # the orbits of op on the grid of fractional coordinates n/6 (mapped onto itself)
    grid = np.array(list(itertools.product(np.arange(6) / 6, repeat=2)))
    f = np.linalg.solve(rec.T, (_image(ks, op, grid @ rec) @ ks.k_basis).T).T
    image = (np.round(f * 6).astype(int) % 6) @ np.array([6, 1])  # index of the image in grid
    seen = np.zeros(len(grid), bool)
    points = []
    for start in range(len(grid)):
        if seen[start]:
            continue
        orbit = [start]
        while image[orbit[-1]] != start:
            orbit.append(int(image[orbit[-1]]))
        seen[orbit] = True
        if len(orbit) < n:
            points.append((grid[start] @ rec, len(orbit)))
    return n, theta, points, eig


def rotation_indicator(ks: KSpace, op: Operation, bands: list[int]) -> int:
    r'''
    Get the Chern number modulo :math:`n` of a group of bands of a
    :math:`C_n`-symmetric 2D model from its rotation eigenvalues (Fang,
    Gilbert and Bernevig, Phys. Rev. B 86, 115112 (2012)):

    .. math::

        e^{2\pi i C/n} = (-1)^{FN}\prod_{\mathbf{k}_*}\ \prod_{m \in \mathrm{bands}}
        \lambda_m\big(\mathbf{k}_*, C_n^{s}\big)\, ,

    over one point :math:`\mathbf{k}_*` of each orbit of the points left
    invariant by some power of :math:`C_n` (:math:`s` the length of the
    orbit, :math:`C_n^s` the rotation that keeps it): :math:`\Gamma` and
    M, and X for :math:`C_4`; :math:`\Gamma`, K and K' for :math:`C_3`;
    :math:`\Gamma`, K and M for :math:`C_6`; the four time-reversal
    invariant momenta for :math:`C_2`. When :math:`U_{C_n}^n = -1` (spin
    1/2), the eigenvalues are those of :math:`e^{i\pi/n}C_n`, whose
    :math:`n`-th power is 1: this gives the factor :math:`(-1)^{FN} =
    (-1)^N`, :math:`N` = len(*bands*), for :math:`C_3`, :math:`C_4` and
    :math:`C_6`, and 1 for :math:`C_2`. No integral over the zone: only the
    eigenvalues at a few points.

    Parameters
    ----------
    ks : **KSpace** instance, 2D (dim = space_dim)
    op : :class:`Operation`
        A rotation :math:`C_n` (n = 2, 3, 4 or 6),
        unitary, a symmetry of the model, about its centre (see *Operation*).
        Its sense sets the sign: :math:`C` is that of *chern_number* for a
        counterclockwise rotation.
    bands : List of band indices (isolated from the others at the invariant points)

    Returns
    -------
    c : Integer, :math:`C \bmod n`, in [0, n)
    '''
    n, theta, points, eig = _rotation_data(ks, op, bands)
    u_n = _representations(ks, op ** n, np.zeros((1, 2)))[0][0]
    # with U^n = -1 (spin 1/2), e^(i pi/n) U is a rotation with U^n = +1
    shift = 0. if error_handling.rotation_power(u_n) == 1 else np.sign(theta) * PI / n
    product = 1. + 0j
    for k, s in points:
        product *= complex(np.prod(np.exp(1j * shift * s) * eig(s, k)))
    x = float(np.angle(product)) / theta
    error_handling.quantized(x, 'rotation eigenvalues')
    return int(round(x)) % n


def inversion_indicators(ks: KSpace, op: Operation, bands: list[int]) -> tuple[int, int, int, int]:
    r'''
    Get the symmetry indicators of a 3D inversion- and time-reversal
    symmetric insulator (Khalaf, Po, Vishwanath and Watanabe, Phys. Rev. X
    8, 031070 (2018)) from the numbers :math:`n^\pm_{\mathbf{K}}` of
    occupied states of parity :math:`\pm1` at the eight time-reversal
    invariant momenta :math:`\mathbf{K}`:

    .. math::

        z_4 = \sum_{\mathbf{K}} \frac{n^+_{\mathbf{K}} - n^-_{\mathbf{K}}}{4} \bmod 4\, ,\qquad
        z_{2,i} = \sum_{K_i = 1/2} \frac{n^+_{\mathbf{K}} - n^-_{\mathbf{K}}}{4} \bmod 2\, ,

    :math:`K_i` the fractional coordinate along :math:`\mathbf{b}_i`.
    :math:`z_4 \bmod 2` is the strong :math:`\mathbb{Z}_2` index
    :math:`\nu_0` and :math:`z_{2,i}` the weak ones :math:`\nu_i` (Fu and
    Kane 2007, see *z2_indices_3d*); :math:`z_4 = 2` (with
    :math:`\nu_0 = 0`) is an insulator that :math:`\mathbb{Z}_2` misses: a
    doubled strong topological insulator, with hinge states.

    Parameters
    ----------
    ks : **KSpace** instance, 3D
    op : :class:`Operation`
        The inversion (rotation :math:`-1`), unitary, a
        symmetry of the model, about its centre.
    bands : List of band indices (an even number: Kramers pairs)

    Returns
    -------
    indicators : Tuple of four integers :math:`(z_4, z_{2,1}, z_{2,2}, z_{2,3})`
    '''
    error_handling.dim_exact(ks.dim, 3)
    error_handling.is_operation(op)
    error_handling.inversion_operation(op)
    error_handling.even_bands(bands)
    error_handling.band_indices(bands, ks.norb)
    error_handling.is_symmetry(ks.symmetry_error(op), 1e-8)
    fracs = np.array(list(itertools.product((0., 0.5), repeat=3)))
    ks_trim = fracs @ ks.rec_vec_k
    v = ks._subspaces(ks_trim, bands)
    u = _representations(ks, op, ks_trim)[0]
    diff = np.zeros(8)
    for p in range(8):
        xi = np.linalg.eigvals(v[p].conj().T @ u[p] @ v[p])
        error_handling.parities(xi)
        diff[p] = np.sum(xi.real > 0) - np.sum(xi.real < 0)
    z4 = int(round(diff.sum() / 4)) % 4
    weak = [int(round(diff[fracs[:, i] == 0.5].sum() / 4)) % 2 for i in range(3)]
    return z4, weak[0], weak[1], weak[2]


def corner_charge(ks: KSpace, op: Operation, bands: list[int]) -> float:
    r'''
    Get the corner charge of a :math:`C_n`-symmetric 2D insulator from its
    rotation eigenvalues (Benalcazar, Li and Hughes, Phys. Rev. B 99,
    245151 (2019)):

    .. math::

        Q^{(2)} &= \tfrac{1}{4}\left(-[X_1^{(2)}] - [Y_1^{(2)}] + [M_1^{(2)}]\right),\qquad
        Q^{(3)} = \tfrac{1}{3}[K_2^{(3)}],\\
        Q^{(4)} &= \tfrac{1}{4}\left([X_1^{(2)}] + 2[M_1^{(4)}] + 3[M_2^{(4)}]\right),\qquad
        Q^{(6)} = \tfrac{1}{4}[M_1^{(2)}] + \tfrac{1}{6}[K_1^{(3)}]

    modulo 1, :math:`[\Pi_p^{(m)}] = \#\Pi_p^{(m)} - \#\Gamma_p^{(m)}` the number of
    bands of eigenvalue :math:`e^{2\pi i(p-1)/m}` of the rotation
    :math:`C_m` that keeps :math:`\Pi`, minus that at :math:`\Gamma` (X, Y
    and M the points :math:`\mathbf{b}_1/2`, :math:`\mathbf{b}_2/2` and
    :math:`(\mathbf{b}_1+\mathbf{b}_2)/2`, K a corner of the hexagonal zone). It is
    the excess number of electrons (charge in units of :math:`-e`, as
    *higher_order.corner_charges*) in one of the :math:`n` equal sectors of a
    :math:`C_n`-symmetric flake of whole unit cells, with *bands* filled in the
    bulk (and the edge states below the bulk gap) on an ionic background of
    len(*bands*) electrons per cell. For :math:`C_4` a sector is a quadrant;
    for :math:`C_2` it is half of the flake, and so holds *two* corners of a
    parallelogram: only their sum is quantized. The flake is built from the unit cell, so the
    rotation must be about its centre: it maps the orbitals of the unit
    cell onto themselves. The formulas assume a spinless model with time
    reversal, and those of :math:`C_2` and :math:`C_3` a vanishing
    polarization, without which the charge of a sector grows with its
    edges (a ValueError).

    Parameters
    ----------
    ks : **KSpace** instance, 2D, spinless
    op : :class:`Operation`
        A rotation :math:`C_2`, :math:`C_3`, :math:`C_4` or :math:`C_6`
        about the centre of the
        unit cell, unitary, a symmetry of the model.
    bands : List of band indices (the occupied bands)

    Returns
    -------
    q : Real number in [0, 1), a multiple of 1/n
    '''
    error_handling.spinless_irreps(ks.spin)
    n, theta, points, eig = _rotation_data(ks, op, bands)
    error_handling.cell_rotation(_Action(ks, op).L)
    b1, b2 = ks.rec_vec_k
    gamma = np.zeros(2)

    def count(k, s, p):
        '''[Pi_p] at k, whose stabilizer C_(n/s) is generated by g^s'''
        target = np.exp(1j * np.sign(theta) * 2 * PI * (p - 1) * s / n)
        return int(np.sum(np.abs(eig(s, k) - target) < 1e-4)) - int(np.sum(np.abs(eig(s, gamma) - target) < 1e-4))

    m = (b1 + b2) / 2
    if n == 2:
        x, y, xy = (count(k, 1, 1) for k in (b1 / 2, b2 / 2, m))
        error_handling.no_polarization(x % 2 or y % 2 or xy % 2)
        return float((-x - y + xy) / 4 % 1.)
    if n == 4:
        return float((count(b1 / 2, 2, 1) + 2 * count(m, 1, 1) + 3 * count(m, 1, 2)) / 4 % 1.)
    # the first K point: the one, besides Gamma, that C3 keeps
    corner = next(k for k, s in points if s == n // 3 and np.any(k))
    if n == 3:
        error_handling.no_polarization((count(corner, 1, 1) + 2 * count(corner, 1, 2)) % 3)
        return count(corner, 1, 2) % 3 / 3
    return (3 * count(m, 3, 1) + 2 * count(corner, 2, 1)) % 12 / 12


def irreducible_mesh(
    ks: KSpace, ops: list[Operation], nk: int | tuple[int, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r'''
    Get the irreducible k-points of the uniform mesh of *KSpace.mesh_grid*:
    one per orbit of the group generated by the operations *ops*, and the
    fraction of the mesh in its orbit. For a quantity that the symmetries leave invariant (the energies, the
    density of states, the trace of a response tensor),

    .. math::

        \frac{1}{N}\sum_{\mathbf{k}} f(\mathbf{k}) = \sum_i w_i f(\mathbf{k}_i)\, .

    A quantity that they change (a velocity, the Berry curvature under a
    mirror or time reversal, a component of a tensor) has to be averaged
    over the group first.

    Parameters
    ----------
    ks : **KSpace** instance, whose lattice fills its space (dim = space_dim)
    ops : List of :class:`Operation`
        Symmetries of the model (*find_symmetries*). Antiunitary ones
        count: time reversal joins :math:`\mathbf{k}` and
        :math:`-\mathbf{k}`.
    nk : Positive integer, or tuple of *dim* positive integers
        Points along each reciprocal lattice vector. Every operation must
        map the mesh onto itself (a ValueError otherwise).

    Returns
    -------
    k : Real ndarray, shape (n_irr, dim)
        Coordinates of *get_ham*.
    weights : Real ndarray, shape (n_irr,), of sum 1

    Examples
    --------
    Example usage::

        k, w = irreducible_mesh(graphene, find_symmetries(graphene), 60)   # 331 points of 3600
        energy = 2 * w @ np.minimum(graphene.get_bands(k) - mu, 0.).sum(axis=1)
    '''
    error_handling.full_dim(ks.dim, ks.space_dim)
    error_handling.operations(ops)
    error_handling.nk(nk, ks.dim)
    shape = np.array([nk] * ks.dim if isinstance(nk, int) else nk)
    size = int(np.prod(shape))
    ints = np.stack(np.unravel_index(np.arange(size), tuple(shape)), axis=1)
    k = (ints / shape) @ ks.rec_vec_k
    to_frac = np.linalg.inv(ks.rec_vec_k)
    rows = []
    for op in ops:
        error_handling.operation_space(op, ks.space_dim)
        image = (_image(ks, op, k) @ ks.k_basis) @ to_frac * shape
        error_handling.maps_mesh(np.abs(image - np.round(image)))
        rows.append(np.ravel_multi_index(tuple((np.round(image).astype(int) % shape).T), tuple(shape)))
    start = np.tile(np.arange(size), len(ops))
    graph = sp.coo_matrix((np.ones(len(start)), (start, np.concatenate(rows))), shape=(size, size))
    _, orbit = connected_components(graph, directed=False)
    _, first, count = np.unique(orbit, return_index=True, return_counts=True)
    return k[first], count / size


def _closure(ks: KSpace, ops: list[Operation]) -> list[Operation]:
    '''
    Private function. The group generated by *ops* (modulo lattice
    translations, and the phase of the orbital matrices): the products of
    the generators with the elements found, breadth first from the identity.
    '''
    a = np.array(ks.lat.prim_vec, dtype='f8')
    pinv = np.linalg.pinv(a)
    m = None if ops[0].orbitals is None else len(ops[0].orbitals)
    group = [Operation(np.eye(ks.space_dim), orbitals=None if m is None else np.eye(m))]

    def key(g):
        f = g.translation @ pinv
        frac = np.round(f % 1. * 1e6) % 1e6  # modulo the lattice
        return (g.antiunitary, _key(g.rotation), tuple(frac + 0.), tuple(np.round(g.translation - f @ a, 6) + 0.))

    def same(g, h):  # same element up to the phase of the orbital matrix (same key)
        if g.orbitals is None:
            return True
        overlap = np.trace(g.orbitals.conj().T @ h.orbitals) / len(g.orbitals)
        return bool(np.allclose(h.orbitals, overlap * g.orbitals, atol=TOL))

    buckets: dict = {key(group[0]): [group[0]]}

    def find(g):
        return any(same(g, e) for e in buckets.get(key(g), []))

    gens: list[Operation] = []
    for op in ops:  # a generator already in the group adds nothing
        if find(group[0] @ op):
            continue
        gens.append(op)
        n = 0
        while n < len(group):
            h = group[n]
            n += 1
            for s in gens:
                g = s @ h
                bucket = buckets.setdefault(key(g), [])
                if not any(same(g, e) for e in bucket):
                    bucket.append(g)
                    group.append(g)
                    error_handling.group_size(len(group))
    return group


def symmetrize(ks: KSpace, ops: list[Operation]) -> KSpace:
    r'''
    Symmetrize a model: the group average of its hoppings,

    .. math::

        H_{\mathrm{sym}} = \frac{1}{|G|}\sum_{g\in G} g\,H\,g^{-1},\qquad
        (gHg^{-1})_{\pi(a)\pi(b)}(R\mathbf{R} + \mathbf{L}_b - \mathbf{L}_a) =
        D\,H_{ab}(\mathbf{R})\,D^\dagger

        (D\,H_{ab}(\mathbf{R})^*D^\dagger \text{ if } g \text{ is antiunitary}),

    over the group :math:`G` generated by *ops*, as
    ``TBmodels.Model.symmetrize``. A model read from Wannier90, whose
    symmetries are broken by numerical noise, gets them back exactly: its
    degeneracies become exact, and *symmetry_error* zero. A symmetric model
    is unchanged; the result is the projection of the hoppings onto the
    symmetric ones (closest in the Frobenius norm).

    Parameters
    ----------
    ks : **KSpace** instance, without overlap
        Value functions are evaluated with *params*.
    ops : List of :class:`Operation`, the generators

    Returns
    -------
    ks_sym : **KSpace** instance, on the same lattice
    '''
    error_handling.no_overlap(ks._overlap_hop)
    error_handling.operations(ops)
    group = _closure(ks, ops)
    a = np.array(ks.lat.prim_vec, dtype='f8')
    pinv = np.linalg.pinv(a)
    norb = ks.norb
    # H(R) as an array (cells, norb, norb), cells the integer lattice vectors R
    i, j, d, t = ks._hop_arrays(ks._hop)
    keys = np.round(d @ pinv).astype(np.int64).reshape(len(t), ks.dim)
    cells, inv = np.unique(np.vstack([np.zeros((1, ks.dim), np.int64), keys]), axis=0, return_inverse=True)
    inv = inv.ravel()
    hams = np.zeros((len(cells), norb, norb), dtype='c16')
    hams[inv[0]] = np.diag(ks.onsite) + ks._onsite_offdiag
    np.add.at(hams, (inv[1:], i, j), t)

    def images(g):
        '''g H g^-1 as (new cells per element, shape (cells, norb, norb, dim), values)'''
        act = _Action(ks, g)
        rot = np.round(a @ g.rotation.T @ pinv).astype(np.int64)  # R (n @ a) = (n @ rot) @ a
        u = np.zeros((norb, norb), dtype='c16')
        shift = np.zeros((norb, ks.dim), np.int64)  # L_s of the source of each target orbital
        for s, target in enumerate(act.perm):
            u[np.ix_(act.idx[target], act.idx[s])] = act.D[s]
            shift[act.idx[target]] = act.L[s]
        w = u @ (hams.conj() if g.antiunitary else hams) @ u.conj().T
        new = (cells @ rot)[:, None, None, :] + (shift[None, :, :] - shift[:, None, :])[None]
        return new, w

    # the new cells, encoded as integers
    new_cells = []
    for g in group:
        new, _ = images(g)
        new_cells.append(np.unique(new.reshape(-1, ks.dim), axis=0))
    out_cells = np.unique(np.vstack(new_cells), axis=0)
    lo = out_cells.min(axis=0)
    base = out_cells.max(axis=0) - lo + 1
    strides = np.cumprod(np.concatenate([[1], base[:-1]])).astype(np.int64)
    codes = (out_cells - lo) @ strides
    order = np.argsort(codes)
    codes, out_cells = codes[order], out_cells[order]
    out: NDArray[np.complex128] = np.zeros(len(out_cells) * norb * norb, dtype='c16')
    rc = np.arange(norb * norb).reshape(1, norb, norb)
    for g in group:
        new, w = images(g)
        pos = np.searchsorted(codes, (new - lo) @ strides)
        flat = (pos * norb * norb + rc).ravel()
        out += np.bincount(flat, w.real.ravel(), len(out)) + 1j * np.bincount(flat, w.imag.ravel(), len(out))
    out = out.reshape(len(out_cells), norb, norb) / len(group)
    new_ks = KSpace(ks.lat, spin=ks.spin)
    new_ks._nonreciprocal = ks._nonreciprocal
    zero = int(np.flatnonzero(~out_cells.any(axis=1))[0])
    new_ks.onsite = np.diag(out[zero]).copy()
    out[zero] -= np.diag(np.diag(out[zero]))
    c, ii, jj = np.nonzero(np.abs(out) > 1e-14)
    R_cart = out_cells.astype('f8') @ a
    hops = [(int(x), int(y), R_cart[z], complex(out[z, x, y])) for z, x, y in zip(c, ii, jj)]
    new_ks._hop = hops
    return new_ks
