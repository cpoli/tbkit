r'''
Continuum discretization: turn a k·p (continuum) Hamiltonian, a polynomial
in the momenta :math:`k_x, k_y, k_z` with constant (possibly symbolic)
matrix coefficients, into a Tight-Binding model on a square or cubic grid
of spacing *a*.

Each momentum is the derivative :math:`k_x = -i\partial_x`, and a power
:math:`k_x^n` is replaced by the half-step finite difference
:math:`D_hf(x) = [f(x+h/2) - f(x-h/2)]/h` applied *n* times, with
:math:`h = a` for an even *n* and :math:`h = 2a` for an odd one, so that
every shift is a whole number of sites (the scheme of Kwant's
``kwant.continuum``). In k-space this replaces

.. math::

    k^n \to \Big(\tfrac{2}{a}\sin\tfrac{ka}{2}\Big)^n \;(n\text{ even}),\qquad
    k^n \to \Big(\tfrac{1}{a}\sin ka\Big)^n \;(n\text{ odd}),

which agrees with :math:`k^n` up to :math:`O(a^2)` and keeps a Hermitian
Hamiltonian Hermitian: :math:`k_x\to-i(\psi_{n+1}-\psi_{n-1})/2a`,
:math:`k_x^2\to-(\psi_{n+1}-2\psi_n+\psi_{n-1})/a^2`. Products of momenta
along different axes multiply their stencils. The coefficients do not
depend on the position, so the order of the factors does not matter.

* *discretize_symbolic* returns the hopping matrices :math:`T(\mathbf{R})`
  as sympy matrices in the grid spacing *a*, to inspect.
* *discretize* builds the **KSpace** model with
  :math:`H(\mathbf{k}) = \sum_\mathbf{R} T(\mathbf{R})e^{i\mathbf{k}\cdot\mathbf{R}}`.
  Its free symbols (*M*, *B*, ...) become parameters of value functions,
  set by ``get_ham(k, M=...)`` or *KSpace.set_params*.
  *bridges.finite_system* then gives the matching real-space **System**.

sympy is an optional dependency: ``pip install "tbkit[continuum]"``.
'''
from __future__ import annotations

import functools
import inspect
import itertools
import string
from fractions import Fraction
from math import comb, prod

import numpy as np

import tbkit.error_handling as error_handling
from tbkit.kspace import KSpace
from tbkit.lattice import Lattice

#: Names of the momenta, along x, y and z.
MOMENTA = ('k_x', 'k_y', 'k_z')


def _sympy():
    '''
    Private function. The sympy module, imported on first use.
    '''
    try:
        import sympy
    except ImportError:
        sympy = None
    error_handling.sympy_module(sympy)
    return sympy


def _namespace(sympy) -> dict:
    '''
    Private function. Names available in a string Hamiltonian: the Pauli
    matrices *sigma_0*, *sigma_x*, *sigma_y*, *sigma_z*, *kron* (Kronecker
    product), and plain symbols for the names sympy would otherwise read
    as its own objects (E, N, O, Q, S, beta, gamma, zeta).
    '''
    space = {name: sympy.Symbol(name) for name in ('E', 'N', 'O', 'Q', 'S', 'beta', 'gamma', 'zeta')}
    space.update({'sigma_0': sympy.eye(2),
                       'sigma_x': sympy.Matrix([[0, 1], [1, 0]]),
                       'sigma_y': sympy.Matrix([[0, -sympy.I], [sympy.I, 0]]),
                       'sigma_z': sympy.Matrix([[1, 0], [0, -1]]),
                       'kron': lambda *ms: sympy.kronecker_product(*ms)})
    return space


def _matrix(sympy, hamiltonian):
    '''
    Private function. The Hamiltonian as a square sympy Matrix whose free
    symbols are all real, and the map back to the original symbols.
    '''
    error_handling.continuum_type(hamiltonian, (str, sympy.Basic, sympy.MatrixBase))
    ham = hamiltonian
    if isinstance(hamiltonian, str):
        from sympy.parsing.sympy_parser import parse_expr
        error = None
        try:
            ham = parse_expr(hamiltonian, local_dict=_namespace(sympy))
        except Exception as err:  # parse_expr raises many types
            error = err
        error_handling.continuum_parsed(error, hamiltonian)
        error_handling.continuum_type(ham, (sympy.Basic, sympy.MatrixBase))
    ham = sympy.Matrix(ham) if isinstance(ham, sympy.MatrixBase) else sympy.Matrix([[ham]])
    error_handling.continuum_square(ham.shape)
    real = {s: sympy.Symbol(s.name, real=True) for s in ham.free_symbols}
    return ham.xreplace(real), {r: s for s, r in real.items()}


@functools.lru_cache(maxsize=None)
def _stencil(n: int) -> tuple:
    r'''
    Private function. The finite difference of :math:`k^n`, times
    :math:`a^n` and divided by :math:`(-i)^n`: ((shift in sites,
    coefficient), ...), with exact Fraction coefficients.
    '''
    h = 1 if n % 2 == 0 else 2
    return tuple(((n - 2*m) * h // 2, Fraction(comb(n, m) * (-1)**m, h**n)) for m in range(n + 1))


@functools.lru_cache(maxsize=None)
def _term_stencil(powers: tuple[int, ...]) -> tuple:
    r'''
    Private function. The stencil of :math:`k_x^{n_x}k_y^{n_y}\cdots`
    (*powers*), the product of the stencils of each axis: ((R, coefficient), ...).
    '''
    return tuple((tuple(shift for shift, _ in steps), prod((c for _, c in steps), start=Fraction(1)))
                 for steps in itertools.product(*(_stencil(n) for n in powers)))


def _number(c):
    '''
    Private function. A real sympy number as an exact Fraction, or a float.
    '''
    return Fraction(int(c.p), int(c.q)) if c.is_Rational else float(c)


def _sympy_number(sympy, c):
    '''
    Private function. The sympy number of a Fraction or a float.
    '''
    return sympy.Rational(c.numerator, c.denominator) if isinstance(c, Fraction) else sympy.Float(c)


def _split(sympy, entry, momenta: list) -> dict:
    '''
    Private function. A polynomial *entry* in the *momenta* as
    {powers: {monomial of the parameters: number}}, the monomials free of
    numerical factors.
    '''
    out: dict = {}
    for term in sympy.Add.make_args(sympy.expand(entry)):
        coeff, kpart = term.as_independent(*momenta, as_Add=False)
        exps = kpart.as_powers_dict()
        powers = tuple(int(exps.get(k, 0)) for k in momenta)
        num, mono = coeff.as_coeff_Mul()
        cell = out.setdefault(powers, {})
        cell[mono] = cell.get(mono, 0) + _number(num)
    return out


def _times(sympy, mono, factor) -> tuple:
    '''
    Private function. *mono* times the sympy *factor* (a phase, or
    conjugation if None), as (number, monomial).
    '''
    num, mono = (mono.conjugate() if factor is None else mono * factor).as_coeff_Mul()
    return _number(num), mono


def _discretize_uncached(sympy, hamiltonian, dim: int | None) -> tuple:
    '''
    Private function. *_discretize* without its cache.
    '''
    ham, originals = _matrix(sympy, hamiltonian)
    names = {s.name for s in ham.free_symbols}
    error_handling.continuum_symbols(names)
    used = [d for d, k in enumerate(MOMENTA) if k in names]
    if dim is None:
        dim = max(used, default=0) + 1
    error_handling.continuum_dim(dim, used)
    momenta = [sympy.Symbol(k, real=True) for k in MOMENTA[:dim]]
    norb = ham.shape[0]
    # (-i)^n of k^n -> (-i)^n D^n, applied to each monomial once
    phases = (None, -sympy.I, -1, sympy.I)
    phased: dict = {}
    coeffs: dict = {}  # (i, j) -> {powers: {monomial: number}}
    acc: dict = {}     # (R, i, j) -> {(monomial, degree): number}
    for i, j in itertools.product(range(norb), repeat=2):
        entry = ham[i, j]
        if entry == 0:
            continue
        error_handling.continuum_polynomial((i, j), entry.is_polynomial(*momenta))
        coeffs[i, j] = _split(sympy, entry, momenta)
        for powers, monos in coeffs[i, j].items():
            deg = sum(powers)
            pairs = []
            for mono, num in monos.items():
                if deg % 4 == 0:
                    pairs.append((mono, num))
                    continue
                key = (mono, deg % 4)
                if key not in phased:
                    phased[key] = _times(sympy, mono, phases[deg % 4])
                c, m = phased[key]
                pairs.append((m, num * c))
            for R, frac in _term_stencil(powers):
                cell = acc.setdefault((R, i, j), {})
                for mono, num in pairs:
                    cell[mono, deg] = cell.get((mono, deg), 0) + num * frac
    back: dict = {}
    entries = []
    for (R, i, j), cell in sorted(acc.items()):
        terms = tuple((back.setdefault(mono, mono.xreplace(originals)), deg, c)
                      for (mono, deg), c in cell.items() if c != 0)
        if terms:
            entries.append((R, i, j, terms))
    compiled = {mono: _compiled(sympy, mono) for mono in back.values()}
    return tuple(entries), dim, norb, _hermitian(sympy, coeffs, norb), compiled


#: Results of *_discretize*, by (hamiltonian or its srepr, dim).
_CACHE: dict = {}
_CACHE_SIZE = 128


def _discretize(sympy, hamiltonian, dim: int | None) -> tuple:
    '''
    Private function. The hoppings of *discretize_symbolic*, independent of
    the grid spacing, as a tuple of entries
    (R, i, j, ((monomial, power of 1/a, number), ...)) sorted by R then
    (i, j), the dimension, the number of orbitals, whether the
    Hamiltonian is Hermitian (for real parameters), and the *_compiled*
    form of each monomial. Memoized: discretizing
    the same Hamiltonian again (another *a*) does no symbolic work.
    '''
    key = (hamiltonian if isinstance(hamiltonian, str) else sympy.srepr(hamiltonian), dim)
    if key in _CACHE:
        return _CACHE[key]
    result = _discretize_uncached(sympy, hamiltonian, dim)
    if len(_CACHE) >= _CACHE_SIZE:
        del _CACHE[next(iter(_CACHE))]
    _CACHE[key] = result
    return result


def _simple(sympy, mono) -> bool:
    '''
    Private function. Whether *mono* is a product of integer powers of real
    symbols and *I*, so that its expanded form is canonical.
    '''
    return all(f in (sympy.I, sympy.S.One) or (f.as_base_exp()[0].is_Symbol and f.as_base_exp()[1].is_Integer)
               for f in sympy.Mul.make_args(mono))


def _hermitian(sympy, coeffs: dict, norb: int) -> bool:
    r'''
    Private function. Whether :math:`H = H^\dagger` for real momenta and
    parameters, compared coefficient by coefficient of the monomials in k.
    '''
    for i in range(norb):
        for j in range(i, norb):
            cij, cji = coeffs.get((i, j), {}), coeffs.get((j, i), {})
            for powers in cij.keys() | cji.keys():
                mine, theirs = cij.get(powers, {}), cji.get(powers, {})
                conj: dict = {}
                for mono, num in theirs.items():
                    c, m = _times(sympy, mono, None)
                    conj[m] = conj.get(m, 0) + num * c
                if {m: n for m, n in mine.items() if n != 0} == {m: n for m, n in conj.items() if n != 0}:
                    continue
                if all(_simple(sympy, m) for m in itertools.chain(mine, theirs)):
                    return False
                diff = (sympy.Add(*(_sympy_number(sympy, n) * m for m, n in mine.items()))
                        - sympy.conjugate(sympy.Add(*(_sympy_number(sympy, n) * m for m, n in theirs.items()))))
                if sympy.simplify(diff) != 0:
                    return False
    return True


def _symbolic(sympy, entries: tuple, norb: int) -> dict:
    '''
    Private function. The hopping matrices of *discretize_symbolic*, from
    the entries of *_discretize*.
    '''
    a = sympy.Symbol('a')
    hops: dict = {}
    for R, i, j, terms in entries:
        hops.setdefault(R, sympy.zeros(norb))[i, j] = sympy.Add(
            *(_sympy_number(sympy, c) * mono / a**deg for mono, deg, c in terms))
    return hops


def discretize_symbolic(hamiltonian, dim: int | None = None) -> dict:
    r'''
    Discretize a continuum Hamiltonian on a square or cubic grid, keeping
    everything symbolic: the hopping matrices
    :math:`T(\mathbf{R}) = \langle\mathbf{0}|H|\mathbf{R}\rangle` between
    a grid site and the one :math:`\mathbf{R}` sites further, in terms of
    the grid spacing *a* and the parameters of the Hamiltonian (see the
    module docstring for the scheme).

    Parameters
    ----------
    hamiltonian
        sympy expression or Matrix, or a string, in the
        momenta ``k_x``, ``k_y``, ``k_z``: a polynomial in them with
        constant coefficients. Any other symbol is a parameter, taken real
        (the symbols ``x``, ``y``, ``z`` and ``a`` are not allowed). A
        string may use the Pauli matrices ``sigma_0``, ``sigma_x``,
        ``sigma_y``, ``sigma_z`` and ``kron`` (Kronecker product); ``I``
        is the imaginary unit.
    dim : 1, 2 or 3
        Default value None: the last axis whose momentum
        appears (1 if none).

    Returns
    -------
    hoppings : Dictionary
        key: tuple of *dim* integers
        :math:`\mathbf{R}`, val: sympy Matrix :math:`T(\mathbf{R})`, in
        the symbol ``a`` and those of *hamiltonian*.

    Examples
    --------
    Example usage::

        discretize_symbolic('k_x**2')
        # {(-1,): Matrix([[-1/a**2]]), (0,): Matrix([[2/a**2]]), (1,): Matrix([[-1/a**2]])}
    '''
    sympy = _sympy()
    entries, _, norb, _, _ = _discretize(sympy, hamiltonian, dim)
    return _symbolic(sympy, entries, norb)


def _compiled(sympy, mono) -> tuple:
    '''
    Private function. The monomial *mono* of parameters as (constant,
    ((name, exponent), ...), None), or (1, sorted parameter names, their
    sympy-lambdified function) if a factor is not a power of a parameter.
    '''
    symbols = mono.free_symbols
    if not symbols:
        return complex(mono), (), None
    const, rest = mono.as_independent(*symbols, as_Add=False)
    powers = []
    for base, e in rest.as_powers_dict().items():
        if not (base.is_Symbol and (e.is_Rational or e.is_Float)):
            ordered = sorted(symbols, key=lambda s: s.name)
            return 1., tuple(s.name for s in ordered), sympy.lambdify(ordered, mono, modules='numpy')
        powers.append((base.name, int(e) if e.is_Integer else float(e)))
    return complex(const), tuple(powers), None


class _Value:
    r'''
    Private class. A value function ``value(site_i, site_j, **params)``
    returning a matrix element :math:`\sum_m c_m m(\text{params})`, a
    sum of monomials *m* of the parameters with numerical coefficients.
    '''

    def __init__(self, sympy, monos: list, compiled: dict):
        self._sympy = sympy
        self._monos = monos
        self._powers, self._funcs = [], []
        names: set = set()
        for mono, c in monos:
            k, form, func = compiled[mono]
            if func is None:
                self._powers.append((c * k, form))
                names.update(n for n, _ in form)
            else:
                self._funcs.append((c, form, func))
                names.update(form)
        kind = inspect.Parameter
        self.__signature__ = inspect.Signature(
            [kind('site_i', kind.POSITIONAL_OR_KEYWORD), kind('site_j', kind.POSITIONAL_OR_KEYWORD)]
            + [kind(n, kind.KEYWORD_ONLY) for n in sorted(names)])

    def __call__(self, site_i, site_j, **params):
        total = 0j
        for c, form in self._powers:
            for name, e in form:
                c = c * params[name]**e
            total += c
        for c, names, func in self._funcs:
            total += c * func(*(params[n] for n in names))
        return complex(total)

    @property
    def __name__(self) -> str:  # type: ignore[override]
        nums = (c.real if c.imag == 0 else c for _, c in self._monos)
        return str(self._sympy.Add(*(n * mono for n, (mono, _) in zip(nums, self._monos))))


def discretize(hamiltonian, a: float = 1., dim: int | None = None,
                      tags: str | list[str] | None = None) -> KSpace:
    r'''
    Discretize a continuum (k·p) Hamiltonian into a Tight-Binding **KSpace**
    model on a square (2D) or cubic (3D) grid, or a chain (1D), of spacing
    *a*. The grid has one site per unit cell carrying the *norb* orbitals of
    the Hamiltonian's matrix, all at the origin of the cell, so that
    :math:`H(\mathbf{k}) = \sum_\mathbf{R} T(\mathbf{R})e^{i\mathbf{k}\cdot\mathbf{R}}`
    with the hoppings of *discretize_symbolic*. It agrees with the
    continuum Hamiltonian up to :math:`O(a^2)` near
    :math:`\mathbf{k}=\mathbf{0}`.

    A matrix element with no free symbol becomes a number. One with
    parameters becomes a value function (see *KSpace.set_hopping*): pass
    the parameters to ``get_ham(k, M=...)``, or to *KSpace.set_params* for
    the other methods. A Hamiltonian that is Hermitian for real parameters
    is stored with ``hermitian=True`` (one representative per bond);
    otherwise every matrix element is stored, with ``hermitian=False``.
    Constant onsite terms are in *ks.onsite*.

    Parameters
    ----------
    hamiltonian : sympy expression or Matrix, or a string (see *discretize_symbolic*)
    a
        Real number, at least :math:`\sqrt{0.1}\approx 0.316` (the
        shortest primitive vector of a **Lattice**). Default value 1. Grid
        spacing: to refine the grid, measure lengths in a smaller unit.
    dim : 1, 2 or 3
        Default value None: the last axis whose momentum
        appears (1 if none).
    tags : String or list of strings (1 to 8 characters)
        Default value
        None: 'a', 'b', 'c', ... Tag of each orbital.

    Returns
    -------
    ks : **KSpace** instance (spinless, *norb* orbitals)
        Its
        lattice has *prim_vec* :math:`a\hat{\mathbf{x}}, a\hat{\mathbf{y}},
        (a\hat{\mathbf{z}})`.

    Examples
    --------
    Example usage::

        # the BHZ model of HgTe quantum wells, one spin block
        bhz = discretize('A*(k_x*sigma_x - k_y*sigma_y)'
                                '+ (M - B*(k_x**2 + k_y**2))*sigma_z', a=0.5)
        bhz.set_params(A=1., B=1., M=1.)
        bhz.chern_number([0])
        sys = finite_system(bhz, (40, 40))   # a real-space flake
    '''
    error_handling.positive_real(a, 'a')
    error_handling.continuum_spacing(a)
    sympy = _sympy()
    entries, dim, norb, hermitian, compiled = _discretize(sympy, hamiltonian, dim)
    error_handling.continuum_tags(tags, norb)
    tags = list(tags) if tags is not None else list(string.ascii_letters[:norb])
    space_dim = max(dim, 2)
    origin = (0.,) * space_dim
    prim_vec = [tuple(float(a) * (c == d) for c in range(space_dim)) for d in range(dim)]
    ks = KSpace(Lattice(unit_cell=[{'tag': t, 'r0': origin} for t in tags], prim_vec=prim_vec))
    list_hop = []
    for R, i, j, terms in entries:
        nonzero = [n for n in R if n != 0]
        onsite = not nonzero and i == j
        if hermitian and not onsite and not ((nonzero and nonzero[0] > 0) or (not nonzero and i < j)):
            continue  # the conjugate of a kept representative
        # the coefficient of each monomial of the parameters, at this a
        monos: dict = {}
        for mono, deg, c in terms:
            monos[mono] = monos.get(mono, 0) + c / float(a)**deg
        monos = {mono: c for mono, c in monos.items() if c != 0}
        if not monos:
            continue
        t: complex | _Value
        if any(compiled[mono][1] for mono in monos):
            t = _Value(sympy, list(monos.items()), compiled)
        else:
            t = complex(sum(c * compiled[mono][0] for mono, c in monos.items()))
        if not onsite:
            list_hop.append({'i': i, 'j': j, 'R': R, 't': t})
        elif callable(t):
            # a parametrized onsite energy: a value function on the
            # bond i -> i, R = 0, which set_hopping does not take
            ks._hop_values.append((np.array([i]), np.array([i]), np.zeros((1, ks.space_dim)), t, False))
        else:
            ks.onsite[i] = t
    if list_hop:
        ks.set_hopping(list_hop, hermitian=hermitian)
    if not hermitian:
        ks._nonreciprocal = True
    return ks
