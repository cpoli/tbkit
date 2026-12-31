r"""
Checks of the arguments of the public methods.

Each function returns nothing if its argument is valid. Otherwise it raises a
TypeError, ValueError or RuntimeError whose message says what is expected.
"""
import numpy as np
import inspect


ATOL = 1e-3  # matches the distance/angle tolerance used throughout tbkit.system
TAG_LEN = 8  # longest sublattice tag, in characters (the 'U8' tag field of Lattice.coor)


###############################
# GENERIC EXCEPTION HANDLING
###############################


def boolean(var, var_name):
    '''
    Check if *var* is a boolean.

    Raises
    ------
    TypeError
        Parameter *var* must be a bool.
    '''
    if not isinstance(var, bool):
        raise TypeError('\n\nParameter {} must be a bool.\n'.format(var_name))


def positive_int(var, var_name):
    '''
    Check if *var* is a positive integer.

    Raises
    ------
    TypeError
        Parameter *var* must be an integer.
    ValueError
        Parameter *var* must be a positive integer.
    '''
    if not isinstance(var, int):
        raise TypeError('\n\nParameter {} must be an integer.\n'.format(var_name))
    if var < 1:
        raise ValueError('\n\nParameter {} must be a positive integer.\n'.format(var_name))


def positive_int_lim(var, var_name, nmax):
    '''
    Check if *var* is a positive integer smaller than nmax.

    Raises
    ------
    TypeError
        Parameter *var* must be an integer.
    ValueError
        Parameter *var* must be a positive integer.
    ValueError
        Parameter *var* must be a positive integer
        smaller than nmax.
    '''
    if not isinstance(var, int):
        raise TypeError('\n\nParameter {} must be an integer.\n'.format(var_name))
    if var < 1:
        raise ValueError('\n\nParameter {} must be a positive integer.\n'.format(var_name))
    if var > nmax:
        raise ValueError('\n\nParameter {} must be a positive integer '
                                  'smaller than {}.\n'.format(var_name, nmax))


def real_number(var, var_name):
    '''
    Check if parameter *var* is a real number.

    Raises
    ------
    TypeError
        Parameter *var* must be a real number.
    '''         
    if not isinstance(var, (int, float)):
        raise TypeError('\n\nParameter {} must be a real number.\n'.format(var_name))


def real_numbers(params):
    '''
    Check that every value of the dictionary *params* (name: value) is a
    real number.

    Raises
    ------
    TypeError
        Parameter *name* must be a real number.
    '''
    for name, var in params.items():
        real_number(var, name)


def positive_real(var, var_name):
    '''
    Check if parameter *var* is a positive number.

    Raises
    ------
    TypeError
        Parameter *var* must be a real number.
    ValueError
        Parameter *var* must be a positive number.
    '''         
    if not isinstance(var, (int, float)):
        raise TypeError('\n\nParameter {} must be a real number.\n'.format(var_name))
    if var <= 0:
        raise ValueError('\n\nParameter {} must be a positive number.\n'.format(var_name))


def positive_real_zero(var, var_name):
    '''
    Check if parameter *var* is a positive number or zero.

    Raises
    ------
    TypeError
        Parameter *var* must be a real number.
    ValueError
        Parameter *var* must be a positive number or zero.
    '''         
    if not isinstance(var, (int, float)):
        raise TypeError('\n\nParameter {} must be a real number.\n'.format(var_name))
    if var < 0:
        raise ValueError('\n\nParameter {} must be a positive number or zero.\n'.format(var_name))


def negative_real(var, var_name):
    '''
    Check if parameter *var* is a negative number.

    Raises
    ------
    TypeError
        Parameter *var* must be a real number.
    ValueError
        Parameter *var* must be a negative number.
    '''         
    if not isinstance(var, (int, float)):
        raise TypeError('\n\nParameter {} must be a real number.\n'.format(var_name))
    if var >= 0:
        raise ValueError('\n\nParameter {} must be a negative number.\n'.format(var_name))


def number(var, var_name):
    '''
    Check if parameter *var* is a number.

    Raises
    ------
    TypeError
        Parameter *var* must be a real or complex number.
    '''
    if not isinstance(var, (int, float, complex)):
        raise TypeError('\n\nParameter {} must be a real or complex number.\n'.format(var_name))


def value_params(required, params, func):
    '''
    Check that *params* holds every parameter that the value function *func*
    needs (see *tbkit.values*).

    Raises
    ------
    TypeError
        The value function needs parameters missing from get_ham.
    '''
    missing = [name for name in required if name not in params]
    if missing:
        raise TypeError('\n\nThe value function {} needs the parameter(s) {}: '
                                'pass them to get_ham (or KSpace.set_params).\n'.format(
                                    getattr(func, '__name__', func), ', '.join(missing)))


def value_shape(val, size, spin, func):
    '''
    Check the values returned by the value function *func* for *size*
    bonds or sites: a number or one per entry (or, if *spin*, also a 2x2
    matrix or one per entry).

    Raises
    ------
    ValueError
        The value function must return a number or an array of one value per bond/site.
    '''
    shapes = [(), (size,)] + ([(2, 2), (size, 2, 2)] if spin else [])
    if val.shape not in shapes:
        raise ValueError('\n\nThe value function {} returned shape {}: it must return a number, '
                                 'or one per bond/site (shape ({},)){}.\n'.format(
                                     getattr(func, '__name__', func), val.shape, size,
                                     ', or a 2x2 matrix (one per bond, shape ({}, 2, 2))'.format(size)
                                     if spin else ''))


def no_value_functions(model, method):
    '''
    Check that *model* has no value functions (callable hoppings or onsite
    energies), which *method* cannot represent.

    Raises
    ------
    ValueError
        method does not support value functions.
    '''
    if getattr(model, '_hop_values', None) or getattr(model, '_onsite_values', None):
        raise ValueError('\n\n{} does not support value functions (callable hoppings or '
                                 'onsite energies): use plain numbers.\n'.format(method))


def is_callable(var, var_name):
    '''
    Check if parameter *var* is callable.

    Raises
    ------
    TypeError
        Parameter *var* must be callable.
    '''
    if not callable(var):
        raise TypeError('\n\nParameter {} must be callable.\n'.format(var_name))


def larger(var1, var_name1, var2, var_name2):
    '''
    Check if *var1* larger than *val*.

    Raises
    ------
    ValueError
        Parameter *var1* larger than *var2*.
    '''         
    if var1 >= var2:
        raise ValueError('\n\n{} must be larger than {}.\n'
                                    .format(var_name1, var_name2))


def smaller(var1, var_name1, var2, var_name2):
    '''
    Check if *var1* smaller than *var2*.

    Raises
    ------
    ValueError
        Parameter *var1* must be smaller than *var2*.
    '''         
    if var1 >= var2:
        raise ValueError('\n\n{} must be smaller than {}.\n'
                                    .format(var_name1, var_name2))


def string(var, var_name):
    '''
    Check if parameter *var* is a string.

    Raises
    ------
    TypeError
        Parameter *var* must be a string.
    '''
    if var is None:
        return
    if not isinstance(var, str):
        raise TypeError('\n\nParameter {} must be a string.\n'.format(var_name))


def ndarray(var, var_name, length):
    '''
    Check if parameter *var* is a numpy array.

    Raises
    ------
    TypeError
        Parameter *var* must be a numpy ndarray.
    ValueError
        length array must be equal to length.
    '''
    if not isinstance(var, np.ndarray):
        raise TypeError('\n\nParameter {} must be a numpy ndarray.\n'.format(var_name))
    if len(var) != length:
        raise ValueError('\n\nParameter {} must be a numpy ndarray of {}\n'
                                    ''.format(var_name, length))


def ndarray_null(var, var_name):
    '''
    Check if parameter *var* is not a null numpy array.

    Raises
    ------
    ValueError
        Parameter *var* must not be a null numpy ndarray.
    '''
    array_null = np.zeros(len(var))
    if np.allclose(var, array_null):
        raise ValueError('\n\nParameter {} must not be a null numpy ndarray.\n'.format(var_name))


def ndarray_empty(var, var_name):
    '''
    Check if parameter *var* is not an empty numpy array.

    Raises
    ------
    ValueError
        Parameter *var* must not be an emptynumpy ndarray.
    '''
    if var.size == 0:
        raise ValueError('\n\nParameter {} must not be an empty numpy ndarray.\n'.format(var_name))


def list_tuple_2elem(var, var_name):
    '''
    Check if parameter *var* is a list/tuple with 2 elements.

    Raises
    ------
    TypeError
        Parameter *var* must be a list/tuple.
    ValueError
        Parameter *var* must contain 2 elements.
    '''
    if var is None:
        return
    if not isinstance(var, (list, tuple)):
        raise TypeError('\n\nParameter {} must be a list/tuple.\n'.format(var_name))
    if len(var) != 2:
        raise ValueError('\n\nParameter {} must be a list/tuple of length two.\n'.format(var_name))


def tuple_2elem(var, var_name):
    '''
    Check if parameter *var* is a tuple with 2 elements.

    Raises
    ------
    TypeError
        Parameter *var* must be a tuple.
    ValueError
        Parameter *var* must contain 2 elements.
    '''
    if var is None:
        return
    if not isinstance(var, tuple):
        raise TypeError('\n\nParameter {} must be a tuple.\n'.format(var_name))
    if len(var) != 2:
        raise ValueError('\n\nParameter {} must be a list/tuple of length two.\n'.format(var_name))


###############################
# LATTICE EXCEPTION HANDLING
###############################


def lat(lat):
    '''
    Check if parameter is an instance of the *lattice*.

    Raises
    ------
    TypeError
        Parameter must be an instance of the class lattice.
    '''
    names = inspect.getmro(lat.__class__)
    if str(names).find('lattice') == -1:
        raise TypeError('\n\nParameter must be an instance of the class lattice.\n')


def unit_cell(unit_cell):
    '''
    Check parameter *unit_cell*.

    Raises
    ------
    TypeError
        Parameter unit_cell must be a list.
    KeyError
        Dictionaries must contain the key "tag".
    KeyError
        Dictionaries must contain the key "r0".
    TypeError
        Key "tag" must contain a string.
    ValueError
        Key "tag" must be a string of 1 to TAG_LEN characters.
    ValueError
        Key "r0" must contain be a list.
    TypeError
        Key "r0" must contain be a tuple.
    ValueError
        Key "r0" must contain a tuple of length two.
    ValueError
        Key "r0" must contain a tuple of two real numbers.
    '''
    if not isinstance(unit_cell, list):
        raise TypeError('\n\nParameter unit_cell must be a list.\n')
    for dic in unit_cell:
        if 'tag' not in dic:
            raise KeyError('\n\nDictionaries must contain the key "tag".\n')
        if 'r0' not in dic:
            raise KeyError('\n\nDictionaries must contain the key "r0".\n')
        if not isinstance(dic['tag'], str):
            raise TypeError('\n\nKey "tag" must contain a string.\n')
        if not 1 <= len(dic['tag']) <= TAG_LEN:
            raise ValueError('\n\nKey "tag" must be a string of 1 to {} characters.\n'.format(TAG_LEN))
        if not isinstance(dic['r0'], tuple):
            raise TypeError('\n\nKey "r0" must be a tuple.\n')
        if len(dic['r0']) not in (2, 3):
            raise ValueError('\n\nKey "r0" must contain a tuple of length two (or three, '
                                      'for a lattice in 3D space).\n')
        for c in dic['r0']:
            if not isinstance(c, (int, float)):
                raise ValueError('\n\nKey "r0" must contain a tuple of real numbers.\n')
    if len({len(dic['r0']) for dic in unit_cell}) > 1:
        raise ValueError('\n\nAll "r0" must have the same length.\n')

    
def prim_vec(prim_vec):
    '''
    Check parameter *prim_vec*.

    Raises
    ------
    TypeError
        Parameter prim_vec must be a list.
    ValueError
        Parameter prim_vec must be a list
        of length 1 for 1D lattices or length 2 fro 2D lattices.
    TypeError
        List elements must be tuples.
    ValueError
        List elements must be 1 or 2 tuples.
    ValueError
        Tuples must be of length 2.
    ValueError
        Tuples must containt real numbers.
    ValueError
        Norm of coor should be larger than 0.1.
    '''
    if not isinstance(prim_vec, list):
        raise TypeError('\n\nParameter prim_vec must be a list.\n')
    if len(prim_vec) not in (1, 2, 3):
        raise ValueError('\n\nParameter prim_vec must be a list of length 1 '
                                  'for 1D lattices, 2 for 2D lattices, or 3 for 3D lattices.\n')
    for coor in prim_vec:
        if not isinstance(coor, tuple):
            raise TypeError('\n\nParameter prim_vec must contain tuples.\n')
        if len(coor) not in (2, 3):
            raise ValueError('\n\nParameter prim_vec must contain tuples of length 2 '
                                      '(or 3, for a lattice in 3D space).\n')
        if not all(isinstance(c, (int, float)) for c in coor):
            raise ValueError('\n\nParameter prim_vec must contain tuples of '
                                      'real numbers.\n')
        if sum(c ** 2 for c in coor) < 0.1 ** 2:
            raise ValueError('\n\nEach primitive vector must have a norm larger '
                                      'than 0.1.\n')
    if len({len(coor) for coor in prim_vec}) > 1:
        raise ValueError('\n\nAll primitive vectors must have the same length.\n')
    if len(prim_vec) > len(prim_vec[0]):
        raise ValueError('\n\nA lattice cannot have more primitive vectors than '
                                  'space dimensions (use 3-tuples for a 3D lattice).\n')


def has_periods(prim_vec):
    '''
    Check that a lattice has primitive vectors.

    Raises
    ------
    ValueError
        The lattice has no primitive vectors.
    '''
    if len(prim_vec) == 0:
        raise ValueError('\n\nThe lattice has no primitive vectors: it is a flake of '
                                    'Lattice.from_points (give it a box).\n')


def points(points):
    '''
    Check positions, and return them as a real array of shape (n, 2) or (n, 3).

    Raises
    ------
    ValueError
        Parameter points must be a finite array of shape (n, 2) or (n, 3), n > 0.
    '''
    pos = np.asarray(points, dtype='f8')
    if pos.ndim != 2 or pos.shape[1] not in (2, 3) or len(pos) == 0 or not np.isfinite(pos).all():
        raise ValueError('\n\nParameter points must be a finite array of shape (n, 2) or (n, 3), '
                                    'with n > 0.\n')
    return pos


def point_tags(tags, sites):
    '''
    Check that there is one tag per point.

    Raises
    ------
    ValueError
        Parameter tags must be a string or contain one tag per point.
    '''
    if len(tags) != sites:
        raise ValueError('\n\nParameter tags must be a string or contain one tag per point.\n')


def bond_range(r_min, cutoff, period):
    '''
    Check a range of bond lengths, on a torus of shortest period *period*
    (infinite with open boundaries).

    Raises
    ------
    TypeError
        Parameters r_min and cutoff must be real numbers.
    ValueError
        Parameters must satisfy 0 <= r_min <= cutoff.
    ValueError
        cutoff must be shorter than half the shortest period of the torus.
    '''
    positive_real(cutoff, 'cutoff')
    real_number(r_min, 'r_min')
    if not 0 <= r_min <= cutoff:
        raise ValueError('\n\nParameters must satisfy 0 <= r_min <= cutoff.\n')
    if 2 * (cutoff + ATOL) >= period:
        raise ValueError('\n\nThe torus is too small for this cutoff: bonds of length {:.3f} '
                                    'reach half-way around it (shortest period {:.3f}).\n'.format(cutoff, period))


def bonds_found(n):
    '''
    Check that a range of bond lengths contains bonds.

    Raises
    ------
    ValueError
        No bond in this range of lengths.
    '''
    if n == 0:
        raise ValueError('\n\nNo bond in this range of lengths.\n')


def bond_function(t, t_rev, n):
    '''
    Check the values of a hopping function on *n* bond vectors, and on the
    opposite vectors.

    Raises
    ------
    ValueError
        The function must return one number per bond vector.
    ValueError
        The function must satisfy t(-d) = conj(t(d)).
    '''
    if t.shape != (n,) or t_rev.shape != (n,):
        raise ValueError('\n\nThe hopping function must return one number per bond vector '
                                    '(an array of shape ({},)).\n'.format(n))
    if not np.allclose(t_rev, t.conj()):
        raise ValueError('\n\nThe hopping function must satisfy t(-d) = conj(t(d)) '
                                    '(a Hermitian Hamiltonian).\n')


def random_points(size, n, d_min):
    '''
    Check parameters of *lattices.random_points*.

    Raises
    ------
    TypeError
        Parameters must be a tuple of numbers, an integer and a number.
    ValueError
        size must be a tuple of 2 or 3 positive numbers, n positive and
        d_min nonnegative.
    '''
    if not isinstance(size, tuple):
        raise TypeError('\n\nParameter size must be a tuple.\n')
    if len(size) not in (2, 3):
        raise ValueError('\n\nParameter size must contain 2 or 3 lengths.\n')
    for length in size:
        positive_real(length, 'size')
    positive_int(n, 'n')
    real_number(d_min, 'd_min')
    if d_min < 0:
        raise ValueError('\n\nParameter d_min must be nonnegative.\n')


def points_placed(placed, n):
    '''
    Check that all the random points have been placed.

    Raises
    ------
    ValueError
        d_min is too large for this density.
    '''
    if placed < n:
        raise ValueError('\n\nOnly {} of the {} points fit at random at this minimum distance: '
                                    'reduce d_min or n.\n'.format(placed, n))


def independent(prim_vec):
    '''
    Check that the primitive vectors are linearly independent (needed for
    the reciprocal lattice).

    Raises
    ------
    ValueError
        The primitive vectors must be linearly independent.
    '''
    has_periods(prim_vec)
    if np.linalg.matrix_rank(np.array(prim_vec, dtype='f8'), tol=1e-8) != len(prim_vec):
        raise ValueError('\n\nThe primitive vectors must be linearly independent.\n')


def space_dim(unit_cell, prim_vec):
    '''
    Check that the unit cell positions and the primitive vectors live in the
    same space (2D or 3D).

    Raises
    ------
    ValueError
        "r0" and prim_vec tuples must have the same length.
    '''
    if unit_cell and len(unit_cell[0]['r0']) != len(prim_vec[0]):
        raise ValueError('\n\nThe "r0" positions and the primitive vectors must have '
                                  'the same number of components.\n')


def get_lattice(prim_vec, n1, n2, n3=1):
    '''
    Check method *get_lattice*.

    Raises
    ------
    TypeError
        Parameters n1, n2, n3 must be integers.
    ValueError
        Parameters n1, n2, n3 must be positive integers.
    ValueError
        n2 (n3) must be 1 with fewer than 2 (3) primitive vectors.
    '''
    positive_int(n1, 'n1')
    positive_int(n2, 'n2')
    positive_int(n3, 'n3')
    has_periods(prim_vec)
    if len(prim_vec) == 1 and n2 > 1:
        raise ValueError('\n\nParameter n2 should be equal to 1\n'
                                    'if one primitive vector is given\n')
    if len(prim_vec) < 3 and n3 > 1:
        raise ValueError('\n\nParameter n3 should be equal to 1\n'
                                    'if fewer than three primitive vectors are given\n')


def coor(coor, dtype=None):
    '''
    Check if *coor* is a structured array with
    dtype=[('x', 'f8'), ('y', 'f8'), ('tag', 'U8')], or, for a lattice in 3D
    space, dtype=[('x', 'f8'), ('y', 'f8'), ('z', 'f8'), ('tag', 'U8')]. A
    narrower tag field ('U1' to 'U8') is accepted too. If *dtype* is given,
    *coor* must have its position fields.
    '''
    tags = ['U{}'.format(n) for n in range(1, TAG_LEN + 1)]
    positions = [[('x', 'f8'), ('y', 'f8')], [('x', 'f8'), ('y', 'f8'), ('z', 'f8')]]
    if dtype is not None:
        positions = [[f for f in np.dtype(dtype).descr if f[0] != 'tag']]
    dtypes = [np.dtype(f + [('tag', t)]) for f in positions for t in tags]
    if coor.dtype not in dtypes:
        raise TypeError('\n\nParameter coor dtype must be\n'
                                  'dtype=[("x", "f8"), ("y", "f8"), ("tag", "U8")]\n'
                                  '(with a ("z", "f8") field after "y" for a lattice in 3D space;\n'
                                  'a tag field from "U1" to "U8").\n')


def coor_1d(coor):
    '''
    Check if *coor* is 1d (coor['y'] = cst).

    Raises
    ------
    ValueError
        *coor* must be 1d( coor['y'] = cst)..
    '''
    if not np.allclose(coor['y'][0], coor['y']):
        raise ValueError('\n\ncoor["y"] must be constant.\n')


def remove_sites(index, sites):
    '''
    Check method *remove_sites*.

    Raises
    ------
    TypeError
        Parameter index must be a list.
    ValueError
        Parameter index must be a list of integers.
    ValueError
        Indices must be between 0 and sites -1.
        of integers between 0 and sites
    '''
    if not isinstance(index, list):
        raise TypeError('\n\nParameter index must be a list.\n')
    if not all(isinstance(i, int) for i in index):
        raise ValueError('\n\nParameter index must be a list of integers.\n')
    if not all(-1 < i < sites for i in index):
        raise ValueError('\n\nElements of index must be between 0 and sites - 1.\n')


def shift(shift):
    '''
    Check *shift_x* and *shift_y*.

    Raises
    ------
    TypeError
        Parameter delta must be a real number.
    '''
    if not isinstance(shift, (int, float)):
        raise TypeError('\n\nParameter shift must be a real number.\n')


def boundary_line(cx, cy, co):
    '''
    Check *boundary_line*.

    Raises
    ------
    TypeError
        Parameter cx must be a real number.
    TypeError
        Parameter cy must be a real number.
    TypeError
        Parameter co must be a real number.
    '''
    if not isinstance(cx, (int, float)):
        raise TypeError('\n\nParameter cx must be a real number.\n')
    if not isinstance(cy, (int, float)):
        raise TypeError('\n\nParameter cy must be a real number.\n')
    if not isinstance(co, (int, float)):
        raise TypeError('\n\nParameter co must be a real number.\n')


def space_3d(space_dim):
    '''
    Check that the lattice lives in 3D space.

    Raises
    ------
    ValueError
        This method requires a lattice in 3D space.
    '''
    if space_dim != 3:
        raise ValueError('\n\nThis method requires a lattice in 3D space '
                                    '(unit_cell and prim_vec given as 3-tuples).\n')


def sites(sites):
    '''
    Check if *get_lattice* has been called (*coor* not empty).

    Raises
    ------
    RuntimeError
        Run method lat.get_lattice first.
    '''
    if sites == 0:
        raise RuntimeError('\n\nRun method lat.get_lattice first.\n')


####################################
# CLASS SYSTEM EXCEPTION HANDLING
####################################


def sys(sys):
    '''
    Check if parameter is an instance of the *system*.

    Raises
    ------
    TypeError
        Parameter must be an instance of the class system.
    '''
    names = inspect.getmro(sys.__class__)
    if str(names).find('system') == -1:
        raise TypeError('\n\nParameter must be an instance of the class system.\n')


def print_hopping(n, nmax):
    '''
    Check method *print_vec_hopping*.

    Raises
    ------
    TypeError
        Parameter *nmax* must be an integer.
    ValueError
        Parameter *nmax* must be a positive integer.
        between 1 and n_max-1.
    '''
    if not isinstance(n, int):
        raise TypeError('\n\nParameter n_max must be an integer.\n')
    if n < 1 or n > nmax-1:
        raise ValueError('\n\nParameter n_max must be a positive integer'
                                    'between 1 and n_max-1.\n')


def set_onsite(onsite, tags):
    '''
    Check method *set_onsite*.

    Raises
    ------
    TypeError
        Parameter onsite must be a dictionary.
    ValueError
        Parameter onsite keys must be a tag.
    ValueError
        Parameter onsite values must be
        real and/or complex numbers, or value functions.
    '''
    if not isinstance(onsite, dict):
        raise TypeError('\n\nParameter onsite must be a dictionary.\n')
    for tag, val in onsite.items():
        if tag not in tags:
            raise ValueError('\n\nParameter onsite keys must be a tag.\n')   
        if not isinstance(val, (int, float, complex)) and not callable(val):
            raise ValueError('\n\nParameter onsite values must be\n'\
                                       'real and/or complex numbers, or value functions.\n')


def set_hopping(list_hop, n_max):
    '''
    Check method *set_hopping*.

    Raises
    ------
    TypeError
        Parameter *list_hop* must be a list.
    TypeError
        Parameter *list_hop* must be a list of dictionary.
    KeyError
        "n" and "t" must be dictionary keys.
    KeyError
        "tag" or "ang" must be a key.
    KeyError
        "tag" and "ang" must be keys.
    ValueError
        Dictionaries must be of length 2, 3, or 4.
    ValueError
        "n" must be between 1 and nmax"
    '''
    if not isinstance(list_hop, list):
        raise TypeError('\n\nParameter *list_hop* must be a list.\n')
    for dic in list_hop:
        if not isinstance(dic, dict):
            raise TypeError('\n\nParameter *list_hop* must be a list of dictionary.\n')
        if 'n' not in dic or 't' not in dic:
                raise KeyError('\n\n"n" and "t" must be dictionary keys.\n')
        if not isinstance(dic['n'], int):
            raise TypeError('\n\n"n" value must be an integer.\n')
        if not 0 < dic['n'] <= n_max:
            raise ValueError('\n\n"n" value must be between 1 and {}.\n'.format(n_max))
        if not isinstance(dic['t'], (int, float, complex)) and not callable(dic['t']):
            raise TypeError('\n\n"t" value must be a real or complex number, or a value function.\n')
        if len(dic) == 3:
            if 'tag' not in dic and 'ang' not in dic:
                raise KeyError('\n\n"tag" or "ang" must be a key.\n')
        elif len(dic) == 4:
            if 'tag' not in dic or 'ang' not in dic:
                raise KeyError('\n\n"tag" and "ang" must be keys.\n')
        elif len(dic) > 4:
            raise ValueError('\n\nDictionaries must be of length 2, 3, or 4.\n')
        if 'tag' in dic:
            hop_tag(dic['tag'])
        if 'ang' in dic:
            if not isinstance(dic['ang'], (int, float)):
                raise TypeError('\n\n"ang" value must be a real number.\n')


def hop_tag(tag):
    '''
    Check a bond selector "tag": a string of two one-character tags
    ('ab'), or a tuple or list of two tags (('Mo', 'S')).

    Raises
    ------
    TypeError
        "tag" value must be a string or a pair of strings.
    ValueError
        "tag" value must be a string of length 2 or a pair of tags.
    '''
    if isinstance(tag, (tuple, list)):
        if len(tag) != 2 or not all(isinstance(t, str) for t in tag):
            raise TypeError('\n\n"tag" value must be a string or a pair of strings.\n')
        if not all(1 <= len(t) <= TAG_LEN for t in tag):
            raise ValueError('\n\n"tag" pair must hold tags of 1 to {} characters.\n'.format(TAG_LEN))
    elif not isinstance(tag, str):
        raise TypeError('\n\n"tag" value must be a string.\n')
    elif len(tag) != 2:
        raise ValueError('\n\n"tag" value must be a string of length 2 (two one-character tags),\n'
                                  'or a pair of tags such as ("Mo", "S").\n')


def index(ind, dic):
    '''
    check if *ind* not empy.
    '''
    if np.sum(ind) == 0:
        raise ValueError('\n\nNo hoppings with parameters {}.\n'.format(dic))


def set_hopping_def(hop, hopping_def, sites, var_name='hopping_def', same_site=False):
    '''
    Check methods *set_hopping_def* and *set_hopping_manual*.

    *hop* is not used (kept for backward compatibility). Indices may be
    Python or NumPy integers, values Python or NumPy numbers. If *same_site*
    is True, keys :math:`(i, i)` are accepted.

    Raises
    ------
    TypeError
        Parameter *hopping_def* must be a dictionary
    TypeError
        *hopping_def* keys must be tuples.
    TypeError
        *hopping_def* keys must be tuples of length 2.
    ValueError
        *hopping_def* keys must be tuples of integers.
    ValueError
        *hopping_def* keys must be integers between 0 and sites-1.
    ValueError
        *hopping_def* keys must be different integers between 0 and sites-1.
    TypeError
        *hopping_def* values must be numbers.
    '''
    if not isinstance(hopping_def, dict):
        raise TypeError('\n\nParameter {} must be a dictionary.\n'.format(var_name))
    for key, val in hopping_def.items():
        if not isinstance(key, tuple):
            raise TypeError('\n\n{} keys must be tuples.\n'.format(var_name))
        if len(key) != 2:
            raise TypeError('\n\n{} keys must be tuples of length 2.\n'.format(var_name))
        if not isinstance(key[0], (int, np.integer)) or not isinstance(key[1], (int, np.integer)):
            raise ValueError('\n\n{} keys must be tuples of integers.\n'.format(var_name))
        if key[0] < 0 or key[1] < 0 or key[0] > sites-1 or key[1] > sites-1:
            raise ValueError('\n\n{} keys must be integers between 0 and sites-1.\n'.format(var_name))
        if key[0] == key[1] and not same_site:
            raise ValueError('\n\n{} keys must be different integers between 0 and sites-1.\n'.format(var_name))
        if not isinstance(val, (int, float, complex, np.number)):
            raise TypeError('\n\n{} values must be numbers.\n'.format(var_name))


def set_onsite_def(onsite_def, sites):
    '''
    Check method *set_ons_def*.

    Raises
    ------
    TypeError
        Parameter *onsite_def* must be a dictionary.
    TypeError
        *onsite_def* keys must be integers.
    TypeError
        *onsite_def* values must be numbers.
    ValueError
        *onsite_def* keys must be integers between :math:`[0, sites)`.
    '''
    if not isinstance(onsite_def, dict):
        raise TypeError('\n\nParameter onsite_def must be a dictionary.\n')
    for key, val in onsite_def.items():
        if not isinstance(key, int):
            raise TypeError('\n\nonsite_def keys must be integers.\n')
        if not isinstance(val, (int, float, complex)):
            raise TypeError('\n\nonsite_def values must be numbers.\n')
        if key < 0 or key > sites-1:
            raise ValueError('\n\nonsite_def keys must be integers between 0 and sites-1.\n')


def hop_n1(hop):
    '''
    Check method if self.hop contains nearest neighbours hoppings.

    Raises
    ------
    ValueError
        self.hop must contain nearest neighbours hoppings.
    '''
    if not np.any(hop['n'] == 1):
        raise ValueError('\n\nParameter hop must contain nearest neighbours hoppings.\n')


def empty_onsite(onsite):
    '''
    Check if *onsite* not empty.

    Raises
    ------
    RuntimeError
        Run method set_onsite first.
    '''
    if onsite.size == 0:
        raise RuntimeError('\n\nRun method set_onsite first\n')


def empty_hop(hop):
    '''
    Check if *hop* not empty.

    Raises
    ------
    RuntimeError
        Run method set_hopping first.
    '''
    if hop.size == 0:
        raise RuntimeError('\n\nRun method set_hopping first\n')


def hop_sites(hop, sites):
    '''
    Check if *hop* indices are smaller than *sites*.

    Raises
    ------
    ValueError
        Run method sys.clear_hopping and redefine the hoppings.
    '''
    ind_max = max(np.max(hop[f]) for f in ('i', 'j') if f in hop.dtype.names)
    if ind_max >= sites:
        raise ValueError('\n\nThe hoppings refer to sites that no longer exist.\n'
                                    'Run method system.clear_hopping '
                                    'and redefine the hoppings.\n')


def empty_coor(coor):
    '''
    Check if *coor* not empty.

    Raises
    ------
    RuntimeError
        Run method lattice.get_lattice first.
    '''
    if coor.size == 0:
        raise RuntimeError('\n\nRun method lattice.get_lattice first.\n')


def empty_coor_hop(coor_hop):
    '''
    Check if *coor_hop* not empty.

    Raises
    ------
    RuntimeError
        Run method system.get_coor_hop first.
    '''
    if coor_hop.size == 0:
        raise RuntimeError('\n\nRun method system.get_coor_hop first.\n')


def empty_ham(ham):
    '''
    Check if Hamiltonian not empty.

    Raises
    ------
    RuntimeError
        Run method system.get_ham first.
    '''
    if not ham.nnz:
        raise RuntimeError('\n\nRun method system.get_ham first.\n')


def empty_en(en):
    '''
    Check if *en* not empty.

    Raises
    ------
    RuntimeError
        Run method get_ham first.
    '''
    if en.size == 0:
        raise RuntimeError('\n\nRun method get_eig first\n')


def empty_pola(pola):
    '''
    Check if *pola* not empty.

    Raises
    ------
    RuntimeError
        Run method get_eig(eigenvec=True) first.
    '''
    if pola.size == 0:
        raise RuntimeError('\n\nRun method get_eig(eigenvec=True) first\n')


def empty_vn(vn):
    '''
    Check if *vn* not empty.

    Raises
    ------
    RuntimeError
        Run method get_eig(eigenvec=True) first.
    '''
    if vn.size == 0:
        raise RuntimeError('\n\nRun method get_eig(eigenvec=True) first\n')


def empty_ipr(ipr):
    '''
    Check if *ipr* not empty.
    '''
    if ipr.size == 0:
        raise RuntimeError('\n\nRun method get_ipr first\n')


def empty_ndarray(arr, method):
    '''
    Check if *arr* is a not empty np.ndarray.
    '''
    if arr.size == 0:
        raise RuntimeError('\n\nRun method {} first\n'. format(method))


def tag(tag, tags):
    '''
    Check tag.

    Raises
    ------
    TypeError
        Parameter *tag* must be a string.
    ValueError
        Parameter *tag* is not in tags.
    '''
    if not isinstance(tag, str):
        raise TypeError('\n\nParameter tag must be a string.\n')
    if tag not in tags:
        raise ValueError('\n\nParameter tag is not in tags.\n')


def angle(angle, angles, upper_part):
    '''
    Check angle.

    Raises
    ------
    TypeError
        Parameter *angle* must be

        * a positive number if *upper_part* is True
        * a negative real if *upper_part* is False.
    ValueError
        Parameter *angle* is not in hop['ang'].
    '''
    if upper_part:
        positive_real_zero(angle, 'angle, if upper_part=True,')
    else:
        negative_real(angle, 'angle, if upper_part=False,')
    if not np.sum(np.isclose(angle, angles, atol=ATOL)) and \
            not np.sum(np.isclose(angle, angles - 180, atol=ATOL)):
        raise ValueError('\n\nParameter angle is not in hop["ang"].\n')
    

def lims(lims):
    '''
    Check parameter *lims*.

    Raises
    ------
    TypeError
        Parameter lims must be a list.
    TypeError
        Parameter *lims[0]* must be a real number.
    TypeError
        Parameter *lims[1]* must be a real number.
    ValueError
        *lims* must be a list of length 2.
    ValueError
        *lims[0]* must be smaller than *lims[1]*.
    '''
    if lims is not None:
        list_tuple_2elem(lims, 'lims')
        real_number(lims[0], 'lims[0]')
        real_number(lims[1], 'lims[1]')
        smaller(lims[0], 'lims[0]', lims[1], 'lims[1]')


def lims_positive(lims):
    '''
    Check parameter *lims*.

    Raises
    ------
    TypeError
        Parameter lims must be a list.
    TypeError
        Parameter *lims[0]* must be a positive real number.
    TypeError
        Parameter *lims[1]* must be a positive real number.
    ValueError
        *lims* must be a list of length 2.
    ValueError
        *lims[0]* must be smaller than *lims[1]*.
    '''
    if lims is not None:
        list_tuple_2elem(lims, 'lims')
        positive_real(lims[0], 'lims[0]')
        positive_real(lims[1], 'lims[1]')
        smaller(lims[0], 'lims[0]', lims[1], 'lims[1]')


#################################
# CLASS PLOT EXCEPTION HANDLING
#################################


def fig(fig):
    '''
    Check if fig is an instance of *Figure*.

    Raises
    ------
    TypeError
        fig must be an instance of *Figure*.
    '''
    if not fig.__class__.__name__ == 'Figure':
        raise TypeError('\n\nfig must be an instance of *Figure*.\n')


def ani(ani):
    '''
    Check if ani is an instance of *FuncAnimation*.

    Raises
    ------
    TypeError
        ani must be an instance of *FuncAnimation*.
    '''
    if not ani.__class__.__name__ == 'FuncAnimation':
        raise TypeError('\n\nani must be an instance of *FuncAnimation*.\n')


def file_format(file_format):
    '''
    Check if file_format is a string 'png', 'pdf', 'ps', 'eps', or 'svg'.

    Raises
    ------
    TypeError
        file_format must be a string.
    ValueError
        file_format must be a string given by 'png', 'pdf', 'ps', 'eps', or 'svg'.
    '''
    if not isinstance(file_format, str):
        raise TypeError('\n\nfile_format must be a string.\n')
    if file_format not in ['png', 'pdf', 'ps', 'eps', 'svg']:
        raise ValueError('\n\nfile_format must be a string given by,\n'\
                                   ' "png", "pdf", "ps", "eps", or "svg".\n')


####################################
# PROPAGATION
####################################


def get_pump(hams):
    '''
    Check method *propagation.get_pumping*.

    Raises
    ------
    TypeError
        hams must be a non-empty list.
    RuntimeError
        Run method system.get_ham first.
    '''
    if not isinstance(hams, list) or not hams:
        raise TypeError('\n\nhams must be a non-empty list.\n')
    for ham in hams:
        empty_ham(ham)

def prop_type(prop_type):
    '''
    Check the plotted quantity of the methods of *Propagation*.

    Raises
    ------
    TypeError
        Parameter prop_type must be a string.
    ValueError
        Parameter prop_type must be "real", "imag" or "norm".
    '''
    string(prop_type, 'prop_type')
    if prop_type not in ['real', 'imag', 'norm']:
        raise ValueError('\n\nParameter prop_type must be a string:\n'
                                   '"real", "imag", "norm".\n')


def prop_method(method):
    '''
    Check the method of *Propagation.get_propagation*.

    Raises
    ------
    ValueError
        Parameter method must be "crank-nicolson" or "chebyshev".
    '''
    if method not in ('crank-nicolson', 'chebyshev'):
        raise ValueError('\n\nParameter method must be "crank-nicolson" or "chebyshev".\n')


####################################
# CLASS KSPACE EXCEPTION HANDLING
####################################


def k_vector(vec, var_name, ndim):
    '''
    Check that *vec* is a tuple/list of *ndim* real numbers.

    Raises
    ------
    TypeError
        Parameter *var_name* must be a tuple/list.
    ValueError
        Parameter *var_name* must be of length *ndim*.
    TypeError
        Parameter *var_name* must contain real numbers.
    '''
    if not isinstance(vec, (tuple, list, np.ndarray)):
        raise TypeError('\n\nParameter {} must be a tuple, list, or ndarray.\n'.format(var_name))
    if len(vec) != ndim:
        raise ValueError('\n\nParameter {} must be of length {}.\n'.format(var_name, ndim))
    for val in vec:
        if not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError('\n\nParameter {} must contain real numbers.\n'.format(var_name))


def k_points(k, var_name, ndim):
    '''
    Check that *k* is one k-point (see *k_vector*) or an array of shape
    (nk, *ndim*) of real numbers.

    Raises
    ------
    ValueError
        Parameter *var_name* must be of shape (nk, ndim).
    '''
    if np.ndim(k) != 2:
        k_vector(k, var_name, ndim)
        return
    k = np.asarray(k)
    if k.shape[1] != ndim or not np.issubdtype(k.dtype, np.number) or np.iscomplexobj(k):
        raise ValueError('\n\nParameter {} must be a real array of shape (nk, {}).\n'.format(var_name, ndim))


def ks(ks, ndim):
    '''
    Check the k-points passed to *kspace.get_bands*: a 2D array of shape
    (nk, *ndim*).

    Raises
    ------
    ValueError
        Parameter ks must be of shape (nk, ndim).
    '''
    if ks.ndim != 2 or ks.shape[1] != ndim:
        raise ValueError('\n\nParameter ks must be an array of shape (nk, {}).\n'.format(ndim))


def spin_matrix(t, var_name):
    '''
    Check a spinful "t" or onsite value: either a plain number, or a 2x2
    complex matrix.

    Raises
    ------
    TypeError
        Parameter *var_name* must be a number or a 2x2 matrix.
    '''
    if isinstance(t, (int, float, complex)):
        return
    t = np.asarray(t)
    if t.shape != (2, 2):
        raise TypeError('\n\nParameter {} must be a number or a 2x2 matrix.\n'.format(var_name))


def set_hopping_kspace(list_hop, n_sites, ndim, spin=False, values=False):
    '''
    Check method *kspace.set_hopping*. With *values*, "t" may also be a
    value function (a callable).

    Raises
    ------
    TypeError
        Parameter *list_hop* must be a list of dictionaries.
    KeyError
        "i", "j", "R", and "t" must be dictionary keys.
    ValueError
        "i" and "j" must be site indices between 0 and n_sites-1.
    ValueError
        "R" must be a tuple of *ndim* integers.
    TypeError
        "t" must be a real or complex number (or, if *spin*,
        a 2x2 matrix).
    '''
    if not isinstance(list_hop, list):
        raise TypeError('\n\nParameter list_hop must be a list.\n')
    for dic in list_hop:
        if not isinstance(dic, dict):
            raise TypeError('\n\nParameter list_hop must be a list of dictionaries.\n')
        if not {'i', 'j', 'R', 't'} <= set(dic):
            raise KeyError('\n\n"i", "j", "R", and "t" must be dictionary keys.\n')
        if not isinstance(dic['i'], int) or not isinstance(dic['j'], int):
            raise TypeError('\n\n"i" and "j" must be integers.\n')
        if not (0 <= dic['i'] < n_sites) or not (0 <= dic['j'] < n_sites):
            raise ValueError('\n\n"i" and "j" must be site indices between 0 and {}.\n'.format(n_sites-1))
        if not isinstance(dic['R'], tuple) or len(dic['R']) != ndim:
            raise ValueError('\n\n"R" must be a tuple of {} integers.\n'.format(ndim))
        if not all(isinstance(n, int) for n in dic['R']):
            raise TypeError('\n\n"R" must be a tuple of integers.\n')
        if dic['i'] == dic['j'] and dic['R'] == (0,) * ndim:
            raise ValueError('\n\nUse kspace.set_onsite for i == j and R == 0 '
                                  '(it accepts a 2x2 spin matrix when spin=True).\n')
        if values and callable(dic['t']):
            continue
        if spin:
            spin_matrix(dic['t'], '"t"')
        elif not isinstance(dic['t'], (int, float, complex)):
            raise TypeError('\n\n"t" value must be a real or complex number.\n')


def set_onsite_kspace(dict_onsite, tags, spin=False):
    '''
    Check method *kspace.set_onsite*.

    Raises
    ------
    TypeError
        Parameter *dict_onsite* must be a dictionary.
    ValueError
        keys must be tags.
    TypeError
        values must be real or complex numbers (or, if
        *spin*, a pair of real/complex numbers, or a 2x2 matrix).
    '''
    if not isinstance(dict_onsite, dict):
        raise TypeError('\n\nParameter dict_onsite must be a dictionary.\n')
    for tag, val in dict_onsite.items():
        if tag not in tags:
            raise ValueError('\n\nParameter dict_onsite keys must be a tag.\n')
        if spin and not isinstance(val, (int, float, complex)):
            is_pair = (isinstance(val, (tuple, list)) and len(val) == 2
                            and all(isinstance(v, (int, float, complex)) for v in val))
            is_mat = np.ndim(val) == 2 and np.shape(val) == (2, 2)
            if not (is_pair or is_mat):
                raise TypeError('\n\nParameter dict_onsite values must be a number, or, '
                                           'if spin, a pair of numbers (E_up, E_down) or a '
                                           '2x2 matrix.\n')
        elif not spin and not isinstance(val, (int, float, complex)):
            raise TypeError('\n\nParameter dict_onsite values must be real and/or complex numbers.\n')


def k_path_points(points, ndim):
    '''
    Check parameter *points* used by *kspace.k_path*.

    Raises
    ------
    TypeError
        Parameter points must be a list.
    ValueError
        Parameter points must contain at least two k-points.
    '''
    if not isinstance(points, list):
        raise TypeError('\n\nParameter points must be a list of k-points.\n')
    if len(points) < 2:
        raise ValueError('\n\nParameter points must contain at least two k-points.\n')
    for i, pt in enumerate(points):
        k_vector(pt, 'points[{}]'.format(i), ndim)


####################################
# DENSITY OF STATES
####################################


def dos_kernel(kernel):
    '''
    Check parameter *kernel* used by *dos.density_of_states*.

    Raises
    ------
    TypeError
        Parameter kernel must be a string.
    ValueError
        Parameter kernel must be "gaussian" or "lorentzian".
    '''
    string(kernel, 'kernel')
    if kernel not in ['gaussian', 'lorentzian']:
        raise ValueError('\n\nParameter kernel must be a string:\n'
                                   '"gaussian", "lorentzian".\n')


def kspace_dos_kernel(kernel):
    '''
    Check parameter *kernel* used by *kspace.plot_dos*.

    Raises
    ------
    TypeError
        Parameter kernel must be a string.
    ValueError
        Parameter kernel must be "gaussian", "lorentzian" or "tetrahedron".
    '''
    string(kernel, 'kernel')
    if kernel not in ['gaussian', 'lorentzian', 'tetrahedron']:
        raise ValueError('\n\nParameter kernel must be a string:\n'
                                   '"gaussian", "lorentzian", "tetrahedron".\n')


def mesh_energies(energies):
    '''
    Check parameter *energies* used by *dos.tetrahedron_dos*: a non-empty
    array of bands on a mesh of 1, 2 or 3 dimensions.

    Raises
    ------
    ValueError
        Parameter energies must be of shape (n1, ..., nbands), on a mesh of 1 to 3 dimensions.
    '''
    energies = np.asarray(energies)
    if energies.ndim not in (2, 3, 4) or energies.size == 0:
        raise ValueError('\n\nParameter energies must be a non-empty array of shape '
                                   '(n1, ..., nbands), on a mesh of 1, 2 or 3 dimensions.\n')


def increasing_grid(grid, var_name):
    '''
    Check that *grid* is a 1D real array of at least two increasing values.

    Raises
    ------
    ValueError
        Parameter *var_name* must be a 1D array of at least two increasing real values.
    '''
    grid = np.asarray(grid)
    if grid.ndim != 1 or len(grid) < 2 or np.iscomplexobj(grid) or np.any(np.diff(grid) <= 0):
        raise ValueError('\n\nParameter {} must be a 1D array of at least two increasing '
                                   'real values.\n'.format(var_name))


def nk(nk, ndim):
    '''
    Check parameter *nk* used by *kspace.mesh_bands* / *kspace.berry_curvature*.

    Raises
    ------
    TypeError
        Parameter nk must be an integer or a tuple of integers.
    ValueError
        Parameter nk (or each of its elements) must be a
        positive integer.
    ValueError
        Parameter nk must be a tuple of length *ndim*.
    '''
    if isinstance(nk, int):
        positive_int(nk, 'nk')
        return
    if not isinstance(nk, tuple):
        raise TypeError('\n\nParameter nk must be an integer or a tuple of integers.\n')
    if len(nk) != ndim:
        raise ValueError('\n\nParameter nk must be of length {}.\n'.format(ndim))
    for n in nk:
        positive_int(n, 'nk')


####################################
# TOPOLOGY
####################################


def dim_2(dim):
    '''
    Check that the model is 2D. Berry curvature / Chern number are only
    defined for a 2D Brillouin zone.

    Raises
    ------
    ValueError
        This calculation requires a 2D lattice.
    '''
    if dim != 2:
        raise ValueError('\n\nThis calculation requires a 2D lattice '
                                    '(two primitive vectors).\n')


def dim_min(dim, dmin):
    '''
    Check that the model has at least *dmin* periodic dimensions.

    Raises
    ------
    ValueError
        This calculation requires a lattice with at least dmin primitive vectors.
    '''
    if dim < dmin:
        raise ValueError('\n\nThis calculation requires a lattice with at least {} '
                                    'primitive vectors.\n'.format(dmin))


def plane(plane, dim):
    '''
    Check parameter *plane* of *kspace.berry_curvature*: two distinct
    reciprocal-vector indices below *dim*.

    Raises
    ------
    TypeError
        Parameter plane must be a tuple of two integers.
    ValueError
        Parameter plane must contain two distinct indices below dim.
    '''
    if not isinstance(plane, tuple) or len(plane) != 2 or \
            not all(isinstance(p, int) for p in plane):
        raise TypeError('\n\nParameter plane must be a tuple of two integers.\n')
    if plane[0] == plane[1] or not all(0 <= p < dim for p in plane):
        raise ValueError('\n\nParameter plane must contain two distinct indices '
                                    'between 0 and {}.\n'.format(dim - 1))


def direction(direction, dim=2):
    '''
    Check parameter *direction* used by *kspace.ribbon* (and the Wilson-loop
    methods): a primitive-vector index below *dim*.

    Raises
    ------
    TypeError
        Parameter direction must be an integer.
    ValueError
        Parameter direction must be between 0 and dim-1.
    '''
    if not isinstance(direction, int):
        raise TypeError('\n\nParameter direction must be an integer.\n')
    if not 0 <= direction < dim:
        raise ValueError('\n\nParameter direction must be between 0 and {}.\n'.format(dim - 1))


def band_indices(bands, norb):
    '''
    Check parameter *bands* used by *kspace.berry_curvature*.

    Raises
    ------
    TypeError
        Parameter bands must be a non-empty list of integers.
    ValueError
        Parameter bands must be a list of distinct band
        indices between 0 and norb-1.
    '''
    if not isinstance(bands, list) or not bands:
        raise TypeError('\n\nParameter bands must be a non-empty list of integers.\n')
    if not all(isinstance(b, int) for b in bands):
        raise TypeError('\n\nParameter bands must be a non-empty list of integers.\n')
    if len(set(bands)) != len(bands):
        raise ValueError('\n\nParameter bands must be a list of distinct band indices.\n')
    if not all(0 <= b < norb for b in bands):
        raise ValueError('\n\nParameter bands must be integers between 0 and {}.\n'.format(norb-1))


####################################
# BERRY PHASES, Z2, SYMMETRIES
####################################


def k_perp(k_perp, n):
    '''
    Check parameter *k_perp* of the Wilson-loop methods: a tuple of *n* real
    numbers (fractional coordinates along the other reciprocal vectors).

    Raises
    ------
    ValueError
        Parameter k_perp must contain n real numbers.
    '''
    if len(k_perp) != n or not all(isinstance(f, (int, float)) for f in k_perp):
        raise ValueError('\n\nParameter k_perp must contain {} real number(s).\n'.format(n))


def flow(flow, direction, dim):
    '''
    Check parameter *flow* of *kspace.wannier_flow*.

    Raises
    ------
    TypeError
        Parameter flow must be an integer.
    ValueError
        Parameter flow must be a direction other than *direction*.
    '''
    if not isinstance(flow, int):
        raise TypeError('\n\nParameter flow must be an integer.\n')
    if flow == direction or not 0 <= flow < dim:
        raise ValueError('\n\nParameter flow must be a direction between 0 and {}, '
                                    'other than direction.\n'.format(dim - 1))


def even_bands(bands):
    '''
    Check that *bands* is a list of an even number of band indices (Kramers pairs).

    Raises
    ------
    TypeError
        Parameter bands must be a list.
    ValueError
        Parameter bands must contain an even number of bands.
    '''
    if not isinstance(bands, list):
        raise TypeError('\n\nParameter bands must be a list of band indices.\n')
    if len(bands) % 2:
        raise ValueError('\n\nParameter bands must contain an even number of bands '
                                    '(Kramers pairs).\n')


def operator(mat, norb):
    '''
    Check a symmetry operator: a (norb, norb) matrix.

    Raises
    ------
    ValueError
        The operator must be a (norb, norb) matrix.
    '''
    if mat.shape != (norb, norb):
        raise ValueError('\n\nThe operator must be a ({0}, {0}) matrix.\n'.format(norb))


def parities(xi, tol=1e-6):
    '''
    Check that inversion eigenvalues are +-1.

    Raises
    ------
    ValueError
        The bands are not an inversion-invariant subspace.
    '''
    if not np.allclose(np.abs(xi.real), 1., atol=tol) or not np.allclose(xi.imag, 0., atol=tol):
        raise ValueError('\n\nThe parity eigenvalues are not +-1: the operator is not '
                                    'an inversion symmetry of these bands (or the bands are '
                                    'degenerate with the others at a TRIM).\n')
    if np.sum(xi.real < 0) % 2:
        raise ValueError('\n\nOdd number of negative parities: the bands are not '
                                    'Kramers pairs.\n')


def k_map(k_map):
    '''
    Check parameter *k_map* of *kspace.symmetry_error*.

    Raises
    ------
    ValueError
        Parameter k_map must be 'minus' or 'identity'.
    '''
    if k_map not in ('minus', 'identity'):
        raise ValueError('\n\nParameter k_map must be "minus" or "identity".\n')


def is_symmetry(err, tol):
    '''
    Check that a symmetry error is below *tol*.

    Raises
    ------
    ValueError
        The operator is not a symmetry of the model.
    '''
    if err > tol:
        raise ValueError('\n\nThe operator is not a symmetry of the model '
                                    '(deviation {:.3g}).\n'.format(err))


def symmetry_algebra(u, v, tol):
    '''
    Check that two symmetry operators of the same kind agree up to a phase
    (in *kspace.KSpace.non_hermitian_class*, *v* is a product of others).

    Raises
    ------
    ValueError
        The symmetry operators leave a unitary symmetry: block-diagonalize it first.
    '''
    phase = np.trace(u.conj().T @ v) / np.trace(u.conj().T @ u)
    if not np.allclose(v, phase * u, atol=tol):
        raise ValueError('\n\nThe symmetry operators leave a unitary symmetry (two products of '
                                    'the same kind differ by more than a phase): block-diagonalize '
                                    'the Hamiltonian first.\n')


def square(sq, tol):
    '''
    Check that the square of an antiunitary operator is +-1.

    Raises
    ------
    ValueError
        The square of the operator must be +1 or -1.
    '''
    if not np.allclose(sq, sq[0, 0] * np.eye(len(sq)), atol=tol) or \
            not np.isclose(abs(sq[0, 0]), 1., atol=tol):
        raise ValueError('\n\nThe square of the antiunitary operator must be +1 or -1.\n')


def hermitian(ham):
    '''
    Check that a (sparse) Hamiltonian is Hermitian.

    Raises
    ------
    ValueError
        This calculation requires a Hermitian Hamiltonian.
    '''
    if (abs(ham - ham.conj().T) > 1e-12).nnz:
        raise ValueError('\n\nThis calculation requires a Hermitian Hamiltonian.\n')


def planar_cell(prim_vec):
    '''
    Check that the lattice has two in-plane primitive vectors (a unit-cell area).

    Raises
    ------
    ValueError
        Give the area per site explicitly.
    '''
    if len(prim_vec) != 2 or len(prim_vec[0]) != 2:
        raise ValueError('\n\nThe unit-cell area needs two in-plane primitive vectors: '
                                    'give the area per site explicitly.\n')


def integer(var, var_name):
    '''
    Check if *var* is an integer.

    Raises
    ------
    TypeError
        Parameter *var* must be an integer.
    '''
    if not isinstance(var, int):
        raise TypeError('\n\nParameter {} must be an integer.\n'.format(var_name))


def dim_exact(dim, d):
    '''
    Check that the model has exactly *d* periodic dimensions.

    Raises
    ------
    ValueError
        This calculation requires a lattice with d primitive vectors.
    '''
    if dim != d:
        raise ValueError('\n\nThis calculation requires a lattice with {} primitive '
                                    'vector(s).\n'.format(d))


def nonzero_number(var, var_name):
    '''
    Check if *var* is a nonzero number.

    Raises
    ------
    TypeError
        Parameter *var* must be a number.
    ValueError
        Parameter *var* must be nonzero.
    '''
    number(var, var_name)
    if var == 0:
        raise ValueError('\n\nParameter {} must be nonzero.\n'.format(var_name))


def gbz_roots(n_roots, p):
    '''
    Check that det[H(beta) - E] has roots on both sides of the GBZ.

    Raises
    ------
    ValueError
        The model has no hoppings in both directions.
    '''
    if p < 1 or n_roots <= p:
        raise ValueError('\n\nThe generalized Brillouin zone needs hoppings in both '
                                    'directions along the chain.\n')


####################################
# EXCEPTIONAL POINTS
####################################


def ham_model(model, cls):
    '''
    Check the model of *tbkit.exceptional*: a 2D **KSpace** instance, or a
    callable of a point of a 2D parameter plane.

    Raises
    ------
    TypeError
        Parameter model must be a KSpace instance or a callable.
    ValueError
        A KSpace model must have two primitive vectors.
    '''
    if isinstance(model, cls):
        if model.dim != 2:
            raise ValueError('\n\nParameter model must be a KSpace with two primitive '
                                        'vectors (a 2D Brillouin zone).\n')
    elif not callable(model):
        raise TypeError('\n\nParameter model must be a KSpace instance, or a callable '
                                  'returning a square matrix.\n')


def ham_matrix(ham):
    '''
    Check the matrix returned by the callable model of *tbkit.exceptional*:
    square and finite.

    Raises
    ------
    ValueError
        The model must return a finite square matrix.
    '''
    if ham.ndim != 2 or ham.shape[0] != ham.shape[1] or not np.all(np.isfinite(ham)):
        raise ValueError('\n\nThe model must return a finite square matrix.\n')


def loop(loop):
    '''
    Check a closed loop of *tbkit.exceptional*: a callable of s in [0, 1]
    returning a point of the plane, or the vertices of a polygon.

    Raises
    ------
    TypeError
        Parameter loop must be a callable or an array of vertices.
    ValueError
        A polygon needs at least 3 vertices with 2 real coordinates.
    '''
    if callable(loop):
        return
    try:
        arr = np.asarray(loop, dtype='f8')
    except (TypeError, ValueError):
        arr = np.zeros(())
    if arr.ndim == 0:
        raise TypeError('\n\nParameter loop must be a callable of s in [0, 1], or an '
                                  'array of polygon vertices.\n')
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
        raise ValueError('\n\nParameter loop must hold at least 3 vertices of 2 real '
                                    'coordinates, shape (m, 2).\n')


def loop_point(point):
    '''
    Check a point returned by a loop callable: 2 finite real numbers.

    Raises
    ------
    ValueError
        The loop must return points of 2 real coordinates.
    '''
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError('\n\nParameter loop must return points of 2 finite real '
                                    'coordinates.\n')


def closed_loop(ham_start, ham_end):
    '''
    Check that a loop is closed: the Hamiltonian at its end is the one at its start.

    Raises
    ------
    ValueError
        The loop is not closed.
    '''
    scale = max(1., float(np.max(np.abs(ham_start))))
    if np.max(np.abs(ham_end - ham_start)) > 1e-9 * scale:
        raise ValueError('\n\nParameter loop must be closed: H(loop(1)) differs from '
                                    'H(loop(0)).\n')


def band_pair(bands, norb):
    '''
    Check a pair of band labels: two distinct integers between 0 and norb-1.

    Raises
    ------
    TypeError
        Parameter bands must be a pair of integers.
    ValueError
        Parameter bands must be two distinct band indices.
    '''
    if not isinstance(bands, (tuple, list)) or len(bands) != 2 or \
            not all(isinstance(b, int) for b in bands):
        raise TypeError('\n\nParameter bands must be a pair of integers (m, n).\n')
    if bands[0] == bands[1] or not all(0 <= b < norb for b in bands):
        raise ValueError('\n\nParameter bands must be two distinct band indices between 0 '
                                    'and {}.\n'.format(norb - 1))


def band_index(band, norb):
    '''
    Check a band label: an integer between 0 and norb-1.

    Raises
    ------
    TypeError
        Parameter band must be an integer.
    ValueError
        Parameter band must be between 0 and norb-1.
    '''
    integer(band, 'band')
    if not 0 <= band < norb:
        raise ValueError('\n\nParameter band must be between 0 and {}.\n'.format(norb - 1))


def tracking(k):
    '''
    Eigenvalue continuation failed: the path meets a degeneracy.

    Raises
    ------
    ValueError
        Cannot follow the eigenvalues continuously near k.
    '''
    raise ValueError('\n\nCannot follow the eigenvalues continuously near k = {}: the path '
                                'passes through (or too close to) a degeneracy. Move or '
                                'enlarge the loop.\n'.format(np.round(k, 8)))


def winding_path(k):
    '''
    The discriminant vanishes on the path of a winding number.

    Raises
    ------
    ValueError
        The loop passes through a zero of the discriminant.
    '''
    raise ValueError('\n\nThe discriminant vanishes (to numerical precision) on the path, '
                                'near k = {}: the loop passes through a degeneracy. Move the '
                                'loop, or change nk.\n'.format(np.round(k, 8)))


def discriminant_nonzero(scale):
    '''
    Check that the discriminant does not vanish identically.

    Raises
    ------
    ValueError
        The bands are degenerate everywhere.
    '''
    if scale == 0.:
        raise ValueError('\n\nThe discriminant vanishes everywhere: some bands are '
                                    'degenerate over the whole zone.\n')


def gap_kind(gap):
    '''
    Check the kind of line gap: 'real' (Re E) or 'imaginary' (Im E).

    Raises
    ------
    ValueError
        Parameter gap must be "real" or "imaginary".
    '''
    if gap not in ('real', 'imaginary'):
        raise ValueError('\n\nParameter gap must be "real" or "imaginary".\n')


def biorthogonal_kind(kind):
    '''
    Check the kind of Berry connection: 'LR', 'RL', 'RR' or 'LL'.

    Raises
    ------
    ValueError
        Parameter kind must be "LR", "RL", "RR" or "LL".
    '''
    if kind not in ('LR', 'RL', 'RR', 'LL'):
        raise ValueError('\n\nParameter kind must be "LR", "RL", "RR" or "LL".\n')


def line_gap(keys, bands, gap):
    '''
    Check that *bands* are separated from the other bands by a line gap:
    with the bands ordered by *keys* (Re E or Im E, shape (nk, norb)) at
    every k-point, a band inside the group and its neighbour outside it
    never overlap over the whole mesh.

    Raises
    ------
    ValueError
        The bands have no line gap.
    '''
    inside = np.zeros(keys.shape[1], bool)
    inside[bands] = True
    for n in range(keys.shape[1] - 1):
        if inside[n] != inside[n + 1] and np.max(keys[:, n]) >= np.min(keys[:, n + 1]):
            part = 'Re E' if gap == 'real' else 'Im E'
            raise ValueError('\n\nThe bands {} are not separated from the others by a {} line '
                                        'gap: sorted by {}, band {} reaches band {} over the '
                                        'Brillouin zone, so the band labels are not continuous. '
                                        'For a non-Hermitian model, use '
                                        'KSpace.biorthogonal_chern_number with the other kind of '
                                        'gap, or locate the gap-closing exceptional points with '
                                        'tbkit.exceptional.find_exceptional_points.\n'
                                        .format(bands, gap, part, n, n + 1))


def band_continuity(en, bands):
    '''
    Check that a group of bands, labelled at every point of a periodic k
    mesh (*en*, complex, shape (n1, n2, norb)), is continuous: matching the
    eigenvalues of neighbouring points by distance maps the group onto
    itself. A line gap measured on the mesh alone can miss a narrow
    crossing between mesh points; this catches the jump of the labels.

    Raises
    ------
    ValueError
        The band labels jump between neighbouring k-points.
    '''
    from scipy.optimize import linear_sum_assignment
    inside = np.zeros(en.shape[2], bool)
    inside[bands] = True
    for axis in (0, 1):
        nxt = np.roll(en, -1, axis=axis)
        for e_a, e_b in zip(en.reshape(-1, en.shape[2]), nxt.reshape(-1, en.shape[2])):
            _, perm = linear_sum_assignment(np.abs(e_a[:, None] - e_b[None, :]))
            if np.any(inside != inside[perm]):
                raise ValueError('\n\nThe bands {} are not separated from the others over the '
                                            'Brillouin zone: between neighbouring k-points they '
                                            'exchange eigenvalues with the other bands (the line gap '
                                            'closes, e.g. at exceptional points, or nk is too small). '
                                            'For a non-Hermitian model, try '
                                            'KSpace.biorthogonal_chern_number with the other kind of '
                                            'gap, or tbkit.exceptional.find_exceptional_points.\n'
                                            .format(bands))


def no_overlap(overlap):
    '''
    Check that no overlap matrix is set (non-orthogonal bases are not
    supported by the biorthogonal tools).

    Raises
    ------
    ValueError
        Not available with an overlap matrix.
    '''
    if overlap:
        raise ValueError('\n\nThis method does not support an overlap matrix (set_overlap).\n')


def weights(weights, n):
    '''
    Check the weights of *occupation.fermi_level*: *n* positive numbers.

    Raises
    ------
    ValueError
        Parameter weights must contain n positive numbers.
    '''
    if len(weights) != n or np.any(weights <= 0):
        raise ValueError('\n\nParameter weights must contain {} positive numbers.\n'.format(n))


def electrons(n_electrons, capacity):
    '''
    Check a number of electrons: between 0 and the total weight of the levels.

    Raises
    ------
    TypeError
        Parameter n_electrons must be a real number.
    ValueError
        Parameter n_electrons must be between 0 and capacity.
    '''
    positive_real_zero(n_electrons, 'n_electrons')
    if n_electrons > capacity * (1 + 1e-12):
        raise ValueError('\n\nParameter n_electrons must be between 0 and {:g} '
                                    '(the number of states).\n'.format(capacity))


def n_eig(n_eig, sites):
    '''
    Check the number of eigenpairs of *system.get_eig_sparse*.

    Raises
    ------
    TypeError
        Parameter n_eig must be an integer.
    ValueError
        Parameter n_eig must be between 1 and sites-2.
    '''
    positive_int(n_eig, 'n_eig')
    if n_eig > sites - 2:
        raise ValueError('\n\nParameter n_eig must be between 1 and {} (use get_eig for '
                                    'the full spectrum).\n'.format(sites - 2))


def slice_count(found, expected, lo, hi):
    '''
    Check that a shift-invert slice of *System.get_eig_window* found as
    many independent eigenvectors as its inertia count.

    Raises
    ------
    RuntimeError
        The sparse solver missed eigenvalues of a slice.
    '''
    if found != expected:
        raise RuntimeError('\n\nThe sparse solver found {} independent eigenvectors in [{:.6g}, {:.6g}) '
                                      'instead of {} (Sylvester inertia): use get_eig.\n'.format(found, lo, hi, expected))


def region_edges(total):
    '''
    Check that the winding number of *System.get_eig_region* could be computed
    (None otherwise), and return it.

    Raises
    ------
    RuntimeError
        Eigenvalues lie on the edges of the rectangle.
    '''
    if total is None:
        raise RuntimeError('\n\nEigenvalues lie on the edges of the rectangle, which cannot be counted: '
                                      'move re_window or im_window.\n')
    return total


def region_count(found, expected):
    '''
    Check that *System.get_eig_region* found as many eigenvalues as the winding
    of the determinant around the rectangle.

    Raises
    ------
    RuntimeError
        The sparse solver missed eigenvalues.
    '''
    if found != expected:
        raise RuntimeError('\n\nThe sparse solver found {} eigenvalues in the rectangle instead of {} (winding of '
                                      'the determinant): change n_slice, or use get_eig.\n'.format(found, expected))


####################################
# TRANSPORT
####################################


def square_matrix(mat, var_name):
    '''
    Check that *mat* is a square 2D array.

    Raises
    ------
    ValueError
        Parameter must be a square matrix.
    '''
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError('\n\nParameter {} must be a square matrix.\n'.format(var_name))


def lead(h0, v):
    '''
    Check a lead: square cell Hamiltonian *h0* and coupling *v* of the same shape.

    Raises
    ------
    ValueError
        h0 and v must be square matrices of the same shape.
    '''
    square_matrix(h0, 'h0')
    if v.shape != h0.shape:
        raise ValueError('\n\nParameters h0 and v must be square matrices of the same shape.\n')


def converged(flag, name):
    '''
    Check that an iteration converged.

    Raises
    ------
    RuntimeError
        The iteration did not converge.
    '''
    if not flag:
        raise RuntimeError('\n\n{} did not converge: increase max_iter.\n'.format(name))


def lead_direction(direction):
    '''
    Check the direction of a lead: +1 or -1.

    Raises
    ------
    ValueError
        Parameter direction must be +1 or -1.
    '''
    if direction not in (1, -1):
        raise ValueError('\n\nParameter direction must be +1 or -1.\n')


def surface_side(side):
    '''
    Check parameter *side* of *KSpace.surface_spectral_function*: +1 or -1.

    Raises
    ------
    ValueError
        Parameter side must be +1 or -1.
    '''
    if isinstance(side, bool) or side not in (1, -1):
        raise ValueError('\n\nParameter side must be +1 or -1.\n')


def nearest_cells(n):
    '''
    Check that a lead hopping reaches at most the neighbouring cells.

    Raises
    ------
    ValueError
        Lead hoppings must connect neighbouring cells only.
    '''
    if abs(n) > 1:
        raise ValueError('\n\nA lead from a KSpace model needs hoppings between '
                                    'neighbouring cells only (use a larger unit cell).\n')


def lead_coupling(coupling, sites, m, n_device):
    '''
    Check the coupling of a lead to the device.

    Raises
    ------
    TypeError
        Parameter sites must be a list of integers.
    ValueError
        sites must be distinct device indices, coupling of shape (len(sites), m).
    '''
    if not isinstance(sites, list) or not all(isinstance(s, (int, np.integer)) for s in sites):
        raise TypeError('\n\nParameter sites must be a list of integers.\n')
    if len(set(sites)) != len(sites) or not all(0 <= s < n_device for s in sites):
        raise ValueError('\n\nParameter sites must contain distinct device indices '
                                    'between 0 and {}.\n'.format(n_device - 1))
    if coupling.shape != (len(sites), m):
        raise ValueError('\n\nParameter coupling must be of shape (len(sites), len(h0)) '
                                    '= ({}, {}).\n'.format(len(sites), m))


def lead_device_size(sites, n_device):
    '''
    Check that a System has one site per row of the device Hamiltonian.

    Raises
    ------
    ValueError
        The System must have as many sites as the device Hamiltonian has rows.
    '''
    if sites != n_device:
        raise ValueError('\n\nThe System has {} sites but the device Hamiltonian has {} '
                                    'rows.\n'.format(sites, n_device))


def lead_space_dim(lead_dim, device_dim):
    '''
    Check that a lead and the device have positions of the same dimension.

    Raises
    ------
    ValueError
        The lead and the device must have the same space dimension.
    '''
    if lead_dim != device_dim:
        raise ValueError('\n\nThe lead has {}D positions but the device {}D '
                                    'ones.\n'.format(lead_dim, device_dim))


def lead_overlap(found):
    '''
    Check that some device site lies on the lattice of a lead.

    Raises
    ------
    ValueError
        No device site matches a lead orbital.
    '''
    if not found:
        raise ValueError('\n\nNo device site sits at the position (and tag) of a lead '
                                    'orbital: place the lead unit cell in the coordinates of the device.\n')


def lead_interface(missing):
    '''
    Check that the interface cell of a lead is complete (*missing*: the lead
    orbitals coupled to the next cell but absent from the device).

    Raises
    ------
    ValueError
        The interface between the device and the lead is incomplete.
    '''
    if missing:
        raise ValueError('\n\nThe device lacks lead orbitals {} in its outermost lead cell: '
                                    'extend the device so that it ends with a complete lead '
                                    'cell (or pass extend=True).\n'.format([int(o) for o in missing]))


def lead_extension(inside):
    '''
    Check that the lead sites added to complete an interface stay within the
    device's extent along the lead (*inside* False when they would pass the
    innermost lead cell holding a device site).

    Raises
    ------
    ValueError
        The lead cannot be closed against the device.
    '''
    if not inside:
        raise ValueError('\n\nThe lead sites missing from the device reach past its far end: '
                                    'the lead is not closed off by the device (wider than it, or '
                                    'off its edge).\n')


def lead_index(lead, n_leads):
    '''
    Check a lead index.

    Raises
    ------
    TypeError
        The lead index must be an integer.
    ValueError
        No such lead.
    '''
    if not isinstance(lead, int):
        raise TypeError('\n\nThe lead index must be an integer.\n')
    if not 0 <= lead < n_leads:
        raise ValueError('\n\nNo lead {} ({} lead(s) attached with add_lead).\n'.format(lead, n_leads))


def transport_solver(solver):
    '''
    Check the sparse solver of *Transport* (*Transport.solver*).

    Raises
    ------
    ValueError
        Transport.solver must be "auto", "mumps" or "superlu".
    '''
    if solver not in ('auto', 'mumps', 'superlu'):
        raise ValueError('\n\nTransport.solver must be "auto", "mumps" or "superlu".\n')


def lead_band_edge(flag, energy):
    '''
    Check that the modes of a lead are well defined: the energy is not at a
    band edge, where a propagating mode has zero velocity.

    Raises
    ------
    ValueError
        Energy at a band edge of a lead.
    '''
    if not flag:
        raise ValueError('\n\nEnergy {} is at a band edge of a lead (a mode with zero velocity): '
                         'shift it slightly.\n'.format(energy))


def conservation_law(law, h0, v, tol=1e-10):
    '''
    Check the conservation law of a lead: a Hermitian matrix of the shape
    of *h0* that commutes with *h0* and *v*.

    Raises
    ------
    ValueError
        Wrong shape, not Hermitian, or not conserved by the lead.
    '''
    if law.shape != h0.shape:
        raise ValueError('\n\nParameter conservation_law must have the shape of h0, {}.\n'.format(h0.shape))
    hermitian_operator(law, tol)
    scale = max(1., np.max(np.abs(h0)), np.max(np.abs(v)))
    if max(np.max(np.abs(law @ h0 - h0 @ law)), np.max(np.abs(law @ v - v @ law))) > tol * scale:
        raise ValueError('\n\nThe conservation law must commute with the lead\'s h0 and v.\n')


def lead_block(lead, n_blocks):
    '''
    Check a lead of a scattering matrix: a lead index, or a tuple
    (lead, block) with a block of that lead's conservation law.

    Raises
    ------
    TypeError
        Not an integer or a tuple of two integers.
    ValueError
        No such lead or block.
    '''
    if isinstance(lead, tuple):
        if len(lead) != 2 or not all(isinstance(x, (int, np.integer)) for x in lead):
            raise TypeError('\n\nA lead block must be a tuple (lead, block) of two integers.\n')
        lead_index(int(lead[0]), len(n_blocks))
        if not 0 <= lead[1] < n_blocks[lead[0]]:
            raise ValueError('\n\nLead {} has {} block(s) (its conservation law).\n'.format(
                lead[0], n_blocks[lead[0]]))
    else:
        lead_index(lead, len(n_blocks))



####################################
# KERNEL POLYNOMIAL METHOD
####################################


def kpm_kernel(kernel):
    '''
    Check the KPM kernel name.

    Raises
    ------
    ValueError
        Parameter kernel must be "jackson" or "lorentz".
    '''
    if kernel not in ('jackson', 'lorentz'):
        raise ValueError('\n\nParameter kernel must be "jackson" or "lorentz".\n')


def kpm_grid(eps, var_name='e_grid'):
    '''
    Check that the KPM energies lie inside the (scaled) spectral bounds.

    Raises
    ------
    ValueError
        e_grid must lie inside the spectral bounds.
    '''
    if np.any(np.abs(eps) >= 1.):
        raise ValueError('\n\nParameter {} must lie strictly inside the spectral '
                                    'bounds.\n'.format(var_name))


def kpm_times(times):
    '''
    Check the times of *kpm.time_evolution*: a non-empty, finite and
    non-decreasing array.

    Raises
    ------
    ValueError
        Parameter times must be a non-empty, finite, non-decreasing array.
    '''
    if times.size == 0 or times.ndim != 1 or not np.all(np.isfinite(times)) \
            or np.any(np.diff(times) < 0):
        raise ValueError('\n\nParameter times must be a non-empty, finite, non-decreasing '
                                    '1D array.\n')


def positive_frequencies(omega):
    '''
    Check that photon energies are positive.

    Raises
    ------
    ValueError
        Parameter omega must be positive.
    '''
    if np.any(omega <= 0):
        raise ValueError('\n\nParameter omega must be positive.\n')


def site_index(site, n):
    '''
    Check a site (row) index.

    Raises
    ------
    TypeError
        Parameter site must be an integer.
    ValueError
        Parameter site must be between 0 and n-1.
    '''
    if not isinstance(site, (int, np.integer)):
        raise TypeError('\n\nParameter site must be an integer.\n')
    if not 0 <= site < n:
        raise ValueError('\n\nParameter site must be between 0 and {}.\n'.format(n - 1))


def max_order(list_hop):
    '''
    Largest neighbour order 'n' requested by a (possibly malformed) list of
    hoppings; 1 if there is none (the list is validated afterwards).
    '''
    try:
        orders = [dic['n'] for dic in list_hop if isinstance(dic['n'], int)]
    except (TypeError, KeyError):
        return 1
    return max([n for n in orders if n > 0] + [1])


####################################
# ORBITALS, SLATER-KOSTER, SPIN
####################################


def orbitals(orbs):
    '''
    Check a list of orbital names.

    Raises
    ------
    TypeError
        The orbitals must be a list of names.
    ValueError
        Unknown or repeated orbital.
    '''
    from tbkit.slater_koster import ORBITALS
    if not isinstance(orbs, list) or not orbs:
        raise TypeError('\n\nThe orbitals must be a non-empty list of names.\n')
    for o in orbs:
        if o not in ORBITALS:
            raise ValueError('\n\nUnknown orbital {!r}: use one of {}.\n'.format(o, list(ORBITALS)))
    if len(set(orbs)) != len(orbs):
        raise ValueError('\n\nRepeated orbital in {}.\n'.format(orbs))


def orbital_dict(orbital_dict, tags):
    '''
    Check the orbitals of *OrbitalSystem*: a list of orbitals for every tag.

    Raises
    ------
    TypeError
        Parameter orbitals must be a dictionary.
    ValueError
        Every tag needs its orbitals.
    '''
    if not isinstance(orbital_dict, dict):
        raise TypeError('\n\nParameter orbitals must be a dictionary {tag: list of orbitals}.\n')
    for tag in tags:
        if tag not in orbital_dict:
            raise ValueError('\n\nParameter orbitals has no entry for tag {!r}.\n'.format(tag))
    for orbs in orbital_dict.values():
        orbitals(orbs)


def site_orbitals(missing):
    '''
    Check that the tag of every site has its orbitals.

    Raises
    ------
    KeyError
        Parameter orbitals has no entry for a tag of the lattice.
    '''
    if len(missing):
        raise KeyError('Parameter orbitals has no entry for tag {!r}.'.format(str(missing[0])))


def sk_params(params):
    '''
    Check a dictionary of Slater-Koster bond integrals.

    Raises
    ------
    TypeError
        Parameter params must be a dictionary of numbers.
    ValueError
        Unknown bond integral.
    '''
    from tbkit.slater_koster import PARAMS
    if not isinstance(params, dict):
        raise TypeError('\n\nThe bond integrals must be a dictionary.\n')
    for key, val in params.items():
        if key not in PARAMS:
            raise ValueError('\n\nUnknown bond integral {!r}: use {}.\n'.format(key, PARAMS))
        if not isinstance(val, (int, float)):
            raise TypeError('\n\nBond integral {!r} must be a real number.\n'.format(key))


def sk_pair_params(params, tags_i, tags_j):
    '''
    Check the bond integrals of *set_slater_koster*: one dictionary, or one
    per tag pair of the bonds (keys ``'ab'`` or ``('Mo', 'S')``).

    Returns
    -------
    bool
        True if keyed by tag pair.

    Raises
    ------
    ValueError
        A tag pair of the bonds has no bond integrals.
    '''
    from tbkit.slater_koster import PARAMS
    if not isinstance(params, dict):
        raise TypeError('\n\nThe bond integrals must be a dictionary.\n')
    by_pair = bool(params) and all(k not in PARAMS for k in params)
    if not by_pair:
        sk_params(params)
        return False
    for a, b in set(zip(tags_i, tags_j)):
        if (a, b) not in params and a + b not in params:
            raise ValueError('\n\nNo bond integrals for the tag pair {!r}.\n'.format(a + b))
        sk_params(params[(a, b) if (a, b) in params else a + b])
    return True


def bond_vector(d):
    '''
    Check a bond vector: 2 or 3 reals, nonzero.

    Raises
    ------
    ValueError
        The bond vector must have 2 or 3 components and be nonzero.
    '''
    if d.ndim != 1 or len(d) not in (2, 3) or not np.any(d):
        raise ValueError('\n\nThe bond vector must have 2 or 3 components, not all zero.\n')


def orbital_of_site(orbital, orbs):
    '''
    Check that a site carries an orbital.

    Raises
    ------
    ValueError
        The site has no such orbital.
    '''
    if orbital not in orbs:
        raise ValueError('\n\nThe site has no orbital {!r} (it has {}).\n'.format(orbital, orbs))


def spin_index(spin, ns):
    '''
    Check a spin index: 0, or 0/1 with spin.

    Raises
    ------
    ValueError
        Parameter spin must be 0 (or 1 with spin).
    '''
    if spin not in range(ns):
        raise ValueError('\n\nParameter spin must be {}.\n'.format('0 or 1' if ns == 2 else '0'))


def set_onsite_orb(dict_onsite, tags, orbital_dict):
    '''
    Check *OrbitalSystem.set_onsite*: numbers, or {orbital: number} dictionaries.

    Raises
    ------
    TypeError
        Onsite energies must be numbers or dictionaries.
    ValueError
        Unknown tag or orbital.
    '''
    if not isinstance(dict_onsite, dict):
        raise TypeError('\n\nParameter onsite must be a dictionary.\n')
    for tag, val in dict_onsite.items():
        if tag not in tags:
            raise ValueError('\n\nParameter onsite keys must be a tag.\n')
        if isinstance(val, dict):
            for o, e in val.items():
                orbital_of_site(o, orbital_dict[tag])
                if not isinstance(e, (int, float, complex)):
                    raise TypeError('\n\nOnsite energies must be numbers.\n')
        elif not isinstance(val, (int, float, complex)):
            raise TypeError('\n\nOnsite energies must be numbers or {orbital: number} dictionaries.\n')


def spinful(spin):
    '''
    Check that the model has spin.

    Raises
    ------
    ValueError
        This term needs spin=True.
    '''
    if not spin:
        raise ValueError('\n\nThis term needs a spinful model (spin=True).\n')


def vector3(vec, var_name):
    '''
    Check a tuple of three real numbers.

    Raises
    ------
    ValueError
        Parameter must be a tuple of three real numbers.
    '''
    if not isinstance(vec, (tuple, list)) or len(vec) != 3 or \
            not all(isinstance(c, (int, float)) for c in vec):
        raise ValueError('\n\nParameter {} must be a tuple of three real numbers.\n'.format(var_name))


def p_shell(tags, orbital_dict):
    '''
    Check that the tags carry the three p orbitals.

    Raises
    ------
    ValueError
        The tags must carry px, py and pz.
    '''
    if not isinstance(tags, list) or not tags:
        raise ValueError('\n\nParameter tags must be a non-empty list of tags with p orbitals.\n')
    for tag in tags:
        if tag not in orbital_dict or not {'px', 'py', 'pz'} <= set(orbital_dict[tag]):
            raise ValueError('\n\nTag {!r} must carry the orbitals px, py and pz.\n'.format(tag))


def block_shape(mat, shape):
    '''
    Check the shape of a hopping block.

    Raises
    ------
    ValueError
        The block must have the given shape.
    '''
    if mat.shape != shape:
        raise ValueError('\n\nThe hopping block must have shape {}.\n'.format(shape))


def orbital_terms(hop, blocks):
    '''
    Check that an *OrbitalSystem* has hoppings.

    Raises
    ------
    RuntimeError
        Run set_hopping or set_slater_koster first.
    '''
    if not hop.size and not any(blocks.values()):
        raise RuntimeError('\n\nRun method set_hopping or set_slater_koster first.\n')


def no_left(left):
    '''
    Check that left eigenvectors are not asked for with an overlap matrix.

    Raises
    ------
    ValueError
        left=True needs an orthogonal basis.
    '''
    if left:
        raise ValueError('\n\nleft=True needs an orthogonal basis (no overlap).\n')


def orthogonal(overlap):
    '''
    Check that the basis is orthogonal.

    Raises
    ------
    ValueError
        This calculation needs an orthogonal basis.
    '''
    if overlap is not None:
        raise ValueError('\n\nThis calculation needs an orthogonal basis (no overlap matrix).\n')


####################################
# MEAN FIELD, SUPERCONDUCTIVITY
####################################


def hermitian_dense(ham):
    '''
    Check that a dense matrix is Hermitian.

    Raises
    ------
    ValueError
        This calculation requires a Hermitian Hamiltonian.
    '''
    if not np.allclose(ham, ham.conj().T, atol=1e-12):
        raise ValueError('\n\nThis calculation requires a Hermitian Hamiltonian.\n')


def integer_electrons(n_electrons):
    '''
    Check that the number of electrons is an integer (zero temperature).

    Raises
    ------
    ValueError
        At zero temperature, n_electrons must be an integer.
    '''
    if abs(n_electrons - round(n_electrons)) > 1e-12:
        raise ValueError('\n\nAt zero temperature, n_electrons must be an integer '
                                    '(use a small temperature for a fractional filling).\n')


def mixing(mixing):
    '''
    Check the density mixing: a real in (0, 1].

    Raises
    ------
    ValueError
        Parameter mixing must be in (0, 1].
    '''
    positive_real(mixing, 'mixing')
    if mixing > 1:
        raise ValueError('\n\nParameter mixing must be in (0, 1].\n')


def scf_method(method):
    '''
    Check the self-consistency method of the Hubbard mean-field solvers.

    Raises
    ------
    ValueError
        Parameter method must be "fast" or "linear".
    '''
    if method not in ('fast', 'linear'):
        raise ValueError('\n\nParameter method must be "fast" or "linear".\n')


def pairing(delta, n):
    '''
    Check a BdG pairing matrix: (n, n), antisymmetric.

    Raises
    ------
    ValueError
        The pairing matrix must be (n, n) and antisymmetric.
    '''
    if delta.shape != (n, n):
        raise ValueError('\n\nThe pairing matrix must have the shape ({0}, {0}) of ham.\n'.format(n))
    if (abs(delta + delta.T) > 1e-12).nnz:
        raise ValueError('\n\nThe pairing matrix must be antisymmetric (Delta^T = -Delta).\n')


def hermitian_kspace(hermitian, overlap):
    '''
    Check that a KSpace model is Hermitian, with an orthogonal basis.

    Raises
    ------
    ValueError
        The model must be Hermitian, without overlap.
    '''
    if not hermitian or overlap:
        raise ValueError('\n\nThe model must be Hermitian, with an orthogonal basis.\n')


def pairing_kspace(pairing, norb, ndim):
    '''
    Check the pairings of *bdg.bdg_kspace*.

    Raises
    ------
    TypeError
        Parameter pairing must be a list of dictionaries.
    KeyError
        "i", "j", "R" and "delta" must be keys.
    ValueError
        Orbital indices below norb; R a tuple of ndim integers.
    '''
    if not isinstance(pairing, list):
        raise TypeError('\n\nParameter pairing must be a list of dictionaries.\n')
    for dic in pairing:
        if not isinstance(dic, dict):
            raise TypeError('\n\nParameter pairing must be a list of dictionaries.\n')
        if not {'i', 'j', 'R', 'delta'} <= set(dic):
            raise KeyError('\n\n"i", "j", "R" and "delta" must be dictionary keys.\n')
        if not all(isinstance(dic[k], int) and 0 <= dic[k] < norb for k in ('i', 'j')):
            raise ValueError('\n\n"i" and "j" must be orbital indices between 0 and {}.\n'.format(norb - 1))
        if not isinstance(dic['R'], tuple) or len(dic['R']) != ndim or \
                not all(isinstance(n, int) for n in dic['R']):
            raise ValueError('\n\n"R" must be a tuple of {} integers.\n'.format(ndim))
        number(dic['delta'], '"delta"')


####################################
# FLOQUET
####################################


def positive_int_zero(var, var_name):
    '''
    Check if *var* is a positive integer or zero.

    Raises
    ------
    TypeError
        Parameter *var* must be an integer.
    ValueError
        Parameter *var* must be a positive integer or zero.
    '''
    if not isinstance(var, int):
        raise TypeError('\n\nParameter {} must be an integer.\n'.format(var_name))
    if var < 0:
        raise ValueError('\n\nParameter {} must be a positive integer or zero.\n'.format(var_name))


def harmonics(harm):
    '''
    Check the harmonics of *floquet.sambe_hamiltonian*: a dictionary with (at least) m = 0.

    Raises
    ------
    TypeError
        The harmonics must be a dictionary {m: matrix}.
    ValueError
        The harmonics must contain m = 0 and square matrices of one shape.
    '''
    if not isinstance(harm, dict):
        raise TypeError('\n\nThe harmonics must be a dictionary {m: matrix}.\n')
    if 0 not in harm:
        raise ValueError('\n\nThe harmonics must contain the static part, m = 0.\n')
    shapes = {np.shape(h) for h in harm.values()}
    if len(shapes) != 1 or len(shapes.pop()) != 2:
        raise ValueError('\n\nThe harmonics must be square matrices of one shape.\n')


def kspace(ks, cls):
    '''
    Check that *ks* is a KSpace instance.

    Raises
    ------
    TypeError
        Parameter ks must be a KSpace instance.
    '''
    if not isinstance(ks, cls):
        raise TypeError('\n\nParameter ks must be a KSpace instance.\n')


def not_floquet():
    '''

    Raises
    ------
    ValueError
        Not available for a Floquet (driven) model.
    '''
    raise ValueError('\n\nThis method needs the static hoppings: it is not available '
                                'for a Floquet (driven) model.\n')


def sk_bonds(bonds):
    '''
    Check the bonds of *slater_koster.sk_kspace*: {n: bond integrals}.

    Raises
    ------
    TypeError
        Parameter bonds must be a dictionary {n: bond integrals}.
    '''
    if not isinstance(bonds, dict) or not all(isinstance(n, int) and n > 0 for n in bonds):
        raise TypeError('\n\nParameter bonds must be a dictionary {n: bond integrals}, '
                                  'n a positive integer.\n')
    for params in bonds.values():
        sk_params(params)


####################################
# HALL CONDUCTIVITIES
####################################


def fermi_energies(e_fermi):
    '''
    Check the Fermi energies of the Hall conductivities: a real number, or a
    non-empty array of finite real numbers.

    Raises
    ------
    TypeError
        Parameter e_fermi must be a real number or an array of real numbers.
    ValueError
        Parameter e_fermi must be non-empty and finite.
    '''
    arr = np.asarray(e_fermi)
    if arr.dtype.kind not in 'iuf':
        raise TypeError('\n\nParameter e_fermi must be a real number or an array '
                                  'of real numbers.\n')
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError('\n\nParameter e_fermi must contain at least one finite number.\n')


def hermitian_model(hermitian):
    '''
    Check that a KSpace model is Hermitian (a Kubo conductivity needs real
    bands and orthonormal eigenstates).

    Raises
    ------
    ValueError
        This calculation requires a Hermitian model.
    '''
    if not hermitian:
        raise ValueError('\n\nThis calculation requires a Hermitian model (no gain/loss, '
                                    'no hermitian=False hopping).\n')


def k_fixed_hall(k_fixed, dim, full_allowed=True):
    '''
    Check parameter *k_fixed* of the Hall conductivities: None (the whole
    Brillouin zone) or a real number (a plane of a 3D model).

    Raises
    ------
    TypeError
        Parameter k_fixed must be None or a real number.
    ValueError
        A 3D spin Hall conductivity needs a plane (k_fixed).
    '''
    if k_fixed is not None:
        real_number(k_fixed, 'k_fixed')
    elif dim == 3 and not full_allowed:
        raise ValueError('\n\nIn 3D, give the plane of the spin Hall conductivity: '
                                    'k_fixed must be a real number.\n')


def spin_axis(axis):
    '''
    Check the spin quantization axis: 'x', 'y' or 'z'.

    Raises
    ------
    ValueError
        Parameter spin_axis must be "x", "y" or "z".
    '''
    if axis not in ('x', 'y', 'z'):
        raise ValueError('\n\nParameter spin_axis must be "x", "y" or "z".\n')


def refine_fraction(fraction):
    '''
    Check the fraction of mesh points refined by the adaptive mesh: a real in (0, 1].

    Raises
    ------
    TypeError
        Parameter refine_fraction must be a real number.
    ValueError
        Parameter refine_fraction must be in (0, 1].
    '''
    positive_real(fraction, 'refine_fraction')
    if fraction > 1:
        raise ValueError('\n\nParameter refine_fraction must be in (0, 1].\n')


def path_parameter(param):
    '''
    Check the parameter that a path varies (*KSpace.axion_angle*): a string.

    Raises
    ------
    TypeError
        Parameter param must be a string (the name of a value-function parameter).
    '''
    if not isinstance(param, str):
        raise TypeError('\n\nParameter param must be a string (the name of a '
                                'value-function parameter).\n')


def path_values(values):
    '''
    Check the parameter values of a path: a 1D array of at least two finite
    real numbers, strictly increasing or strictly decreasing.

    Raises
    ------
    TypeError
        Parameter values must be a 1D array of real numbers.
    ValueError
        Parameter values must hold at least two finite, strictly monotonic values.
    '''
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in 'iuf':
        raise TypeError('\n\nParameter values must be a 1D array of real numbers.\n')
    step = np.diff(arr)
    if len(arr) < 2 or not np.all(np.isfinite(arr)) or not (np.all(step > 0) or np.all(step < 0)):
        raise ValueError('\n\nParameter values must hold at least two finite values, '
                                    'strictly increasing or strictly decreasing.\n')


def path_gap(gap, param, value, tol=1e-6):
    '''
    Check that the bands stay separated from the others along a path.

    Raises
    ------
    ValueError
        The bands touch the others at param = value.
    '''
    if gap < tol:
        raise ValueError('\n\nThe bands touch the other bands at {} = {} (gap {:.1e}): '
                                    'the path must stay gapped.\n'.format(param, value, gap))


def velocity(vel, n, var_name):
    '''
    Check a velocity operator: a square (sparse or dense) matrix of the
    Hamiltonian's shape.

    Raises
    ------
    ValueError
        The velocity must be a (n, n) matrix.
    '''
    if getattr(vel, 'shape', None) != (n, n):
        raise ValueError('\n\nParameter {} must be a ({}, {}) matrix, like ham.\n'.format(var_name, n, n))


def positive_overlap(s_min):
    '''
    Check that the overlap matrix S(k) is positive definite.

    Raises
    ------
    ValueError
        The overlap matrix must be positive definite.
    '''
    if s_min <= 0:
        raise ValueError('\n\nThe overlap matrix S(k) must be positive definite '
                                    '(smallest eigenvalue {:.3g}).\n'.format(s_min))


####################################
# FLOQUET: STEP DRIVES, WINDING NUMBER
####################################


def branch_cut(epsilon):
    '''
    Check the branch cut of a Floquet Hamiltonian: None or a real number.

    Raises
    ------
    TypeError
        Parameter epsilon must be None or a real number.
    '''
    if epsilon is not None and (isinstance(epsilon, bool)
                                        or not isinstance(epsilon, (int, float, np.integer, np.floating))):
        raise TypeError('\n\nParameter epsilon must be None or a real number.\n')


def durations(durations, n):
    '''
    Check the step durations of a step drive: n positive reals.

    Raises
    ------
    TypeError
        Parameter durations must be a list of real numbers.
    ValueError
        Parameter durations must hold one positive number per step.
    '''
    if not isinstance(durations, (list, tuple, np.ndarray)):
        raise TypeError('\n\nParameter durations must be a list of real numbers.\n')
    if len(durations) != n:
        raise ValueError('\n\nParameter durations must hold one duration per step ({}).\n'.format(n))
    for d in durations:
        if isinstance(d, bool) or not isinstance(d, (int, float, np.integer, np.floating)):
            raise TypeError('\n\nParameter durations must be a list of real numbers.\n')
        if d <= 0:
            raise ValueError('\n\nParameter durations must be positive numbers.\n')


def step_models(models, kspace_cls, system_cls):
    '''
    Check the models of a step drive: a non-empty list, either of KSpace
    instances (Hermitian, orthogonal basis, one lattice size) or of System
    instances and square matrices. Returns 'kspace' or 'matrix'.

    Raises
    ------
    TypeError
        Parameter models must be a non-empty list of KSpace, System or matrices.
    ValueError
        The KSpace models must be Hermitian, with no overlap, of one size.
    '''
    if not isinstance(models, (list, tuple)) or len(models) == 0:
        raise TypeError('\n\nParameter models must be a non-empty list of KSpace instances, '
                                'or of System instances and matrices.\n')
    if all(isinstance(m, kspace_cls) for m in models):
        for m in models:
            if (m.norb, m.dim) != (models[0].norb, models[0].dim):
                raise ValueError('\n\nThe KSpace models must have the same orbitals and dimension.\n')
            if not m.is_hermitian():
                raise ValueError('\n\nThe KSpace models must be Hermitian.\n')
            if m._overlap_hop:
                raise ValueError('\n\nThe KSpace models need an orthogonal basis (no overlap).\n')
        return 'kspace'
    for m in models:
        if not isinstance(m, system_cls) and getattr(m, 'ndim', None) != 2:
            raise TypeError('\n\nParameter models must be a list of KSpace instances only, '
                                    'or of System instances and square matrices.\n')
    return 'matrix'


def step_matrices(hams):
    '''
    Check the Hamiltonians of a real-space step drive: Hermitian square
    matrices of one shape.

    Raises
    ------
    TypeError
        Parameter hams must be a non-empty list of matrices.
    ValueError
        The matrices must be square, Hermitian and of one shape.
    '''
    if not isinstance(hams, (list, tuple)) or len(hams) == 0:
        raise TypeError('\n\nParameter hams must be a non-empty list of matrices.\n')
    shape = np.shape(hams[0])
    for h in hams:
        h = np.asarray(h)
        if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape != shape:
            raise ValueError('\n\nThe step Hamiltonians must be square matrices of one shape.\n')
        hermitian_dense(h)


def drive_matrix(ham, norb):
    '''
    Check the output of a Bloch drive ham_kt(k, t): a Hermitian (norb, norb) matrix.

    Raises
    ------
    ValueError
        ham_kt(k, t) must return a Hermitian (norb, norb) matrix.
    '''
    if np.shape(ham) != (norb, norb):
        raise ValueError('\n\nham_kt(k, t) must return a ({}, {}) matrix.\n'.format(norb, norb))
    hermitian_dense(np.asarray(ham))


def time_in_period(t, period):
    '''
    Check a time within the period: None or a real in [0, period].

    Raises
    ------
    TypeError
        Parameter t must be None or a real number.
    ValueError
        Parameter t must be in [0, period].
    '''
    if t is None:
        return
    real_number(t, 't')
    if not 0 <= t <= period:
        raise ValueError('\n\nParameter t must be in [0, {}].\n'.format(period))


def nk_min(nk, n_min):
    '''
    Check that every k-mesh size is at least n_min.

    Raises
    ------
    ValueError
        Parameter nk must be at least n_min.
    '''
    if min(nk) < n_min:
        raise ValueError('\n\nParameter nk must be at least {}.\n'.format(n_min))


####################################
# MODEL BUILDING, BRIDGES AND I/O
# (neighbour-order hoppings in k-space, System <-> KSpace, tbkit.io)
####################################


def hopping_form(list_hop):
    '''
    Tell the two forms of *KSpace.set_hopping* apart: the explicit one
    (keys 'i', 'j', 'R', 't') and the neighbour-order one of
    *System.set_hopping* (keys 'n', 't', and optionally 'ang', 'tag').

    Returns
    -------
    neighbour : Boolean
        True for the neighbour-order form.

    Raises
    ------
    TypeError
        Parameter list_hop must be a list of dictionaries.
    ValueError
        list_hop mixes the two forms.
    '''
    if not isinstance(list_hop, list):
        raise TypeError('\n\nParameter list_hop must be a list.\n')
    if not all(isinstance(dic, dict) for dic in list_hop):
        raise TypeError('\n\nParameter list_hop must be a list of dictionaries.\n')
    by_order = ['n' in dic for dic in list_hop]
    if any(by_order) and not all(by_order):
        raise ValueError('\n\nParameter list_hop mixes explicit hoppings (keys "i", "j", "R", "t") '
                                   'and neighbour-order ones (keys "n", "t", "ang", "tag"): '
                                   'make one call per form.\n')
    return bool(list_hop) and all(by_order)


def set_hopping_neighbours(list_hop, spin=False):
    '''
    Check the neighbour-order form of *KSpace.set_hopping*.

    Raises
    ------
    KeyError
        "n" and "t" must be keys, and only "ang" and "tag" may be added.
    TypeError
        "n" must be an integer, "t" a number (or, if *spin*,
        a 2x2 matrix) or a value function, "ang" a real number and "tag" a string.
    ValueError
        "n" must be positive, "ang" in [-180, 180), "tag" of length 2 or a pair of tags.
    '''
    hopping_form(list_hop)
    for dic in list_hop:
        if 'n' not in dic or 't' not in dic:
            raise KeyError('\n\n"n" and "t" must be dictionary keys.\n')
        if not set(dic) <= {'n', 't', 'ang', 'tag'}:
            raise KeyError('\n\nOnly the keys "n", "t", "ang" and "tag" are allowed.\n')
        if isinstance(dic['n'], bool) or not isinstance(dic['n'], int):
            raise TypeError('\n\n"n" value must be an integer.\n')
        if dic['n'] < 1:
            raise ValueError('\n\n"n" value must be a positive integer.\n')
        if callable(dic['t']):
            pass
        elif spin:
            spin_matrix(dic['t'], '"t"')
        elif not isinstance(dic['t'], (int, float, complex)):
            raise TypeError('\n\n"t" value must be a real or complex number.\n')
        if 'ang' in dic:
            if not isinstance(dic['ang'], (int, float)):
                raise TypeError('\n\n"ang" value must be a real number.\n')
            if not -180. <= dic['ang'] < 180.:
                raise ValueError('\n\n"ang" value must be in [-180, 180).\n')
        if 'tag' in dic:
            hop_tag(dic['tag'])


def shell_angle(ang, angles):
    '''
    Check that a neighbour shell has bonds along the angle *ang* (in
    degrees, either orientation: *angles* are those in [0, 180)).

    Raises
    ------
    ValueError
        No bond of the shell points along *ang*.
    '''
    if not np.any(np.isclose(ang, angles, atol=ATOL)) and \
            not np.any(np.isclose(ang, angles - 180., atol=ATOL)):
        raise ValueError('\n\nNo bond of this neighbour shell has angle {} (angles: {}).\n'
                                   .format(ang, np.unique(angles.round(4))))


def not_orbital_system(sys, orbital_cls):
    '''
    Check that a System is not an *OrbitalSystem* (several rows per site).

    Raises
    ------
    TypeError
        An OrbitalSystem is not supported.
    '''
    if isinstance(sys, orbital_cls):
        raise TypeError('\n\nAn OrbitalSystem (several orbitals per site) is not supported: '
                                 'build its KSpace with tbkit.slater_koster.sk_kspace.\n')


def lattice_sites(matches):
    '''
    Check that every site of a finite lattice is a copy of exactly one
    orbital of *unit_cell*, translated by a lattice vector (*matches*: the
    number of such orbitals, per site).

    Raises
    ------
    ValueError
        A site is not on the periodic lattice.
    '''
    bad = np.flatnonzero(np.asarray(matches) != 1)
    if len(bad):
        raise ValueError('\n\nSite {} is not a translate of exactly one unit-cell site (same tag, '
                                   'position r0 + n1 a1 + ...): was the lattice rotated, strained '
                                   'or shifted?\n'.format(int(bad[0])))


def translation_invariant(dev, tol):
    '''
    Check that equivalent matrix elements (same orbitals, same lattice
    vector) are equal in every cell, within *tol*.

    Raises
    ------
    ValueError
        The model is not translation invariant.
    '''
    if dev > tol:
        raise ValueError('\n\nThe Hamiltonian is not translation invariant: equivalent hoppings '
                                   'or onsite energies differ by {:.3g} (> tol = {:.3g}), e.g. after '
                                   'disorder, defects or a magnetic field.\n'.format(dev, tol))


def torus_range(R, sizes):
    '''
    Check that the lattice vectors of a torus's bonds (shortest images, in
    [-N/2, N/2)) are unambiguous: at least 3 cells along every direction,
    and no bond reaching half-way around.

    Raises
    ------
    ValueError
        The torus is too small for the range of the model.
    '''
    if np.any(sizes < 3) or np.any(2 * R == -sizes[None, :]):
        raise ValueError('\n\nThe torus ({} cells) is too small for the range of the model: '
                                   'a bond reaches half-way around it.\n'.format(tuple(int(n) for n in sizes)))


def saveable_model(model, lattice_cls, system_cls, kspace_cls, orbital_cls):
    '''
    Check that *tbkit.io.save_model* can store *model*.

    Raises
    ------
    TypeError
        model must be a Lattice, System or KSpace instance
        (not an OrbitalSystem).
    '''
    if isinstance(model, orbital_cls) or not isinstance(model, (lattice_cls, system_cls, kspace_cls)):
        raise TypeError('\n\nParameter model must be a Lattice, System or KSpace instance '
                                 '(an OrbitalSystem or a driven model cannot be saved).\n')


def file_path(path, var_name):
    '''
    Check a file name.

    Raises
    ------
    TypeError
        Parameter var_name must be a string or a path.
    '''
    if not (isinstance(path, str) or hasattr(path, "__fspath__")):
        raise TypeError('\n\nParameter {} must be a string or a path.\n'.format(var_name))


def model_archive(data, fmt, version):
    '''
    Check an archive read by *tbkit.io.load_model*.

    Raises
    ------
    ValueError
        Not a tbkit model archive, or a newer version.
    '''
    if 'format' not in data.files or str(data['format']) != fmt:
        raise ValueError('\n\nThis file is not a tbkit model archive (format {}).\n'.format(fmt))
    if int(data['version']) > version:
        raise ValueError('\n\nThis archive has version {}; this tbkit reads versions up to {}: '
                                   'upgrade tbkit.\n'.format(int(data['version']), version))


def hr_header(tokens, name='_hr.dat'):
    '''
    Check the header of a Wannier90 ``_hr.dat`` (or *name*) file: num_wann,
    nrpts and the nrpts degeneracy weights, as positive integers.

    Raises
    ------
    ValueError
        Not a Wannier90 _hr.dat file.
    '''
    try:
        num_wann, nrpts = int(tokens[0]), int(tokens[1])
        weights = [int(w) for w in tokens[2:2 + nrpts]]
    except (IndexError, ValueError):
        raise ValueError('\n\nNot a Wannier90 {} file: expected num_wann, nrpts and '
                                   'the degeneracy weights after the header.\n'.format(name)) from None
    if num_wann < 1 or nrpts < 1 or len(weights) != nrpts or min(weights) < 1:
        raise ValueError('\n\nNot a Wannier90 {} file: num_wann, nrpts and the '
                                   'degeneracy weights must be positive integers.\n'.format(name))


def hr_body(n_tokens, nrpts, num_wann):
    '''
    Check the number of entries of a Wannier90 ``_hr.dat`` file.

    Raises
    ------
    ValueError
        The file must have nrpts * num_wann**2 lines of 7 numbers.
    '''
    if n_tokens != 7 * nrpts * num_wann ** 2:
        raise ValueError('\n\nThe _hr.dat file must have nrpts * num_wann**2 = {} lines '
                                   '"R1 R2 R3 m n Re Im" after the weights.\n'.format(nrpts * num_wann ** 2))


def hr_blocks(ok):
    '''
    Check that the lines of a ``_hr.dat`` file come in blocks of num_wann**2
    with the same lattice vector.

    Raises
    ------
    ValueError
        Lines of a lattice vector must be consecutive.
    '''
    if not ok:
        raise ValueError('\n\nThe _hr.dat lines of each lattice vector R must be consecutive '
                                   '(num_wann**2 lines per R).\n')


def win_block(found):
    '''
    Check that a ``.win`` file has a ``unit_cell_cart`` block.

    Raises
    ------
    ValueError
        No unit_cell_cart block.
    '''
    if not found:
        raise ValueError('\n\nThe .win file has no "begin unit_cell_cart ... end unit_cell_cart" block.\n')


def win_cell(cell, what='The unit_cell_cart block'):
    '''
    Check the ``unit_cell_cart`` block of a ``.win`` file (or the cell of
    a ``_tb.dat`` file, *what*): three lines of three real numbers.

    Raises
    ------
    ValueError
        unit_cell_cart must hold three vectors of three numbers.
    '''
    try:
        ok = len(cell) == 3 and all(len(v) == 3 for v in cell) and \
            all(np.isfinite([float(c) for v in cell for c in v]))
    except ValueError:
        ok = False
    if not ok:
        raise ValueError('\n\n{} must hold three vectors of three real numbers.\n'.format(what))


def centres_count(n, num_wann):
    '''
    Check that a ``_centres.xyz`` file lists num_wann Wannier centres (X).

    Raises
    ------
    ValueError
        Too few Wannier centres.
    '''
    if n < num_wann:
        raise ValueError('\n\nThe _centres.xyz file lists {} Wannier centres ("X"), '
                                   'not {}.\n'.format(n, num_wann))


def wannier_dim(dim):
    '''
    Check the dimension of a Wannier90 model.

    Raises
    ------
    ValueError
        dim must be 2 or 3.
    '''
    if isinstance(dim, bool) or dim not in (2, 3):
        raise ValueError('\n\nParameter dim must be 2 or 3.\n')


def win_given(win):
    '''
    Check that the lattice vectors can be found.

    Raises
    ------
    ValueError
        Give prim_vec or win.
    '''
    if win is None:
        raise ValueError('\n\nGive the primitive vectors: prim_vec, or the .win file (win).\n')


def layer_cell(cell, dim):
    '''
    Check that, for a 2D model, a1 and a2 lie in the (x, y) plane.

    Raises
    ------
    ValueError
        a1 and a2 must have no z component.
    '''
    if dim == 2 and np.any(np.abs(cell[:2, 2]) > 1e-8):
        raise ValueError('\n\nFor dim=2, the first two lattice vectors must lie in the (x, y) plane.\n')


def wannier_prim_vec(prim_vec, dim):
    '''
    Check that the primitive vectors are *dim* vectors of *dim* components.

    Raises
    ------
    ValueError
        prim_vec must hold dim vectors of dim components.
    '''
    if len(prim_vec) != dim or len(prim_vec[0]) != dim:
        raise ValueError('\n\nParameter prim_vec must hold {0} vectors of {0} components.\n'.format(dim))
    independent(prim_vec)


def wannier_positions(shape, num_wann, dim):
    '''
    Check the orbital positions of a Wannier90 model.

    Raises
    ------
    ValueError
        positions must have shape (num_wann, dim) or (num_wann, 3).
    '''
    if len(shape) != 2 or shape[0] != num_wann or shape[1] not in (dim, 3):
        raise ValueError('\n\nParameter positions must have shape ({0}, {1}) or ({0}, 3).\n'
                                   .format(num_wann, dim))


def wannier_tags(tags, num_wann):
    '''
    Check the sublattice tags of a Wannier90 model.

    Raises
    ------
    TypeError
        tags must be a list of strings of 1 to TAG_LEN characters.
    ValueError
        tags must have num_wann elements.
    '''
    if not isinstance(tags, list) or not all(isinstance(t, str) and 1 <= len(t) <= TAG_LEN for t in tags):
        raise TypeError('\n\nParameter tags must be a list of strings of 1 to {} characters.\n'
                                  .format(TAG_LEN))
    if len(tags) != num_wann:
        raise ValueError('\n\nParameter tags must have {} elements.\n'.format(num_wann))


def layer_hoppings(h_max, tol):
    '''
    Check that a 2D model has no hopping between layers (R3 != 0).

    Raises
    ------
    ValueError
        Hoppings with R3 != 0 must vanish for dim=2.
    '''
    if h_max > tol:
        raise ValueError('\n\nFor dim=2, the matrix elements with R3 != 0 must vanish '
                                   '(largest: {:.3g}).\n'.format(h_max))


def tb_body(n_tokens, nrpts, num_wann):
    '''
    Check the number of entries of a Wannier90 ``_tb.dat`` file.

    Raises
    ------
    ValueError
        The file must have nrpts blocks of the Hamiltonian, then nrpts of positions.
    '''
    if n_tokens != nrpts * (6 + 12 * num_wann ** 2):
        raise ValueError('\n\nThe _tb.dat file must hold, after the weights, nrpts = {0} blocks '
                                   '"R1 R2 R3" followed by num_wann**2 = {1} lines "m n Re Im", then '
                                   'nrpts blocks "R1 R2 R3" followed by {1} lines of 2 + 6 numbers.\n'
                                   .format(nrpts, num_wann ** 2))


def tb_vectors(ok):
    '''
    Check that the position blocks of a ``_tb.dat`` file come in the order
    of its Hamiltonian blocks.

    Raises
    ------
    ValueError
        The two lists of lattice vectors differ.
    '''
    if not ok:
        raise ValueError('\n\nThe position blocks of the _tb.dat file must list the lattice '
                                   'vectors R in the order of the Hamiltonian blocks.\n')


def tb_origin(n):
    '''
    Check that a ``_tb.dat`` file lists the lattice vector R = 0 once.

    Raises
    ------
    ValueError
        R = 0 must appear once.
    '''
    if n != 1:
        raise ValueError('\n\nThe _tb.dat file must list the lattice vector R = (0, 0, 0) once '
                                   '(it holds the Wannier centres); it does {} times.\n'.format(n))


def wannier_export_dim(dim, space_dim):
    '''
    Check that a KSpace can be written in the Wannier90 formats: a 2D
    lattice in the plane or a 3D lattice.

    Raises
    ------
    ValueError
        Only 2D models in the plane and 3D models.
    '''
    if dim not in (2, 3) or dim != space_dim:
        raise ValueError('\n\nOnly a 2D model in the plane (dim = space_dim = 2) or a 3D model '
                                   'can be written in the Wannier90 formats (dim = {}, space_dim = {}).\n'
                                   .format(dim, space_dim))


def no_position_elements(present, method):
    '''
    Check that a response which knows only the orbital positions is not
    asked to use the position matrix elements of a ``_tb.dat`` model.

    Raises
    ------
    ValueError
        *method* does not use the position matrix elements.
    '''
    if present:
        raise ValueError('\n\n{} does not use the position matrix elements of a _tb.dat model '
                                   'besides the Wannier centres: read the model with '
                                   'read_wannier90_tb(..., elements=False) to keep the centres only, '
                                   'or pass positions=False.\n'.format(method))


####################################
# INTEROPERABILITY (tbkit.interop)
####################################


def site_tags(tags, n):
    '''
    Check a list of *n* sublattice tags (strings of 1 to TAG_LEN characters).

    Raises
    ------
    TypeError
        tags must be a list of strings.
    ValueError
        One tag per site, of 1 to TAG_LEN characters.
    '''
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise TypeError('\n\nParameter tags must be a list of strings.\n')
    if len(tags) != n or not all(1 <= len(t) <= TAG_LEN for t in tags):
        raise ValueError('\n\nParameter tags must hold {} strings (one per site) of 1 to {} '
                                   'characters.\n'.format(n, TAG_LEN))


def ase_periodic(pbc):
    '''
    Check that an ASE Atoms object has a periodic direction.

    Raises
    ------
    ValueError
        At least one periodic direction.
    '''
    if not np.any(pbc):
        raise ValueError('\n\nThe Atoms object needs at least one periodic direction (pbc).\n')


def ase_space_dim(space_dim, planar):
    '''
    Check the space dimension asked of *lattice_from_ase*.

    Raises
    ------
    ValueError
        space_dim must be 2 or 3, and 2 only for a planar structure.
    '''
    if space_dim not in (2, 3):
        raise ValueError('\n\nParameter space_dim must be 2, 3 or None.\n')
    if space_dim == 2 and not planar:
        raise ValueError('\n\nspace_dim=2 needs at most two periodic vectors in the (x, y) plane '
                                   'and every atom at the same height.\n')


def chemical_symbols(names, known):
    '''
    Check that every name is a chemical symbol of ASE.

    Raises
    ------
    ValueError
        Not a chemical symbol: give a dictionary symbols={tag: symbol}.
    '''
    unknown = sorted({n for n in names if n not in known})
    if unknown:
        raise ValueError('\n\n{} are not chemical symbols: map the tags to symbols with '
                                   'symbols={{tag: symbol}}.\n'.format(unknown))


def pythtb_periodic(n_per):
    '''
    Check that a PythTB model has a periodic direction.

    Raises
    ------
    ValueError
        A finite PythTB model has no KSpace.
    '''
    if n_per < 1:
        raise ValueError('\n\nThe PythTB model has no periodic direction: a KSpace needs one.\n')


def numeric_terms(values, code):
    '''
    Check that the onsite energies and hoppings of a model of *code* are
    numbers (or matrices of numbers).

    Raises
    ------
    ValueError
        Parametric terms are not supported.
    '''
    for v in values:
        if callable(v) or np.asarray(v).dtype.kind not in 'biufc':
            raise ValueError('\n\nThe {} model has parametric terms (strings or functions): '
                                       'give them numbers before importing it.\n'.format(code))


def model_dim(dim):
    '''
    Check the dimension of an imported model.

    Raises
    ------
    ValueError
        The model must have 1 to 3 dimensions.
    '''
    if dim not in (1, 2, 3):
        raise ValueError('\n\nThe model must have 1 to 3 dimensions, not {}.\n'.format(dim))


def spin_orbitals(n, spin):
    '''
    Check that *n* orbitals can be the spin components of sites.

    Raises
    ------
    ValueError
        A spinful model needs an even number of orbitals.
    '''
    if n < 1 or (spin and n % 2):
        raise ValueError('\n\nA model of {} orbitals cannot be imported{}.\n'.format(
            n, ' with spin=True: it needs an even number' if spin else ''))


def qsymm_coefficient(number):
    '''
    Check that a coefficient of a qsymm model is a number.

    Raises
    ------
    ValueError
        Every symbol needs a value in *params*.
    '''
    if getattr(number, 'free_symbols', None):
        raise ValueError('\n\nThe coefficient {} of the qsymm model needs values in params.\n'.format(number))


def qsymm_model(vectors, mats, dim, norb):
    '''
    Check the bond vectors and matrices of a qsymm model against a lattice.

    Raises
    ------
    ValueError
        The model must have terms, of the dimension and the number of orbitals of the lattice.
    '''
    if not mats or any(len(d) != dim for d in vectors) or any(m.shape != (norb, norb) for m in mats):
        raise ValueError('\n\nThe qsymm model must have terms, in the {} dimension(s) of the lattice '
                         'and with its {} orbital(s) (see spin).\n'.format(dim, norb))


def lattice_bonds(cells):
    '''
    Check that the bond vectors of a qsymm model join sites of the lattice.

    Raises
    ------
    ValueError
        *cells*, the lattice vectors of the bonds, must be integers.
    '''
    if np.abs(cells - np.rint(cells)).max(initial=0.) > ATOL:
        raise ValueError('\n\nA bond vector of the qsymm model joins no pair of sites of the lattice: '
                         'check the primitive vectors and the positions.\n')


def pybinding_aliases(unique):
    '''
    Check that a pybinding lattice has no sublattice aliases.

    Raises
    ------
    ValueError
        Sublattice aliases are not supported.
    '''
    if not all(unique):
        raise ValueError('\n\nThe pybinding lattice has sublattice aliases, which tbkit does '
                                   'not import.\n')


def pybinding_spin(sizes):
    '''
    Check that every sublattice has two orbitals, for spin=True.

    Raises
    ------
    ValueError
        spin=True needs two orbitals per sublattice.
    '''
    if any(n != 2 for n in sizes):
        raise ValueError('\n\nspin=True needs every sublattice to have 2 orbitals '
                                   '(they have {}).\n'.format(sizes))


def kwant_ham(n_ham, n_sites):
    '''
    Check that a System's Hamiltonian is built, before exporting it.

    Raises
    ------
    ValueError
        Call get_ham first.
    '''
    if n_ham != n_sites:
        raise ValueError('\n\nThe System has no Hamiltonian of its {} sites: call get_ham first.\n'
                                   .format(n_sites))


def hermitian_matrix(ham, leads=(), tol=1e-12):
    '''
    Check that a sparse Hamiltonian, and the leads (h0, v, coupling,
    sites) attached to it, are Hermitian.

    Raises
    ------
    ValueError
        The Hamiltonian must be Hermitian.
    '''
    dev = abs(ham - ham.conj().T).max() if ham.nnz else 0.
    dev = max([dev] + [float(np.abs(h0 - h0.conj().T).max()) for h0, *_ in leads])
    if dev > tol:
        raise ValueError('\n\nKwant needs a Hermitian Hamiltonian (largest deviation {:.3g}).\n'
                                   .format(dev))


def kwant_finite(fsys):
    '''
    Check that an object is a finalized, finite Kwant system.

    Raises
    ------
    TypeError
        Not a finalized finite Kwant system.
    '''
    if not (hasattr(fsys, 'hamiltonian_submatrix') and hasattr(fsys, 'sites')) \
            or hasattr(fsys, 'cell_size'):
        raise TypeError('\n\nExpected a finalized, finite Kwant system '
                                  '(builder.finalized(), not a lead); for a Builder use from_kwant_builder.\n')


def kwant_builder(builder):
    '''
    Check that an object is a Kwant ``Builder`` with sites.

    Raises
    ------
    TypeError
        Not a Kwant Builder.
    ValueError
        The Builder has no site.
    '''
    if not all(hasattr(builder, name) for name in ('site_value_pairs', 'hopping_value_pairs', 'symmetry', 'leads')):
        raise TypeError('\n\nExpected a kwant.Builder (for a finalized system, use from_kwant).\n')
    if not any(True for _ in builder.sites()):
        raise ValueError('\n\nThe Kwant Builder has no site.\n')


def kwant_params(names, params):
    '''
    Check the parameters given to the value functions of a Kwant ``Builder``.

    Raises
    ------
    TypeError
        Parameter params is a dictionary.
    ValueError
        A parameter of a value function has no value.
    '''
    if not isinstance(params, dict):
        raise TypeError('\n\nParameter params must be a dictionary.\n')
    missing = [name for name in names if name not in params]
    if missing:
        raise ValueError('\n\nThe value functions of the Kwant Builder need the parameters {}: '
                                   'give them in params.\n'.format(missing))


def kwant_block(shape, norbs):
    '''
    Check the shape of a value of a Kwant ``Builder``.

    Raises
    ------
    ValueError
        The value does not match the orbitals of its sites.
    '''
    if tuple(shape) != tuple(norbs):
        raise ValueError('\n\nA value of the Kwant Builder has shape {}, but its sites have {} orbitals.\n'
                                   .format(tuple(shape), tuple(norbs)))


def kwant_crystal(dim, space_dim, norbs, spin):
    '''
    Check that a periodic Kwant ``Builder`` fits a KSpace.

    Raises
    ------
    ValueError
        More than three dimensions, or *spin* without two orbitals per site.
    '''
    if dim > 3 or space_dim > 3:
        raise ValueError('\n\nA KSpace has at most three dimensions.\n')
    if spin and np.any(np.asarray(norbs) != 2):
        raise ValueError('\n\nspin=True needs two orbitals on every site of the Kwant Builder.\n')


def kwant_finite_spin(spin):
    '''
    Check that *spin* is not asked of a finite Kwant ``Builder``.

    Raises
    ------
    ValueError
        Parameter spin is for a Builder with a translational symmetry.
    '''
    if spin:
        raise ValueError('\n\nspin=True is for a Kwant Builder with a translational symmetry: the rows of a '
                                   'Transport are orbitals already.\n')


def kwant_lead(lead):
    '''
    Check that a lead of a Kwant ``Builder`` is itself a Builder.

    Raises
    ------
    ValueError
        A self-energy or modes lead has no Hamiltonian to import.
    '''
    if not hasattr(lead, 'builder'):
        raise ValueError('\n\nOnly the leads built from a Kwant Builder can be imported, not a {}.\n'
                                   .format(type(lead).__name__))


def kwant_lead_range(domains):
    '''
    Check that a Kwant lead only couples neighbouring cells.

    Raises
    ------
    ValueError
        The lead has hoppings beyond the next cell.
    '''
    if max(abs(d) for d in domains) > 1:
        raise ValueError('\n\nThe Kwant lead has hoppings beyond the next cell: double its period.\n')


def kwant_interface(touching, expected, domains):
    '''
    Check the interface of a Kwant lead: one device site for each lead site
    coupled to the next cell, all in one cell of the lead.

    Raises
    ------
    ValueError
        The interface does not match the lead.
    '''
    if list(touching) != list(expected) or len(domains) != 1:
        raise ValueError('\n\nThe interface of a Kwant lead must be one cell of the sites that the lead '
                                   'couples to its next cell (as Builder.attach_lead gives).\n')


def kwant_orbitals(n_orbitals, n_ham):
    '''
    Check that the orbitals of a Kwant system match its Hamiltonian.

    Raises
    ------
    ValueError
        Set norbs on the site families.
    '''
    if n_orbitals != n_ham:
        raise ValueError('\n\nThe Kwant system has {} orbitals for {} sites: set norbs on its '
                                   'site families.\n'.format(n_ham, n_orbitals))


def spinless(spin):
    '''
    Check that a KSpace model has no spin.

    Raises
    ------
    ValueError
        This needs a spinless model.
    '''
    if spin:
        raise ValueError('\n\nThis needs a spinless model (spin=False): the System it is '
                                   'attached to has one orbital per site.\n')
# HIGHER-ORDER TOPOLOGY, MOIRE SUPERCELLS, SELF-CONSISTENT INTERACTIONS
####################################


def wannier_gap(nu, sector, tol=1e-4):
    '''
    Check that a Wannier sector is separated from the other Wannier bands
    over the mesh (*nu*, shape (n1, n2, nb), sorted at each k): at every k,
    the smallest distance on the circle between a Wannier band of the
    sector and one outside it (the Wannier gap) exceeds *tol*, and the
    Wannier bands of the sector change between neighbouring k-points by
    less than the smallest gap (otherwise two Wannier bands crossed between
    them, or the sector wrapped around the circle).

    Raises
    ------
    ValueError
        The Wannier sector is not separated by a Wannier gap.
    '''
    nu = np.asarray(nu)
    rest = [n for n in range(nu.shape[-1]) if n not in sector]
    if not rest:
        return

    def circ(d):
        d = np.abs(d) % 1.
        return np.minimum(d, 1. - d)
    gap = np.min(circ(nu[..., sector][..., :, None] - nu[..., rest][..., None, :]))
    jump = max(np.max(circ(nu[..., sector] - np.roll(nu[..., sector], 1, axis=a)))
                     for a in range(nu.ndim - 1))
    if gap < tol or jump >= gap:
        raise ValueError('\n\nThe Wannier sector is not separated from the other Wannier '
                                    'bands by a Wannier gap (smallest distance {:.2e}, largest '
                                    'step {:.2e}).\n'.format(gap, jump))


def supercell_matrix(mat, dim):
    '''
    Check a supercell matrix: integers, shape (dim, dim), nonzero determinant.

    Raises
    ------
    TypeError
        The supercell matrix must contain integers.
    ValueError
        The supercell matrix must be (dim, dim), with a nonzero determinant.
    '''
    if mat.shape != (dim, dim):
        raise ValueError('\n\nThe supercell matrix must have the shape ({0}, {0}).\n'.format(dim))
    if not np.issubdtype(mat.dtype, np.integer):
        raise TypeError('\n\nThe supercell matrix must contain integers.\n')
    if round(abs(np.linalg.det(mat))) == 0:
        raise ValueError('\n\nThe supercell matrix must have a nonzero determinant.\n')


def supercell_model(sc, cls):
    '''
    Check that *sc* is a supercell (made by *moire.supercell*).

    Raises
    ------
    TypeError
        Parameter sc must be a SupercellKSpace instance.
    '''
    if not isinstance(sc, cls):
        raise TypeError('\n\nParameter sc must be a SupercellKSpace instance '
                                  '(see tbkit.moire.supercell).\n')


def bond_vectors(d):
    '''
    Check bond vectors: shape (n, 3), none of zero length.

    Raises
    ------
    ValueError
        Bond vectors must have the shape (n, 3) and a nonzero length.
    '''
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError('\n\nThe bond vectors must have the shape (n, 3).\n')
    if np.any(np.linalg.norm(d, axis=1) == 0):
        raise ValueError('\n\nThe bond vectors must have a nonzero length.\n')


def twist_lattice(lattice):
    '''
    Check the layer lattice of a twisted bilayer.

    Raises
    ------
    ValueError
        Parameter lattice must be "honeycomb" or "square".
    '''
    if lattice not in ('honeycomb', 'square'):
        raise ValueError('\n\nParameter lattice must be "honeycomb" or "square".\n')


def commensurate(moire_1, moire_2):
    '''
    Check that the moire vectors of the two layers coincide.

    Raises
    ------
    ValueError
        The two layers do not share the moire cell.
    '''
    if not np.allclose(moire_1, moire_2, atol=1e-9 * max(1., np.abs(moire_1).max())):
        raise ValueError('\n\nThe two layers do not share the moire cell.\n')


def hopping_values(t, n):
    '''
    Check the output of a hopping function: n values.

    Raises
    ------
    ValueError
        The hopping function must return one value per bond vector.
    '''
    if np.shape(t) != (n,):
        raise ValueError('\n\nThe hopping function must return one value per bond vector, '
                                    'shape ({},).\n'.format(n))


def even_dimension(n):
    '''
    Check that a spinful matrix has an even dimension (two spins per site).

    Raises
    ------
    ValueError
        A spinful Hamiltonian must have an even dimension.
    '''
    if n % 2:
        raise ValueError('\n\nA spinful Hamiltonian must have an even dimension '
                                    '(rows site-major, spin up then down).\n')


def magnetization(mag, n):
    '''
    Check initial moments: a real array of shape (n, 3).

    Raises
    ------
    ValueError
        Parameter magnetization must have the shape (n, 3).
    '''
    if mag.shape != (n, 3):
        raise ValueError('\n\nParameter magnetization must have the shape ({}, 3).\n'.format(n))


def spinless_model(spin):
    '''
    Check that a KSpace model is spinless (*KSpace.with_spin*).

    Raises
    ------
    ValueError
        The model is already spinful.
    '''
    if spin:
        raise ValueError('\n\nThe model is already spinful (spin=True).\n')


def partial_filling(n_electrons, capacity):
    '''
    Check that a Fermi level exists at a finite temperature.

    Raises
    ------
    ValueError
        At a finite temperature, n_electrons must be larger than 0 and smaller than capacity.
    '''
    if not 0 < n_electrons < capacity:
        raise ValueError('\n\nAt a finite temperature, n_electrons must be larger than 0 and smaller '
                                    'than {:g} (the number of states).\n'.format(capacity))


def mesh_electrons(n_electrons, n_k):
    '''
    Check that a k-mesh holds a whole number of electrons (zero temperature).

    Raises
    ------
    ValueError
        At zero temperature, n_electrons times the number of k-points must be an integer.
    '''
    total = n_electrons * n_k
    if abs(total - round(total)) > 1e-8 * max(1., total):
        raise ValueError('\n\nAt zero temperature, n_electrons times the number of k-points ({}) '
                                    'must be an integer: choose a commensurate mesh, or a small '
                                    'temperature.\n'.format(n_k))


def spinless_interaction(U, spin):
    '''
    Check the onsite repulsion of a spinless model: zero (Pauli principle).

    Raises
    ------
    ValueError
        A spinless model has no onsite repulsion.
    '''
    if not spin and np.any(U):
        raise ValueError('\n\nThe onsite repulsion U acts between two spins: the model must have '
                                    'spin=True (see KSpace.with_spin).\n')


def bond_interactions(V, n_sites, ndim):
    '''
    Check the interactions of *meanfield.hartree_fock* between the sites:
    a list in the explicit form of *KSpace.set_hopping*, of finite real numbers.

    Raises
    ------
    TypeError
        "t" must be a real number.
    ValueError
        "t" must be finite.
    '''
    set_hopping_kspace(V, n_sites, ndim)
    for dic in V:
        real_number(dic['t'], 'V: "t"')
        if not np.isfinite(dic['t']):
            raise ValueError('\n\nParameter V: "t" must be finite.\n')


def start_model(start, ks):
    '''
    Check the starting model of *meanfield.hartree_fock*: the orbitals of *ks*.

    Raises
    ------
    ValueError
        Parameter start must have the sites, dimension and spin of ks.
    '''
    if (start.n_sites, start.dim, start.spin) != (ks.n_sites, ks.dim, ks.spin):
        raise ValueError('\n\nParameter start must have the sites, dimension and spin of ks.\n')


def one_start(start, others):
    '''
    Check that *start* is the only starting value.

    Raises
    ------
    ValueError
        Give either start, or density and magnetization.
    '''
    if start is not None and any(other is not None for other in others):
        raise ValueError('\n\nGive either start, or density and magnetization, not both.\n')


def spin_magnetization(spin):
    '''
    Check that a model has the spin that a magnetization needs.

    Raises
    ------
    ValueError
        A spinless model has no magnetization.
    '''
    if not spin:
        raise ValueError('\n\nA spinless model has no magnetization.\n')


def screening(screening):
    '''
    Check the screening of *meanfield.screened_coulomb*.

    Raises
    ------
    ValueError
        Parameter screening must be "yukawa" or "gates".
    '''
    if screening not in ('yukawa', 'gates'):
        raise ValueError('\n\nParameter screening must be "yukawa" or "gates".\n')


def distinct_sites(dist):
    '''
    Check that no two sites are at the same position (a Coulomb interaction).

    Raises
    ------
    ValueError
        Two sites are at the same position.
    '''
    if np.any(dist < ATOL):
        raise ValueError('\n\nTwo sites are at the same position, where the Coulomb interaction '
                                    'diverges: give their interaction explicitly, in V.\n')


def interaction(V, n):
    '''
    Check an attractive interaction: a positive number, or n non-negative numbers.

    Raises
    ------
    ValueError
        The interaction must be positive (or n non-negative values).
    '''
    V = np.asarray(V, dtype='f8')
    if V.ndim == 0:
        positive_real(float(V), 'V')
        return
    if V.shape != (n,) or np.any(V < 0):
        raise ValueError('\n\nParameter V must be a positive number, or {} non-negative '
                                    'numbers (one per site).\n'.format(n))


def pairing_amplitudes(delta, n, var_name='delta0'):
    '''
    Check pairing amplitudes: a number, or n numbers.

    Raises
    ------
    ValueError
        Parameter *var_name* must be a number or n numbers.
    '''
    if np.ndim(delta) == 0:
        number(delta, var_name)
        return
    if np.shape(delta) != (n,):
        raise ValueError('\n\nParameter {} must be a number, or {} numbers '
                                    '(one per site).\n'.format(var_name, n))


def spin_up_model(spin):
    '''
    Check that a KSpace model is spinless (the spin-up electrons).

    Raises
    ------
    ValueError
        This needs the spinless spin-up model.
    '''
    if spin:
        raise ValueError('\n\nThis needs a spinless model (spin=False): the spin-up '
                                   'electrons, whose time-reversed partners are the spin-down ones.\n')
# OPTICAL RESPONSE AND TRANSPORT (tbkit.optics, tbkit.transport)
####################################


def frequencies(omega, var_name):
    '''
    Check photon energies (or energies): a real number, or a non-empty
    array of finite real numbers.

    Raises
    ------
    TypeError
        Parameter must be a real number or an array of real numbers.
    ValueError
        Parameter must contain at least one finite number.
    '''
    arr = np.asarray(omega)
    if arr.dtype.kind not in 'iuf':
        raise TypeError('\n\nParameter {} must be a real number or an array '
                                  'of real numbers.\n'.format(var_name))
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError('\n\nParameter {} must contain at least one finite '
                                    'number.\n'.format(var_name))


def rpa_arrays(chi0, interaction):
    '''
    Check the response and the interaction of *screening.rpa*.

    Raises
    ------
    TypeError
        Parameters must be numbers.
    ValueError
        Parameter chi0 must be of shape (..., norb, norb).
    ValueError
        Parameter interaction must be a number or a matrix in the orbitals.
    '''
    chi0, interaction = np.asarray(chi0), np.asarray(interaction)
    if chi0.dtype.kind not in 'iufc' or interaction.dtype.kind not in 'iufc':
        raise TypeError('\n\nParameters chi0 and interaction must be arrays of numbers.\n')
    if chi0.ndim < 2 or chi0.shape[-1] != chi0.shape[-2]:
        raise ValueError('\n\nParameter chi0 must be of shape (..., norb, norb): use '
                         'lindhard(..., orbitals=True).\n')
    if interaction.ndim:
        try:
            fits = interaction.ndim > 1 and (np.broadcast_shapes(chi0.shape, interaction.shape) == chi0.shape
                                             and interaction.shape[-2:] == chi0.shape[-2:])
        except ValueError:
            fits = False
        if not fits:
            raise ValueError('\n\nParameter interaction must be a number, or an array of matrices '
                             'that broadcasts to the shape of chi0.\n')


def screened_interaction(interaction, dim):
    '''
    Check the interaction of *screening.dielectric_function*.

    Raises
    ------
    TypeError
        Parameter interaction must be a real number or a function.
    ValueError
        Parameter interaction must be positive, and a function in 1D.
    '''
    if callable(interaction):
        return
    positive_real(interaction, 'interaction')
    if dim == 1:
        raise ValueError('\n\nParameter interaction must be a function V(|q|) for a 1D model: the '
                         'Coulomb interaction of a wire depends on its thickness.\n')


def nonzero_wave_vectors(modulus):
    '''
    Check that no wave vector is zero, where the Coulomb interaction diverges.

    Raises
    ------
    ValueError
        Parameter q must not be zero.
    '''
    if np.any(np.asarray(modulus) < 1e-12):
        raise ValueError('\n\nParameter q must not be zero, where the Coulomb interaction diverges.\n')


def plasmon_arrays(omega, epsilon):
    '''
    Check the frequencies and the dielectric function of
    *screening.plasmon_energies*.

    Raises
    ------
    TypeError
        Parameter omega must be real, and epsilon an array of numbers.
    ValueError
        Parameter omega must be 1D and increasing, and epsilon of shape
        (nw,) or (nq, nw).
    '''
    frequencies(omega, 'omega')
    omega, epsilon = np.asarray(omega), np.asarray(epsilon)
    if epsilon.dtype.kind not in 'iufc':
        raise TypeError('\n\nParameter epsilon must be an array of numbers.\n')
    if omega.ndim != 1 or len(omega) < 2 or np.any(np.diff(omega) <= 0):
        raise ValueError('\n\nParameter omega must be a 1D array of increasing frequencies.\n')
    if epsilon.ndim not in (1, 2) or epsilon.shape[-1] != len(omega):
        raise ValueError('\n\nParameter epsilon must be of shape ({0},) or (nq, {0}).\n'.format(len(omega)))


def impurity_strength(strength):
    '''
    Check the onsite energy of an impurity: nonzero, possibly infinite.

    Raises
    ------
    TypeError
        Parameter strength must be a real number.
    ValueError
        Parameter strength must not be zero or NaN.
    '''
    real_number(strength, 'strength')
    if strength == 0 or np.isnan(strength):
        raise ValueError('\n\nParameter strength must be a nonzero number (np.inf for a vacancy).\n')


def ldos_map(delta, dim, norb):
    '''
    Check a local density of states resolved by cell and orbital.

    Raises
    ------
    ValueError
        Parameter delta must be a numerical array of shape (..., n1, ..., norb).
    '''
    if delta.dtype.kind not in 'iuf' or delta.ndim < dim + 1 or delta.shape[-1] != norb or delta.size == 0:
        raise ValueError('\n\nParameter delta must be a real array whose last axes are the {} '
                         'direction(s) of the lattice and the {} orbital(s).\n'.format(dim, norb))


def on_mesh(fits):
    '''
    Check that wave vectors belong to a mesh.

    Raises
    ------
    ValueError
        Parameter q must be on the mesh.
    '''
    if not fits:
        raise ValueError('\n\nParameter q must be on the mesh of the cells of delta: integer '
                         'combinations of rec_vec_k[i]/n_i.\n')


def optical_part(part):
    '''
    Check the part of *kpm.optical_conductivity* to return.

    Raises
    ------
    ValueError
        Parameter part must be "real", "imag" or "complex".
    '''
    if part not in ('real', 'imag', 'complex'):
        raise ValueError('\n\nParameter part must be "real", "imag" or "complex".\n')


def cartesian_axes(axes, space_dim, var_name='component', length=None):
    '''
    Check a string of Cartesian axes ('x', 'y', 'z', within the space
    dimension), for the derivatives of *KSpace.finite_derivatives* and the
    components of *kpm.nonlinear_optical_conductivity*.

    Raises
    ------
    TypeError
        Parameter must be a string.
    ValueError
        Parameter must be letters among the axes (*length* of them if given).
    '''
    if not isinstance(axes, str):
        raise TypeError('\n\nParameter {} must be a string.\n'.format(var_name))
    letters = 'xyz'[:space_dim]
    if not axes or any(c not in letters for c in axes) or (length is not None and len(axes) != length):
        raise ValueError('\n\nParameter {} must be a string of {} letters among '
                                    "'{}'.\n".format(var_name, length or 'one or more', letters))


def nonlinear_derivatives(derivatives, keys, n):
    '''
    Check the derivatives of the Hamiltonian given to
    *kpm.nonlinear_optical_conductivity*: a dict holding every key in
    *keys*, each a (n, n) matrix.

    Raises
    ------
    TypeError
        Parameter derivatives must be a dict.
    ValueError
        Parameter derivatives must hold the derivative along each key.
    '''
    if not isinstance(derivatives, dict):
        raise TypeError('\n\nParameter derivatives must be a dict (see KSpace.finite_derivatives).\n')
    missing = [k for k in keys if k not in derivatives]
    if missing:
        raise ValueError('\n\nParameter derivatives lacks the derivatives {} (see '
                                    'KSpace.finite_derivatives).\n'.format(missing))
    for k in keys:
        velocity(derivatives[k], n, "derivatives['{}']".format(k))


def nonzero_frequencies(omega, var_name):
    '''
    Check that the frequencies of a nonlinear response are finite and
    nonzero (the velocity gauge divides by them).

    Raises
    ------
    ValueError
        Parameter must be nonzero.
    '''
    frequencies(omega, var_name)
    if np.any(np.asarray(omega) == 0):
        raise ValueError('\n\nParameter {} must be nonzero.\n'.format(var_name))


def tensor_component(component, order):
    '''
    Check a Cartesian tensor component of a 2D response: a string of
    *order* letters among 'x' and 'y'. Returns the axis indices.

    Raises
    ------
    TypeError
        Parameter component must be a string.
    ValueError
        Parameter component must have order letters among x, y.
    '''
    if not isinstance(component, str):
        raise TypeError('\n\nParameter component must be a string.\n')
    if len(component) != order or any(c not in 'xy' for c in component):
        raise ValueError('\n\nParameter component must be {} letters among '
                                    "'x' and 'y'.\n".format(order))
    return tuple('xy'.index(c) for c in component)


def band_derivatives(en, vel, w):
    '''
    Check the band energies (nk, n), velocities (2, nk, n, n) and second
    derivatives (2, 2, nk, n, n) of *optics.generalized_derivative*.

    Raises
    ------
    ValueError
        Inconsistent shapes.
    '''
    if en.ndim != 2 or vel.shape != (2,) + en.shape + en.shape[-1:] or \
            w.shape != (2,) + vel.shape:
        raise ValueError('\n\nThe shapes must be en (nk, n), vel (2, nk, n, n) and '
                                    'w (2, 2, nk, n, n).\n')


def lead_pair(pair, n_leads, var_name, distinct):
    '''
    Check a pair of lead indices (and, with *distinct*, that they differ).

    Raises
    ------
    TypeError
        Parameter must be a tuple/list of two lead indices.
    ValueError
        No such lead, or the two leads must differ.
    '''
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise TypeError('\n\nParameter {} must be a tuple of two lead indices.\n'.format(var_name))
    for lead in pair:
        lead_index(lead, n_leads)
    if distinct and pair[0] == pair[1]:
        raise ValueError('\n\nThe two leads of parameter {} must differ.\n'.format(var_name))


def site_positions(positions, n_sites):
    '''
    Check site positions: a real array of shape (n_sites, d).

    Raises
    ------
    ValueError
        Parameter positions must have shape (n_sites, d).
    '''
    if positions.ndim != 2 or len(positions) != n_sites:
        raise ValueError('\n\nParameter positions must have shape ({}, d).\n'.format(n_sites))


def site_indices(sites, n_sites):
    '''
    Check that *sites* is a list of indices of device sites.

    Raises
    ------
    ValueError
    '''
    sites = np.asarray(sites)
    if sites.ndim != 1 or not len(sites) or not np.issubdtype(sites.dtype, np.integer) \
            or sites.min() < 0 or sites.max() >= n_sites:
        raise ValueError('\n\nSite indices must be a non-empty list of integers between 0 and {}.\n'
                         .format(n_sites - 1))


def site_operator(op, n_orbitals):
    '''
    Check that *op* is a Hermitian matrix on the orbitals of a site, (m, m) or
    one per site (n_sites, m, m), for a device of *n_orbitals* orbitals.

    Raises
    ------
    ValueError
    '''
    if op.ndim not in (2, 3) or op.shape[-1] != op.shape[-2] or not op.shape[-1] or n_orbitals % op.shape[-1]:
        raise ValueError('\n\nop must have shape (m, m) or (n_sites, m, m), with m the number of orbitals '
                         'per site, a divisor of the {} orbitals of the device.\n'.format(n_orbitals))
    if op.ndim == 3 and len(op) != n_orbitals // op.shape[-1]:
        raise ValueError('\n\nop must have one matrix per site: {} for this device.\n'
                         .format(n_orbitals // op.shape[-1]))
    if not np.allclose(op, np.swapaxes(op, -1, -2).conj()):
        raise ValueError('\n\nop must be Hermitian.\n')


def slices(slices, n_sites):
    '''
    Check a partition of the device sites into non-empty slices.

    Raises
    ------
    TypeError
        Parameter slices must be a list of lists of integers.
    ValueError
        The slices must contain every site exactly once.
    '''
    if not isinstance(slices, list) or not all(
            isinstance(s, (list, tuple)) and len(s) > 0
            and all(isinstance(i, (int, np.integer)) for i in s) for s in slices):
        raise TypeError('\n\nParameter slices must be a list of non-empty lists of integers.\n')
    flat = sorted(int(i) for s in slices for i in s)
    if flat != list(range(n_sites)):
        raise ValueError('\n\nThe slices must contain every site (0 to {}) exactly '
                                    'once.\n'.format(n_sites - 1))


def block_tridiagonal(max_distance):
    '''
    Check that hoppings only couple a slice to itself or to its neighbours.

    Raises
    ------
    ValueError
        Hoppings must connect neighbouring slices only.
    '''
    if max_distance > 1:
        raise ValueError('\n\nThe Hamiltonian couples slices that are not neighbours: '
                                    'use thicker slices.\n')


def lead_tuple(lead):
    '''
    Check a lead given as a tuple (h0, v, coupling).

    Raises
    ------
    TypeError
        A lead must be a tuple (h0, v, coupling).
    '''
    if not isinstance(lead, (tuple, list)) or len(lead) != 3:
        raise TypeError('\n\nA lead must be a tuple (h0, v, coupling).\n')


####################################
# SECTOR CHERN NUMBERS, BDG, BOTT, WEYL
####################################


def hermitian_operator(ops, tol=1e-10):
    '''
    Check that an operator (shape (..., norb, norb)) is Hermitian.

    Raises
    ------
    ValueError
        The operator must be Hermitian.
    '''
    if np.max(np.abs(ops - ops.conj().swapaxes(-1, -2))) > tol:
        raise ValueError('\n\nThe operator must be Hermitian.\n')


def projected_gap(w, tol=1e-6):
    '''
    Check that the projected operator POP (eigenvalues *w*, shape (nk, n),
    sorted) has no eigenvalue near zero, and the same number of negative
    eigenvalues at every k-point; return that number.

    Raises
    ------
    ValueError
        The spectrum of POP must have a gap around zero.
    '''
    n_minus = np.sum(w < 0., axis=1)
    if np.min(np.abs(w)) < tol or np.any(n_minus != n_minus[0]):
        raise ValueError('\n\nThe spectrum of the projected operator POP closes around zero '
                                    '(smallest |eigenvalue| {:.3g}): the two sectors are not '
                                    'defined.\n'.format(float(np.min(np.abs(w)))))
    return int(n_minus[0])


def mirror_square(squares, tol):
    '''
    Check that a mirror operator squares to +1 or -1 (*squares*, shape
    (..., norb, norb)); return the sign.

    Raises
    ------
    ValueError
        The mirror operator must square to +1 or -1.
    '''
    sign = np.sign(squares[0, 0, 0].real)
    eye = np.eye(squares.shape[-1])
    if sign == 0 or np.max(np.abs(squares - sign * eye)) > tol:
        raise ValueError('\n\nThe mirror operator must be unitary and square to +1 or -1.\n')
    return int(sign)


def commutes(err, tol):
    '''
    Check that an operator commutes with H(k) on the plane (*err*: largest
    entry of the commutator).

    Raises
    ------
    ValueError
        The operator does not commute with H(k) on this plane.
    '''
    if err > tol:
        raise ValueError('\n\nThe mirror operator does not commute with H(k) on this plane '
                                    '(largest commutator entry {:.3g}): choose a '
                                    'mirror-invariant plane.\n'.format(err))


def strong_index(strong):
    '''
    Check that the strong Z2 index comes out the same from the three pairs
    of time-reversal-invariant planes.

    Raises
    ------
    ValueError
        The six Z2 invariants are inconsistent.
    '''
    if len(set(int(s) for s in strong)) != 1:
        raise ValueError('\n\nThe six planar Z2 invariants give different strong indices: '
                                    'increase nk or nk_perp (or the bands are not gapped).\n')


def region(region, n):
    '''
    Check a region: a non-empty list of distinct indices between 0 and n-1.

    Raises
    ------
    TypeError
        Parameter region must be a non-empty list of integers.
    ValueError
        Parameter region must hold distinct indices between 0 and n-1.
    '''
    if not isinstance(region, list) or not region or \
            not all(isinstance(i, (int, np.integer)) for i in region):
        raise TypeError('\n\nParameter region must be a non-empty list of integers.\n')
    if len(set(region)) != len(region) or not all(0 <= i < n for i in region):
        raise ValueError('\n\nParameter region must hold distinct indices between 0 and '
                                    '{}.\n'.format(n - 1))


def torus_cell(cell, d):
    '''
    Check the two vectors spanning a torus: shape (2, d), linearly independent.

    Raises
    ------
    ValueError
        Parameter cell must hold two independent vectors of d components.
    '''
    if cell.shape != (2, d) or np.linalg.matrix_rank(cell) < 2:
        raise ValueError('\n\nParameter cell must hold two linearly independent vectors '
                                    'of {} components.\n'.format(d))


def band_below_top(n, norb):
    '''
    Check that a band has a band above it.

    Raises
    ------
    ValueError
        The highest band of bands must not be the top band.
    '''
    if n >= norb - 1:
        raise ValueError('\n\nThe highest band of bands must have a band above it.\n')


def antisymmetric(a, tol=1e-10):
    '''
    Check that a matrix is antisymmetric.

    Raises
    ------
    ValueError
        The matrix must be antisymmetric.
    '''
    if np.max(np.abs(a + a.T), initial=0.) > tol:
        raise ValueError('\n\nThe matrix must be antisymmetric.\n')


def bdg_orbitals(norb):
    '''
    Check that a BdG model has an even number of orbitals (particles, then holes).

    Raises
    ------
    ValueError
        A BdG model must have an even number of orbitals.
    '''
    if norb % 2:
        raise ValueError('\n\nA BdG model must have an even number of orbitals '
                                    '(particles, then holes).\n')


def majorana_form(a, tol=1e-8):
    '''
    Check that the Majorana form -i U H U^dagger of a BdG Hamiltonian at a
    time-reversal-invariant momentum is real (particle-hole symmetry).

    Raises
    ------
    ValueError
        The model is not particle-hole symmetric.
    '''
    if np.max(np.abs(a.imag)) > tol:
        raise ValueError('\n\nThe model is not particle-hole symmetric in the BdG basis '
                                    '(particles, then holes; see bdg.bdg_kspace).\n')


def gapped_trim(pf, tol=1e-12):
    '''
    Check that a Pfaffian is nonzero (the BdG gap is open at the momentum).

    Raises
    ------
    ValueError
        The gap closes at a time-reversal-invariant momentum.
    '''
    if abs(pf) < tol:
        raise ValueError('\n\nThe gap closes at a time-reversal-invariant momentum: the '
                                    'Majorana number is not defined.\n')


####################################
# PERIODIC BOUNDARIES (SYSTEM)
####################################


def periodic(periodic, dim):
    '''
    Check parameter *periodic* of *System*: a boolean, or a tuple of *dim*
    booleans (one per primitive vector); return the tuple.

    Raises
    ------
    TypeError
        Parameter periodic must be a bool or a tuple of bools.
    ValueError
        Parameter periodic must have one entry per primitive vector.
    '''
    if isinstance(periodic, bool):
        return (periodic,) * dim
    if not isinstance(periodic, tuple) or not all(isinstance(p, bool) for p in periodic):
        raise TypeError('\n\nParameter periodic must be a bool or a tuple of bools.\n')
    if len(periodic) != dim:
        raise ValueError('\n\nParameter periodic must have one entry per primitive vector '
                                    '({}).\n'.format(dim))
    return periodic


def torus_lattice(n1):
    '''
    Check that the lattice of a periodic System comes from *get_lattice*.

    Raises
    ------
    ValueError
        Periodic boundaries need lat.get_lattice first.
    '''
    if n1 == 0:
        raise ValueError('\n\nPeriodic boundaries wrap the n1 x n2 (x n3) cells of '
                                    'lat.get_lattice: call it first.\n')


def torus_size(dist, period, n):
    '''
    Check that bonds of length *dist* (order *n*) reach less than half-way
    around the torus (shortest period *period*), so that each one has a
    single shortest image.

    Raises
    ------
    ValueError
        The torus is too small for this neighbour order.
    '''
    if 2 * dist >= period - ATOL:
        raise ValueError('\n\nThe torus is too small for the neighbours of order {}: their '
                                    'length {:.3f} reaches half-way around it (shortest period '
                                    '{:.3f}). Use more cells.\n'.format(n, dist, period))


def not_periodic(periodic, method):
    '''
    Check that a System has open boundaries.

    Raises
    ------
    ValueError
        The method needs open boundaries.
    '''
    if any(periodic):
        raise ValueError('\n\n{} needs open boundaries (periodic=False); on a torus, see '
                                    'System.get_bott_index and set_peierls_phase.\n'.format(method))


def torus_2d(periodic):
    '''
    Check that a System is a 2D torus (periodic along two primitive vectors).

    Raises
    ------
    ValueError
        This calculation needs a 2D lattice periodic along both vectors.
    '''
    if len(periodic) != 2 or not all(periodic):
        raise ValueError('\n\nThis calculation needs a 2D lattice with periodic boundaries '
                                    'along both primitive vectors (periodic=True).\n')


####################################
# ANALYSIS AND PLOTTING (projections, contours, k-paths)
####################################


def projector(proj, norb, tags):
    '''
    Check parameter *projector* of *kspace.band_weights*: an orbital index,
    a non-empty list of distinct orbital indices, a sublattice tag, or a
    (norb, norb) Hermitian matrix.

    Raises
    ------
    TypeError
        Parameter projector must be an orbital index, a list of them, a tag or a matrix.
    ValueError
        Orbital indices must be distinct and between 0 and norb-1.
    ValueError
        Parameter projector must be a tag of the unit cell.
    ValueError
        The operator must be a (norb, norb) Hermitian matrix.
    '''
    if isinstance(proj, str):
        if proj not in tags:
            raise ValueError('\n\nParameter projector must be a tag of the unit cell: '
                                        '{}.\n'.format(sorted(set(tags))))
        return
    if isinstance(proj, np.ndarray) and proj.ndim == 2:
        operator(proj, norb)
        hermitian_operator(proj)
        return
    if isinstance(proj, int):
        proj = [proj]
    if not isinstance(proj, list) or not proj or not all(isinstance(p, int) for p in proj):
        raise TypeError('\n\nParameter projector must be an orbital index, a list of '
                                   'orbital indices, a sublattice tag or a (norb, norb) matrix.\n')
    if len(set(proj)) != len(proj) or not all(0 <= p < norb for p in proj):
        raise ValueError('\n\nOrbital indices must be distinct and between 0 and '
                                    '{}.\n'.format(norb - 1))


def band_weights(weights, shape):
    '''
    Check parameter *weights* of *kspace.plot_bands*: real values, one per
    band and k-point of the stored band structure.

    Raises
    ------
    ValueError
        Parameter weights must be a real array of the shape of the bands.
    '''
    weights = np.asarray(weights)
    if weights.shape != shape or np.iscomplexobj(weights) or not np.all(np.isfinite(weights)):
        raise ValueError('\n\nParameter weights must be a finite real array of shape {}, '
                                    'the shape of the bands (see band_weights).\n'.format(shape))


def weight_style(style):
    '''
    Check parameter *style* of *kspace.plot_bands*.

    Raises
    ------
    ValueError
        Parameter style must be "color" or "size".
    '''
    if style not in ('color', 'size'):
        raise ValueError('\n\nParameter style must be "color" or "size".\n')


def contour_found(n_elements, energy):
    '''
    Check that a band crosses the energy of a constant-energy contour.

    Raises
    ------
    ValueError
        The band does not cross the energy.
    '''
    if n_elements == 0:
        raise ValueError('\n\nThe band does not cross the energy {}: there is no '
                                    'constant-energy contour.\n'.format(energy))


def cubic_path(points, names, axes):
    '''
    Check the parameters of *kspace.cubic_path*.

    Raises
    ------
    TypeError
        Parameter points must be a dictionary.
    ValueError
        Each point must have 3 real coordinates.
    ValueError
        Parameter names must list at least two keys of points.
    ValueError
        Parameter axes must be 3 orthonormal rows.
    '''
    if not isinstance(points, dict):
        raise TypeError('\n\nParameter points must be a dictionary (label: point).\n')
    for key, point in points.items():
        point = np.asarray(point)
        if point.shape != (3,) or not np.isrealobj(point) or not np.all(np.isfinite(point)):
            raise ValueError('\n\nPoint {} must have 3 real coordinates.\n'.format(key))
    if (not isinstance(names, (list, tuple)) or len(names) < 2
            or any(n not in points for n in names)):
        raise ValueError('\n\nParameter names must list at least two keys of points.\n')
    if axes is not None:
        axes = np.asarray(axes)
        if axes.shape != (3, 3) or not np.isrealobj(axes) or not np.allclose(axes @ axes.T, np.eye(3)):
            raise ValueError('\n\nParameter axes must be 3 orthonormal rows (shape (3, 3)).\n')


def bravais_lattice(kind, dim):
    '''
    Check that *kspace.high_symmetry_path* recognized the Bravais lattice.

    Raises
    ------
    ValueError
        No standard path for this lattice.
    '''
    if kind is None:
        raise ValueError('\n\nNo standard high-symmetry path for this {}D lattice: '
                                    'high_symmetry_path knows the 1D and 2D Bravais lattices, '
                                    'and the simple cubic, fcc, bcc, simple tetragonal and '
                                    'hexagonal ones in 3D. Pass the k-points to k_path '
                                    'directly.\n'.format(dim))


###############################
# CONTINUUM DISCRETIZATION
###############################


def sympy_module(module):
    '''
    Check that sympy, the optional dependency of *tbkit.continuum*, is installed.

    Raises
    ------
    ImportError
        sympy is not installed.
    '''
    if module is None:
        raise ImportError('\n\ntbkit.continuum needs sympy: pip install "tbkit[continuum]".\n')


def continuum_type(ham, types):
    '''
    Check the type of the Hamiltonian of *continuum.discretize*.

    Raises
    ------
    TypeError
        The Hamiltonian must be a string, a sympy expression
        or a sympy Matrix.
    '''
    if not isinstance(ham, types):
        raise TypeError('\n\nParameter hamiltonian must be a string, a sympy expression '
                                'or a sympy Matrix.\n')


def continuum_parsed(error, string):
    '''
    Check that the string Hamiltonian of *continuum.discretize* was parsed.

    Raises
    ------
    ValueError
        The string is not a valid expression.
    '''
    if error is not None:
        raise ValueError('\n\nParameter hamiltonian {!r} is not a valid sympy expression '
                                 '({}: {}).\n'.format(string, type(error).__name__, error))


def continuum_square(shape):
    '''
    Check that the Hamiltonian of *continuum.discretize* is a square matrix.

    Raises
    ------
    ValueError
        The Hamiltonian must be a square matrix.
    '''
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0:
        raise ValueError('\n\nParameter hamiltonian must be a scalar or a square matrix '
                                 '(shape {}).\n'.format(shape))


def continuum_symbols(names):
    '''
    Check the free symbols of the Hamiltonian of *continuum.discretize*:
    no position (the model is translation invariant), no symbol named
    like the grid spacing *a*, and parameter names that can be passed as
    keyword arguments.

    Raises
    ------
    ValueError
        x, y, z are not supported.
    ValueError
        a is reserved for the grid spacing.
    ValueError
        Parameter names must be Python identifiers.
    '''
    position = sorted(names & {'x', 'y', 'z'})
    if position:
        raise ValueError('\n\nThe Hamiltonian depends on the position ({}): only translation-'
                                 'invariant continuum models (constant coefficients) can be '
                                 'discretized into a KSpace.\n'.format(', '.join(position)))
    if 'a' in names:
        raise ValueError('\n\nThe symbol a is reserved for the grid spacing: rename the '
                                 'parameter.\n')
    bad = sorted(n for n in names if not n.isidentifier() or n in ('site_i', 'site_j'))
    if bad:
        raise ValueError('\n\nParameter names must be Python identifiers (other than site_i, '
                                 'site_j), to be passed to get_ham: {}.\n'.format(', '.join(bad)))


def continuum_dim(dim, used):
    '''
    Check the dimension of *continuum.discretize*, given the momenta
    k_x, k_y, k_z (axes 0, 1, 2) used by the Hamiltonian.

    Raises
    ------
    TypeError
        Parameter dim must be an integer.
    ValueError
        Parameter dim must be 1, 2 or 3.
    ValueError
        The Hamiltonian uses a momentum beyond dim.
    '''
    if not isinstance(dim, int):
        raise TypeError('\n\nParameter dim must be an integer.\n')
    if dim not in (1, 2, 3):
        raise ValueError('\n\nParameter dim must be 1, 2 or 3.\n')
    if used and max(used) >= dim:
        raise ValueError('\n\nThe Hamiltonian uses {} in dimension {}.\n'.format(
            ('k_x', 'k_y', 'k_z')[max(used)], dim))


def continuum_polynomial(entry, is_polynomial):
    '''
    Check that a matrix element of *continuum.discretize* is a polynomial
    in the momenta.

    Raises
    ------
    ValueError
        The Hamiltonian must be a polynomial in k_x, k_y, k_z.
    '''
    if not is_polynomial:
        raise ValueError('\n\nThe Hamiltonian must be a polynomial in k_x, k_y, k_z '
                                 '(matrix element {}).\n'.format(entry))


def continuum_tags(tags, norb):
    '''
    Check the orbital tags of *continuum.discretize*.

    Raises
    ------
    ValueError
        More than 52 orbitals need explicit tags.
    TypeError
        Parameter tags must be a string or a list of strings.
    ValueError
        Parameter tags must hold one tag (1 to TAG_LEN characters) per orbital.
    '''
    if tags is None:
        if norb > 52:
            raise ValueError('\n\nThe Hamiltonian has {} orbitals: pass their tags (default '
                                     'tags are the 52 letters).\n'.format(norb))
        return
    if not isinstance(tags, (str, list, tuple)) or not all(isinstance(t, str) for t in tags):
        raise TypeError('\n\nParameter tags must be a string or a list of strings.\n')
    if len(tags) != norb or not all(1 <= len(t) <= TAG_LEN for t in tags):
        raise ValueError('\n\nParameter tags must hold {} tags of 1 to {} characters, one per '
                                 'orbital.\n'.format(norb, TAG_LEN))


def continuum_spacing(a):
    '''
    Check the grid spacing of *continuum.discretize*: a **Lattice**
    refuses primitive vectors whose squared norm is below 0.1.

    Raises
    ------
    ValueError
        Parameter a must be at least sqrt(0.1).
    '''
    if a * a < 0.1:
        raise ValueError('\n\nParameter a must be at least sqrt(0.1) = 0.316 (the shortest '
                                 'primitive vector of a Lattice): measure lengths in a smaller '
                                 'unit, and scale the coefficients of the Hamiltonian '
                                 'accordingly.\n')


####################################
# WANNIER FUNCTIONS
####################################


def trial_orbitals(trial, norb, n_bands):
    '''
    Check the trial orbitals of *wannier.wannierize*: a list of orbital
    indices, or an array of shape (norb, n_wann), with at most *n_bands*
    trial orbitals (one per Wannier function; fewer than the bands
    disentangles them).

    Raises
    ------
    TypeError
        Parameter trial must be a list of orbital indices or an array.
    ValueError
        Parameter trial must hold between 1 and n_bands trial orbitals.
    '''
    if isinstance(trial, list) and trial and all(isinstance(o, int) for o in trial):
        if len(trial) > n_bands or not all(0 <= o < norb for o in trial):
            raise ValueError('\n\nParameter trial must hold at most {} orbital indices (one per '
                                     'Wannier function, at most one per band) between 0 and {}.\n'
                                     .format(n_bands, norb - 1))
        return
    try:
        g = np.asarray(trial, dtype='c16')
    except (TypeError, ValueError):
        raise TypeError('\n\nParameter trial must be a list of orbital indices or a complex '
                                'array of shape (norb, n_wann).\n') from None
    if g.ndim != 2 or g.shape[0] != norb or not 1 <= g.shape[1] <= n_bands:
        raise ValueError('\n\nParameter trial must be an array of shape ({}, n_wann), with '
                                 '1 <= n_wann <= {}: one column (trial orbital) per Wannier '
                                 'function, at most one per band.\n'.format(norb, n_bands))


def energy_window(window, var_name):
    '''
    Check an energy window of *wannier.wannierize*: a tuple of two
    increasing real numbers.

    Raises
    ------
    TypeError
        Parameter var_name must be a tuple of two real numbers.
    ValueError
        Parameter var_name must be increasing.
    '''
    if not isinstance(window, tuple) or len(window) != 2 or \
            not all(isinstance(e, (int, float)) and not isinstance(e, bool) for e in window):
        raise TypeError('\n\nParameter {} must be a tuple (E_min, E_max) of two real '
                                'numbers.\n'.format(var_name))
    if window[0] >= window[1]:
        raise ValueError('\n\nParameter {} must satisfy E_min < E_max.\n'.format(var_name))


def frozen_window(frozen, window):
    '''
    Check that the frozen (inner) window of *wannier.wannierize* lies
    inside the outer window.

    Raises
    ------
    ValueError
        The frozen window must lie inside the outer window.
    '''
    if frozen[0] < window[0] or frozen[1] > window[1]:
        raise ValueError('\n\nParameter frozen {} must lie inside the outer window {}.\n'
                                 .format(frozen, window))


def window_states(n_inside, n_frozen, n_wann):
    '''
    Check the number of states of the disentanglement windows at every
    k-point: at least *n_wann* in the outer window, at most *n_wann* in the
    frozen window.

    Raises
    ------
    ValueError
        The outer window holds fewer than n_wann states at some k-point.
    ValueError
        The frozen window holds more than n_wann states at some k-point.
    '''
    if n_inside < n_wann:
        raise ValueError('\n\nThe outer window holds only {} of the bands at some k-point, '
                                 'fewer than the {} Wannier functions: widen it, or add bands.\n'
                                 .format(n_inside, n_wann))
    if n_frozen > n_wann:
        raise ValueError('\n\nThe frozen window holds {} bands at some k-point, more than the '
                                 '{} Wannier functions: narrow it.\n'.format(n_frozen, n_wann))


def isolated_bands(en, bands, tol=1e-8):
    '''
    Check that a group of bands is separated in energy from the other bands
    at every point of the mesh (*en*, shape (nk, norb), sorted).

    Raises
    ------
    ValueError
        The bands are not isolated.
    '''
    inside = np.zeros(en.shape[1], bool)
    inside[bands] = True
    for n in range(en.shape[1] - 1):
        if inside[n] != inside[n + 1] and np.min(en[:, n + 1] - en[:, n]) < tol:
            raise ValueError('\n\nThe bands {} touch band {} on the k-mesh: Wannier functions '
                                     'need an isolated group of bands: add the bands they touch to the group, '
                                     'or disentangle them (more bands than trial orbitals).\n'
                                     .format(bands, n + 1 if inside[n] else n))


def projection(s_min, tol=1e-10):
    '''
    Check that the projection of the bands onto the trial orbitals has full
    rank at every k-point.

    Raises
    ------
    ValueError
        The trial orbitals miss the bands at some k-point.
    '''
    if s_min < tol:
        raise ValueError('\n\nThe trial orbitals have no overlap with the bands at some '
                                 'k-point (singular projection): choose other trial orbitals, or '
                                 'another mesh. A band group with a nonzero Chern number has no '
                                 'localized Wannier functions, and any projection vanishes '
                                 'somewhere.\n')



def invertible_coupling(v, cond_max=1e12):
    '''
    Check that the coupling to the farthest slice of a strip is invertible,
    as the transfer matrix needs.

    Raises
    ------
    ValueError
        The last coupling is singular.
    '''
    if np.linalg.cond(v) > cond_max:
        raise ValueError('\n\nThe coupling to the farthest slice is singular, so the transfer matrix '
                         'does not exist: group several cells into one slice (e.g. two cells of a '
                         'zigzag ribbon), or pass the couplings to more slices.\n')


def transfer_chunks(n_chunks, n_slices, qr_every):
    '''
    Check the number of pieces of a strip for the error of its Lyapunov
    exponents: an integer of at least 2, each piece holding at least
    *qr_every* slices.

    Raises
    ------
    TypeError
        Parameter n_chunks must be an integer.
    ValueError
        Parameter n_chunks must be at least 2.
    ValueError
        Each chunk needs at least qr_every slices.
    '''
    if not isinstance(n_chunks, int):
        raise TypeError('\n\nParameter n_chunks must be an integer.\n')
    if n_chunks < 2:
        raise ValueError('\n\nParameter n_chunks must be at least 2.\n')
    if n_slices < n_chunks * qr_every:
        raise ValueError('\n\nParameter n_slices must be at least n_chunks * qr_every '
                         '({}).\n'.format(n_chunks * qr_every))


####################################
# EXACT DIAGONALIZATION (tbkit.manybody, twisted tori)
####################################


def twist(twist, dim, periodic):
    '''
    Check the twist angles of *KSpace.finite_ham*: one real angle per
    dimension, on a periodic sample.

    Raises
    ------
    ValueError
        Parameter twist must hold dim real angles.
    ValueError
        Twisted boundary conditions need periodic=True.
    '''
    if twist.shape != (dim,) or not np.all(np.isfinite(twist)):
        raise ValueError('\n\nParameter twist must hold {} real angles.\n'.format(dim))
    if not periodic:
        raise ValueError('\n\nTwisted boundary conditions need periodic=True.\n')


def fock_sector(n_sites, n_up, n_dn):
    '''
    Check a sector of fixed particle numbers: at most 62 sites (the bit
    patterns are 64-bit integers), and between 0 and *n_sites* fermions of
    each spin (*n_dn* None for spinless fermions).

    Raises
    ------
    TypeError
        Parameters must be integers.
    ValueError
        Parameter n_sites must be at most 62.
    ValueError
        The numbers of fermions must be between 0 and n_sites.
    '''
    positive_int(n_sites, 'n_sites')
    if n_sites > 62:
        raise ValueError('\n\nParameter n_sites must be at most 62.\n')
    for var, name in ((n_up, 'n_up'), (n_dn, 'n_dn')):
        if name == 'n_dn' and var is None:
            continue
        positive_int_zero(var, name)
        if var > n_sites:
            raise ValueError('\n\nParameter {} must be at most the number of sites ({}).\n'
                             ''.format(name, n_sites))


def spinless_onsite(u, spinless):
    '''
    Check that spinless fermions get no onsite repulsion.

    Raises
    ------
    ValueError
        Spinless fermions have no onsite interaction U.
    '''
    if spinless and np.any(u != 0):
        raise ValueError('\n\nSpinless fermions have no onsite interaction U: use V.\n')


def density_interaction(v, n_sites):
    '''
    Check a density-density interaction: a real symmetric (N, N) matrix
    with zero diagonal.

    Raises
    ------
    ValueError
        Parameter V must be a real symmetric (N, N) matrix with zero diagonal.
    '''
    if (v.shape != (n_sites, n_sites) or np.iscomplexobj(v) or not np.allclose(v, v.T)
            or np.any(np.diag(v) != 0)):
        raise ValueError('\n\nParameter V must be a real symmetric ({0}, {0}) matrix with zero '
                         'diagonal (the onsite term is U).\n'.format(n_sites))


def n_states(n_states, dim):
    '''
    Check the number of eigenstates asked of a sector of dimension *dim*.

    Raises
    ------
    ValueError
        Parameter n_states must be at most the dimension of the sector.
    '''
    if n_states > dim:
        raise ValueError('\n\nParameter n_states must be at most the dimension of the '
                         'sector ({}).\n'.format(dim))


def state_index(state, n_states):
    '''
    Check the index of an eigenstate of *exact_diagonalization*.

    Raises
    ------
    TypeError
        Parameter state must be an integer.
    ValueError
        Parameter state must be between 0 and n_states - 1.
    '''
    positive_int_zero(state, 'state')
    if state >= n_states:
        raise ValueError('\n\nParameter state must be smaller than the number of states '
                         'computed ({}).\n'.format(n_states))


def spinful_sector(spinless):
    '''
    Check that a spin observable is asked of spinful fermions.

    Raises
    ------
    ValueError
        Spinless fermions have no spin.
    '''
    if spinless:
        raise ValueError('\n\nSpinless fermions have no spin: pass n_dn.\n')


def orthonormal_states(phi):
    '''
    Check single-particle states for a projection: a 2D array of
    orthonormal columns.

    Raises
    ------
    ValueError
        Parameter states must be a 2D array of orthonormal columns.
    '''
    if phi.ndim != 2 or not np.allclose(phi.conj().T @ phi, np.eye(phi.shape[1]), atol=1e-8):
        raise ValueError('\n\nParameter states must be a 2D array of orthonormal columns '
                         '(one single-particle state each).\n')


def two_body(w, n_sites):
    '''
    Check a two-body interaction W: shape (N, N, N, N), Hermitian
    (W_abcd = conj(W_cdab)).

    Raises
    ------
    ValueError
        Parameter W must have shape (N, N, N, N).
    ValueError
        Parameter W must be Hermitian.
    '''
    if w.shape != (n_sites,) * 4:
        raise ValueError('\n\nParameter W must have shape ({0}, {0}, {0}, {0}).\n'.format(n_sites))
    if not np.allclose(w, w.transpose(2, 3, 0, 1).conj(), atol=1e-10):
        raise ValueError('\n\nParameter W must be Hermitian: W[a, b, c, d] = conj(W[c, d, a, b]).\n')


def spinless_two_body(w):
    '''
    Check that a general two-body interaction is given for spinless fermions.

    Raises
    ------
    ValueError
        Parameter W needs spinless fermions.
    '''
    if w is not None:
        raise ValueError('\n\nParameter W needs spinless fermions (n_dn=None): put the spin '
                         'in the orbitals.\n')


def momentum_sector(momentum, n_sites, spinless):
    '''
    Check a momentum sector (labels, n_cells, total) of *FockSector*.

    Raises
    ------
    ValueError
        A momentum sector needs spinless fermions.
    ValueError
        Parameter momentum must be a tuple (labels, n_cells, total).
    ValueError
        The labels must be integers, one row per orbital.
    ValueError
        n_cells must be positive and total must have one entry per dimension.
    '''
    if not spinless:
        raise ValueError('\n\nA momentum sector needs spinless fermions (n_dn=None).\n')
    if not isinstance(momentum, tuple) or len(momentum) != 3:
        raise ValueError('\n\nParameter momentum must be a tuple (labels, n_cells, total).\n')
    labels = np.asarray(momentum[0])
    if labels.dtype.kind not in 'iu' or len(labels) != n_sites or labels.ndim not in (1, 2):
        raise ValueError('\n\nThe momentum labels must be integers, one row per orbital '
                         '({} rows).\n'.format(n_sites))
    d = 1 if labels.ndim == 1 else labels.shape[1]
    cells, total = np.asarray(momentum[1]), np.asarray(momentum[2])
    if (cells.dtype.kind not in 'iu' or total.dtype.kind not in 'iu' or cells.size not in (1, d)
            or total.size not in (1, d) or np.any(cells < 1)):
        raise ValueError('\n\nThe n_cells (positive) and total of a momentum sector must be '
                         'integers, one per dimension ({}).\n'.format(d))


def conserves_momentum(h, w, labels, cells, total):
    '''
    Check that the one-body matrix *h* (and the two-body *w*, if given)
    conserve the crystal momentum of the orbitals.

    Raises
    ------
    ValueError
        The Hamiltonian mixes momentum sectors.
    '''
    def differ(*pairs):
        out = 0
        for sign, lab in pairs:
            out = out + sign * lab
        return np.any(out % cells != 0, axis=-1)

    a = labels
    tol = 1e-10 * max(1., float(np.max(np.abs(h))))
    bad = np.any((np.abs(h) > tol) & differ((1, a[:, None]), (-1, a[None, :])))
    if w is not None:
        tol = 1e-10 * max(1., float(np.max(np.abs(w))))
        moved = differ((1, a[:, None, None, None]), (1, a[None, :, None, None]),
                       (-1, a[None, None, :, None]), (-1, a[None, None, None, :]))
        bad = bad or np.any((np.abs(w) > tol) & moved)
    if bad:
        raise ValueError('\n\nThe Hamiltonian mixes momentum sectors: check the momentum '
                         'labels of the orbitals.\n')


####################################
# CRYSTAL SYMMETRY (tbkit.symmetry)
####################################


def operation(rotation, translation, orbitals, antiunitary, name):
    '''
    Check the parameters of *symmetry.Operation*.

    Raises
    ------
    ValueError
        Parameter rotation must be an orthogonal (d, d) matrix, d = 1, 2 or 3.
    ValueError
        Parameter translation must be a vector of d real numbers.
    ValueError
        Parameter orbitals must be a square unitary matrix.
    TypeError
        Parameter antiunitary must be a bool; parameter name a string.
    '''
    rot = np.asarray(rotation)
    if (rot.ndim != 2 or rot.shape[0] != rot.shape[1] or rot.shape[0] not in (1, 2, 3)
            or not np.isrealobj(rot) or not np.allclose(rot @ rot.T, np.eye(len(rot)), atol=1e-6)):
        raise ValueError('\n\nParameter rotation must be an orthogonal (d, d) real matrix, '
                         'd = 1, 2 or 3.\n')
    if translation is not None:
        t = np.asarray(translation)
        if t.shape != (len(rot),) or not np.isrealobj(t):
            raise ValueError('\n\nParameter translation must be a vector of {} real numbers.\n'
                             ''.format(len(rot)))
    if orbitals is not None:
        d = np.asarray(orbitals)
        if (d.ndim != 2 or d.shape[0] != d.shape[1]
                or not np.allclose(d.conj().T @ d, np.eye(len(d)), atol=1e-6)):
            raise ValueError('\n\nParameter orbitals must be a square unitary matrix.\n')
    boolean(antiunitary, 'antiunitary')
    if name is not None and not isinstance(name, str):
        raise TypeError('\n\nParameter name must be a string.\n')


def is_operation(op):
    '''
    Check that *op* is a *symmetry.Operation*.

    Raises
    ------
    TypeError
        The operation must be a tbkit.symmetry.Operation.
    '''
    from tbkit.symmetry import Operation
    if not isinstance(op, Operation):
        raise TypeError('\n\nThe operation must be a tbkit.symmetry.Operation.\n')


def operations(ops):
    '''
    Check a non-empty list of *symmetry.Operation*.

    Raises
    ------
    TypeError
        Parameter ops must be a non-empty list of Operation.
    '''
    if not isinstance(ops, list) or not ops:
        raise TypeError('\n\nParameter ops must be a non-empty list of tbkit.symmetry.Operation.\n')
    for op in ops:
        is_operation(op)


def compose(a, b):
    '''
    Check that two operations can be multiplied: same dimension, and both
    or neither with an orbital matrix (of the same size).

    Raises
    ------
    ValueError
        The operations act in different dimensions, or on different orbitals.
    '''
    is_operation(b)
    if len(a.rotation) != len(b.rotation):
        raise ValueError('\n\nThe two operations act in different dimensions.\n')
    if (a.orbitals is None) != (b.orbitals is None) or (
            a.orbitals is not None and a.orbitals.shape != b.orbitals.shape):
        raise ValueError('\n\nThe two operations must both give orbital matrices of the same '
                         'size, or neither.\n')


def nonzero_vector(vec, var_name):
    '''
    Check that *vec* is a nonzero vector.

    Raises
    ------
    ValueError
        Parameter var_name must be a nonzero vector.
    '''
    if not np.any(vec):
        raise ValueError('\n\nParameter {} must be a nonzero vector.\n'.format(var_name))


def operation_space(op, space_dim):
    '''
    Check that an operation acts in the space of the model.

    Raises
    ------
    ValueError
        The operation must be a (space_dim, space_dim) rotation.
    '''
    if len(op.rotation) != space_dim:
        raise ValueError('\n\nThe operation must act in {} dimensions (that of the '
                         'positions of the model).\n'.format(space_dim))


def maps_lattice(ok):
    '''
    Check that an operation sends every position of the unit cell onto a
    position of the crystal (*ok*: (n, n) booleans, source by target).

    Raises
    ------
    ValueError
        The operation does not map the orbitals onto orbitals of the crystal.
    '''
    if not np.all(ok.sum(axis=1) == 1) or not np.all(ok.sum(axis=0) == 1):
        raise ValueError('\n\nThe operation does not map the orbital positions onto '
                         'orbital positions of the crystal.\n')


def block_sizes(sizes, perm, m):
    '''
    Check that an operation maps every position onto one with as many
    orbitals, and that its orbital matrix (size *m*, or None) fits them.

    Raises
    ------
    ValueError
        The positions exchanged carry different numbers of orbitals.
    ValueError
        The orbital matrix does not match the orbitals of a position.
    '''
    if any(sizes[p] != s for s, p in zip(sizes, perm)):
        raise ValueError('\n\nThe operation exchanges positions with different numbers of '
                         'orbitals.\n')
    if m is not None and any(s != m for s in sizes):
        raise ValueError('\n\nThe orbital matrix must be ({0}, {0}): one row per orbital at '
                         'each position.\n'.format(sizes[0]))


def full_dim(dim, space_dim):
    '''
    Check that the lattice fills its space (as many primitive vectors as
    coordinates).

    Raises
    ------
    ValueError
        This needs a lattice that fills its space.
    '''
    if dim != space_dim:
        raise ValueError('\n\nThis needs a lattice with as many primitive vectors as '
                         'coordinates.\n')


def callable_or_none(func, var_name):
    '''
    Check that *func* is callable or None.

    Raises
    ------
    TypeError
        Parameter var_name must be callable or None.
    '''
    if func is not None and not callable(func):
        raise TypeError('\n\nParameter {} must be callable or None.\n'.format(var_name))


def spinless_irreps(spin):
    '''
    Check that the model has no spin (the corner-charge formulas count
    the electrons of spinless bands).

    Raises
    ------
    ValueError
        This needs a spinless model.
    '''
    if spin:
        raise ValueError('\n\nThis needs a spinless model (the formulas are those '
                         'of spinless electrons).\n')


def dim_irreps(dim):
    '''
    Check that the model is 2D or 3D.

    Raises
    ------
    ValueError
        Irreps are tabulated in 2D and 3D.
    '''
    if dim not in (2, 3):
        raise ValueError('\n\nThe point groups are tabulated in 2D and 3D only.\n')


def tabulated(res):
    '''
    Check that the irreps of a little group are tabulated.

    Raises
    ------
    ValueError
        Point group not tabulated.
    '''
    if res is None:
        raise ValueError('\n\nNo irreps for this little group: either a cubic group whose '
                         'cube axes are not x, y and z, or a k-point of the zone boundary '
                         'where glides or screw axes act projectively.\n')


def multiplicities(mult):
    '''
    Check that the irrep multiplicities are non-negative integers.

    Raises
    ------
    ValueError
        The characters do not decompose into irreps.
    '''
    if np.any(np.abs(mult - np.round(mult.real)) > 1e-3) or np.any(np.round(mult.real) < 0):
        raise ValueError('\n\nThe characters do not decompose into irreps: a level is not '
                         'invariant (raise deg_tol), or an operation is not a symmetry.\n')


def proper_rotation(op):
    '''
    Check that an operation is a unitary 2D rotation C_n, n = 2, 3, 4 or 6.

    Raises
    ------
    ValueError
        The operation must be a unitary rotation C_n (n = 2, 3, 4, 6).
    '''
    rot = op.rotation
    ok = len(rot) == 2 and not op.antiunitary and np.linalg.det(rot) > 0
    if ok:
        theta = abs(np.arctan2(rot[1, 0], rot[0, 0]))
        ok = theta > 1e-6 and any(abs(theta - 2 * np.pi / n) < 1e-6 for n in (2, 3, 4, 6))
    if not ok:
        raise ValueError('\n\nThe operation must be a unitary 2D rotation C_n, n = 2, 3, 4 or 6.\n')


def no_polarization(polarized):
    '''
    Check that the polarization vanishes (*corner_charge* of C_2 and C_3).

    Raises
    ------
    ValueError
        The bands have a polarization, or an odd Chern number.
    '''
    if polarized:
        raise ValueError('\n\nThe corner charge of a C_2 or C_3 insulator needs a vanishing '
                         'polarization: these bands have one (or a Chern number).\n')


def maps_mesh(distance):
    '''
    Check that an operation maps a k-mesh onto itself (*irreducible_mesh*).

    Raises
    ------
    ValueError
        The operation does not map the mesh onto itself.
    '''
    if np.max(distance) > 1e-4:
        raise ValueError('\n\nAn operation does not map the k-mesh onto itself: take the same '
                         'nk along the directions that it exchanges.\n')


def cell_rotation(L):
    '''
    Check that an operation maps the orbitals of the unit cell onto
    themselves (no lattice vector L_s): a rotation about the cell centre.

    Raises
    ------
    ValueError
        The rotation must be about the centre of the unit cell.
    '''
    if np.any(L):
        raise ValueError('\n\nThe rotation must be about the centre of the unit cell: it must '
                         'map the orbitals of the unit cell onto themselves.\n')


def inversion_operation(op):
    '''
    Check that an operation is the (unitary) inversion.

    Raises
    ------
    ValueError
        The operation must be the inversion.
    '''
    if op.antiunitary or not np.allclose(op.rotation, -np.eye(len(op.rotation))):
        raise ValueError('\n\nThe operation must be the inversion (rotation -1, unitary).\n')


def invariant_bands(singular_values, tol=1e-6):
    '''
    Check that the bands are an invariant subspace of an operation.

    Raises
    ------
    ValueError
        The bands are not invariant under the operation.
    '''
    if not np.allclose(singular_values, 1., atol=tol):
        raise ValueError('\n\nThe bands are not invariant under the operation: they touch '
                         'other bands at a rotation-invariant point.\n')


def rotation_power(u_n, tol=1e-6):
    '''
    Check that the n-th power of a C_n rotation is +1 or -1 (spin 1/2),
    and return that sign.

    Raises
    ------
    ValueError
        U^n must be +1 or -1.
    '''
    for sign in (1, -1):
        if np.allclose(u_n, sign * np.eye(len(u_n)), atol=tol):
            return sign
    raise ValueError('\n\nThe n-th power of the rotation C_n must be +1 or -1 on the orbitals.\n')


def quantized(x, what, tol=1e-3):
    '''
    Check that *x* is close to an integer.

    Raises
    ------
    ValueError
        The product of the eigenvalues is not quantized.
    '''
    if abs(x - round(x)) > tol:
        raise ValueError('\n\nThe {} do not give a quantized result.\n'.format(what))


def group_size(n, nmax=192):
    '''
    Check the size of a group being generated.

    Raises
    ------
    ValueError
        The operations generate more than nmax elements.
    '''
    if n > nmax:
        raise ValueError('\n\nThe operations generate more than {} elements: they are not a '
                         'crystallographic group of the model.\n'.format(nmax))


###############################
# FITTING
###############################


def fit_params(params):
    '''
    Check the starting parameters of a fit.

    Raises
    ------
    TypeError
        Parameter *params* must be a dictionary {name: real number}.
    ValueError
        Parameter *params* must not be empty, and its values finite.
    '''
    if not isinstance(params, dict) or not all(isinstance(name, str) for name in params):
        raise TypeError('\n\nParameter params must be a dictionary {name: real number}.\n')
    if not params:
        raise ValueError('\n\nParameter params must name at least one parameter to fit.\n')
    for name, val in params.items():
        real_number(val, 'params[{!r}]'.format(name))
        if not np.isfinite(val):
            raise ValueError('\n\nParameter params[{!r}] must be finite.\n'.format(name))


def fit_value_params(names, funcs):
    '''
    Check that each parameter to fit is taken by a value function of the model.

    Raises
    ------
    ValueError
        No value function of the model takes the parameter.
    '''
    taken = set()
    for func in funcs:
        args = list(inspect.signature(func).parameters.values())
        if any(p.kind is p.VAR_KEYWORD for p in args):
            return
        taken.update(p.name for p in args[2:])
    missing = [name for name in names if name not in taken]
    if missing:
        raise ValueError('\n\nNo value function of the model takes the parameter(s) {}: give the '
                         'hoppings as value functions (see KSpace.set_hopping), or pass a function '
                         'that builds the model.\n'.format(', '.join(missing)))


def fit_callable(model):
    '''
    Check the model of a fit that is not a KSpace.

    Raises
    ------
    TypeError
        Parameter *model* must be a KSpace or a function.
    '''
    if not callable(model):
        raise TypeError('\n\nParameter model must be a KSpace, or a function that returns one.\n')


def fit_kspace(ks, cls):
    '''
    Check the model built by the function given to a fit.

    Raises
    ------
    TypeError
        The function must return a KSpace.
    '''
    if not isinstance(ks, cls):
        raise TypeError('\n\nThe function model(**params) must return a KSpace.\n')


def fit_bounds(bounds, params):
    '''
    Check the limits of the parameters of a fit.

    Returns
    -------
    low, high
        Lists with the limits of every parameter.

    Raises
    ------
    TypeError
        Parameter *bounds* must be a dictionary {name: (low, high)}.
    ValueError
        Its names must be in *params*, and the starting values strictly
        between the limits.
    '''
    if bounds is None:
        bounds = {}
    if not isinstance(bounds, dict):
        raise TypeError('\n\nParameter bounds must be a dictionary {name: (low, high)}.\n')
    for name, pair in bounds.items():
        if name not in params:
            raise ValueError('\n\nParameter bounds names {!r}, which is not in params.\n'.format(name))
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError('\n\nParameter bounds[{!r}] must be a pair (low, high).\n'.format(name))
        for val in pair:
            real_number(val, 'bounds[{!r}]'.format(name))
        if not pair[0] < params[name] < pair[1]:
            raise ValueError('\n\nThe starting value of {!r} must lie strictly between its bounds.\n'.format(name))
    pairs = [bounds.get(name, (-np.inf, np.inf)) for name in params]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def fit_band_number(norb, n_ref):
    '''
    Check the number of reference bands of a non-Hermitian fit.

    Raises
    ------
    ValueError
        The reference must not have more bands than the model.
    '''
    if n_ref > norb:
        raise ValueError('\n\nThe reference has {} bands and the model only {}.\n'.format(n_ref, norb))


def fit_energies(energies, nk, sort=True, real=True):
    '''
    Check the reference energies of a fit.

    Raises
    ------
    ValueError
        Parameter *energies* must be a finite array of shape (nk, n_bands),
        real if *real* and sorted at each k-point if *sort*.
    '''
    if (energies.ndim != 2 or len(energies) != nk or not energies.size or (real and np.iscomplexobj(energies))
            or not np.issubdtype(energies.dtype, np.number) or not np.isfinite(energies).all()):
        raise ValueError('\n\nParameter energies must be a finite {}array of shape '
                         '({}, n_bands).\n'.format('real ' if real else '', nk))
    if sort and (np.diff(energies, axis=1) < 0).any():
        raise ValueError('\n\nParameter energies must be sorted in increasing order at each k-point.\n')


def fit_band_list(bands, norb, n_ref):
    '''
    Check the bands of the model that face the reference ones.

    Raises
    ------
    ValueError
        Parameter *bands* must be increasing, one per reference band.
    '''
    band_indices(bands, norb)
    if len(bands) != n_ref:
        raise ValueError('\n\nThe reference has {} band(s) and the model {}: give one band of the '
                         'model per reference band in parameter bands.\n'.format(n_ref, len(bands)))
    if any(b <= a for a, b in zip(bands[:-1], bands[1:])):
        raise ValueError('\n\nParameter bands must be in increasing order.\n')


def fit_weights(weights, shape):
    '''
    Check the weights of a fit.

    Raises
    ------
    ValueError
        Parameter *weights* must be finite, nonnegative, not all zero, and
        broadcast to the shape of the reference energies.
    '''
    try:
        fits = np.broadcast_shapes(weights.shape, shape) == tuple(shape)
    except ValueError:
        fits = False
    if (not fits or np.iscomplexobj(weights) or not np.issubdtype(weights.dtype, np.number)
            or not np.isfinite(weights).all() or (weights < 0).any() or not weights.any()):
        raise ValueError('\n\nParameter weights must be nonnegative real numbers, not all zero, of a '
                         'shape that broadcasts to {}.\n'.format(tuple(shape)))


###############################
# FINITE-SIZE SCALING
###############################


def level_window(energies, window):
    '''
    Check the spectra and the window of *localization.level_spacing_ratio*.

    Raises
    ------
    TypeError
        Parameter *window* must be a real number.
    ValueError
        Parameter *window* must be in (0, 1], *energies* finite and real, with
        at least three levels in the window.
    '''
    real_number(window, 'window')
    if not 0 < window <= 1:
        raise ValueError('\n\nParameter window must be in (0, 1].\n')
    if (energies.ndim < 1 or np.iscomplexobj(energies) or not np.issubdtype(energies.dtype, np.number)
            or not np.isfinite(energies).all()):
        raise ValueError('\n\nParameter energies must be a finite real array of shape (..., n).\n')
    n = energies.shape[-1]
    if int(n * (1 + window) / 2) - int(n * (1 - window) / 2) < 3:
        raise ValueError('\n\nThe window must hold at least three energy levels.\n')


def bootstrap(n_bootstrap, confidence):
    '''
    Check the bootstrap parameters of *localization.scaling_fit*.

    Raises
    ------
    TypeError
        Parameter *n_bootstrap* must be an integer, *confidence* a real number.
    ValueError
        Parameter *n_bootstrap* must be at least 2, *confidence* in (0, 1).
    '''
    positive_int(n_bootstrap, 'n_bootstrap')
    if n_bootstrap < 2:
        raise ValueError('\n\nParameter n_bootstrap must be at least 2.\n')
    real_number(confidence, 'confidence')
    if not 0 < confidence < 1:
        raise ValueError('\n\nParameter confidence must be in (0, 1).\n')


def scaling_data(sizes, disorder, values, errors, n_params, n_sizes):
    '''
    Check the data of *localization.scaling_fit* and broadcast them together.

    Returns
    -------
    sizes, disorder, values, errors
        Real ndarrays, shape (n_data,).

    Raises
    ------
    ValueError
        The data must be finite real arrays that broadcast together, with
        positive *sizes* and *errors*, at least *n_sizes* sizes, two disorder
        strengths and more data than the *n_params* parameters.
    '''
    names = ('sizes', 'disorder', 'values', 'errors')
    arrays = [np.asarray(a) for a in (sizes, disorder, values, errors)]
    for a, name in zip(arrays, names):
        if np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
            raise ValueError('\n\nParameter {} must be a finite real array.\n'.format(name))
        if name in ('sizes', 'errors') and (a <= 0).any():
            raise ValueError('\n\nParameter {} must be positive.\n'.format(name))
    try:
        arrays = [a.astype('f8').ravel() for a in np.broadcast_arrays(*arrays)]
    except ValueError:
        raise ValueError('\n\nParameters sizes, disorder, values and errors must broadcast together '
                         '(sizes[:, None] for a grid sizes x disorder).\n') from None
    if len(np.unique(arrays[0])) < n_sizes:
        raise ValueError('\n\nThe fit needs data at {} sizes or more.\n'.format(n_sizes))
    if len(np.unique(arrays[1])) < 2:
        raise ValueError('\n\nThe fit needs data at two disorder strengths or more.\n')
    if len(arrays[0]) <= n_params:
        raise ValueError('\n\nThe fit has {} parameters and needs more data than that, not {}.\n'.format(
            n_params, len(arrays[0])))
    return arrays


def site_values(values, var_name, n):
    '''
    Check that an array holds one finite number per site, shape (n,).

    Raises
    ------
    ValueError
    '''
    if values.shape != (n,) or not np.all(np.isfinite(values)):
        raise ValueError('\n\nParameter {} must be a number or an array of {} finite numbers, one per site.\n'
                         .format(var_name, n))


def poisson_grid(shape, spacing):
    '''
    Check the shape and the spacing of a Poisson grid of 1 to 3 axes.

    Raises
    ------
    TypeError
    ValueError
    '''
    if not isinstance(shape, tuple) or not 1 <= len(shape) <= 3:
        raise TypeError('\n\nshape must be a tuple of 1 to 3 positive integers.\n')
    for n in shape:
        positive_int(n, 'shape')
    h = np.asarray(spacing, dtype='f8')
    if h.shape not in ((), (len(shape),)) or not np.all(h > 0):
        raise ValueError('\n\nspacing must be positive, one number or one per axis.\n')


def poisson_gates(gates, shape):
    '''
    Check the gates of a Poisson grid: boolean masks that share no node and
    leave some node free.

    Raises
    ------
    TypeError
    ValueError
    '''
    if not isinstance(gates, dict) or not gates:
        raise TypeError('\n\ngates must be a non-empty dictionary of boolean arrays.\n')
    total = np.zeros(shape, dtype=int)
    for name, mask in gates.items():
        mask = np.asarray(mask)
        if mask.shape != shape or mask.dtype != bool or not mask.any():
            raise ValueError('\n\nGate {!r} must be a boolean array of shape {} with at least one node.\n'
                             .format(name, shape))
        total += mask
    if total.max() > 1:
        raise ValueError('\n\nTwo gates share a node.\n')
    if total.min() > 0:
        raise ValueError('\n\nThe gates leave no node of the grid free.\n')


def gate_values(voltages, gates):
    '''
    Check the potentials of gates, a dictionary {name: real number}.

    Raises
    ------
    TypeError
    ValueError
    '''
    if not isinstance(voltages, dict):
        raise TypeError('\n\ngates must be a dictionary {name: potential energy}.\n')
    for name, value in voltages.items():
        if name not in gates:
            raise ValueError('\n\nNo gate {!r}: the gates are {}.\n'.format(name, sorted(gates)))
        real_number(value, 'gates')


def grid_values(values, var_name, shape):
    '''
    Check that an array holds one finite number per grid node.

    Raises
    ------
    ValueError
    '''
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError('\n\nParameter {} must hold finite numbers, shape {}.\n'.format(var_name, shape))


def positive_array(values, var_name):
    '''
    Check that every element of an array is positive.

    Raises
    ------
    ValueError
    '''
    if not np.all(values > 0):
        raise ValueError('\n\nParameter {} must be positive.\n'.format(var_name))


def grid_positions(positions, shape, spacing, periodic):
    '''
    Check that positions, from the first node, are inside a grid (along its
    open axes).

    Raises
    ------
    ValueError
    '''
    if positions.ndim != 2 or positions.shape[1] != len(shape):
        raise ValueError('\n\npositions must have shape (n, {}).\n'.format(len(shape)))
    x = positions / spacing
    if np.any(((x < -1e-9) | (x > np.array(shape) - 1 + 1e-9)) & ~np.asarray(periodic)):
        raise ValueError('\n\nA position is outside the grid.\n')


def transport_device(tr, cls):
    '''
    Check that *tr* is a *Transport* device.

    Raises
    ------
    TypeError
    '''
    if not isinstance(tr, cls):
        raise TypeError('\n\ntr must be a Transport device.\n')


def coulomb_matrix(u, n):
    '''
    Check an interaction matrix between the n sites of a device.

    Raises
    ------
    ValueError
    '''
    if u.shape != (n, n) or not np.allclose(u, u.T):
        raise ValueError('\n\ncoulomb must be a real symmetric matrix of shape ({0}, {0}).\n'.format(n))


def lead_potentials(mu, n_leads):
    '''
    Check chemical potentials: one, or one per lead.

    Raises
    ------
    ValueError
    '''
    if mu.shape not in ((), (n_leads,)) or not mu.size or not np.all(np.isfinite(mu)):
        raise ValueError('\n\nmu must be a real number, or one per lead ({}).\n'.format(n_leads))


def real_values(values, var_name):
    '''
    Check a real number or an array of real numbers, and return it as a
    float or a float array.

    Raises
    ------
    TypeError
    '''
    values = np.asarray(values)
    if values.dtype.kind not in 'iuf':
        raise TypeError('\n\nParameter {} must be a real number or an array of real numbers.\n'.format(var_name))
    return values.astype('f8') if values.ndim else float(values)


def spin_degenerate(spin):
    '''
    Check that a model has one orbital per site and stands for both spins.

    Raises
    ------
    ValueError
    '''
    if spin:
        raise ValueError('\n\nks must be spinless: the same model for both spins.\n')


def site_attraction(U, n):
    '''
    Check an onsite attraction: a real number, or one per site.

    Raises
    ------
    ValueError
    '''
    if U.shape not in ((), (n,)) or U.dtype.kind not in 'iuf' or not np.all(np.isfinite(U)):
        raise ValueError('\n\nU must be a real number, or one per site ({}).\n'.format(n))


def surface_impurity(surface, dim):
    '''
    Check the *surface* of *screening.impurity_ldos*: (direction, side).

    Raises
    ------
    TypeError
    ValueError
    '''
    if not isinstance(surface, tuple) or len(surface) != 2:
        raise TypeError('\n\nsurface must be None or a tuple (direction, side).\n')
    direction(surface[0], dim)
    surface_side(surface[1])


def site_interactions(U, n_sites):
    '''
    Check a Hubbard interaction: a real number, or one per site.

    Raises
    ------
    ValueError
    '''
    if U.shape not in ((), (n_sites,)) or U.dtype.kind not in 'iuf' or not np.all(np.isfinite(U)):
        raise ValueError('\n\nU must be a real number, or one per site ({}).\n'.format(n_sites))


def pair_filling(n_electrons, n_states):
    '''
    Check a number of electrons for *n_states* states.

    Raises
    ------
    TypeError
    ValueError
    '''
    real_number(n_electrons, 'n_electrons')
    if not 0 < n_electrons < n_states:
        raise ValueError('\n\nn_electrons must be between 0 and {}, both excluded.\n'.format(n_states))


def no_onsite_pairs(U):
    '''
    Check that electrons without spin have no onsite attraction.

    Raises
    ------
    ValueError
    '''
    if np.any(U):
        raise ValueError('\n\nU must be 0 for spinless electrons: no two of them share a site.\n')


def site_hamiltonian(ham, n_sites):
    '''
    Check the Hamiltonian of a *System* with one orbital per site.

    Raises
    ------
    RuntimeError
        *get_ham* has not been called.
    ValueError
        More than one orbital per site.
    '''
    if ham is None or not ham.nnz:
        raise RuntimeError('\n\nRun method get_ham() first.\n')
    if ham.shape[0] != n_sites:
        raise ValueError('\n\nThe System must have one orbital per site.\n')


def attraction_matrix(V, n):
    '''
    Check the attractions between *n* sites: a sparse real symmetric matrix,
    zero on the diagonal.

    Raises
    ------
    ValueError
    '''
    if V.shape != (n, n) or V.dtype.kind not in 'iuf' or not np.all(np.isfinite(V.data)):
        raise ValueError('\n\nV must be a real number, or a finite real matrix of shape ({0}, {0}).\n'.format(n))
    if abs(V - V.T).max() > ATOL * abs(V).max() or np.any(V.diagonal()):
        raise ValueError('\n\nV must be symmetric, and zero on its diagonal (use U).\n')


def first_gap(val, shapes):
    '''
    Check a value of *delta0* of *bdg.bond_gap*.

    Raises
    ------
    ValueError
    '''
    if val.shape not in shapes:
        raise ValueError('\n\ndelta0 must give a number, or a 2x2 matrix for a spinful KSpace.\n')


def some_attraction(V):
    '''
    Check that an interaction acts on at least one pair.

    Raises
    ------
    ValueError
    '''
    if not len(V):
        raise ValueError('\n\nNo interaction: give U or V.\n')


def nonzero_start(delta):
    '''
    Check the first gap of *bdg.bond_gap*: zero stays zero.

    Raises
    ------
    ValueError
    '''
    if not np.any(delta) or not np.all(np.isfinite(delta)):
        raise ValueError('\n\ndelta0 must be finite, and nonzero on some pair.\n')


def coupled_bonds(values, var_name):
    '''
    Check the couplings of *meanfield.electron_lattice*.

    Raises
    ------
    ValueError
        At least one bond must be coupled.
    '''
    if not np.any(values):
        raise ValueError(f'\n\nParameter {var_name} must couple at least one bond.\n')


def bond_lengths(length):
    '''
    Check the bonds of *meanfield.electron_lattice*.

    Raises
    ------
    ValueError
        The two sites of a bond must be at different positions.
    '''
    if np.any(length < ATOL):
        raise ValueError('\n\nThe two sites of a bond must be at different positions.\n')


def spring_constants(springs):
    '''
    Check the spring constants of *meanfield.electron_lattice*.

    Raises
    ------
    ValueError
        They must be positive.
    '''
    if len(springs) == 0 or np.any(springs <= 0):
        raise ValueError('\n\nParameter K must hold positive spring constants.\n')


def springs_hold(held):
    '''
    Check that the springs of *meanfield.electron_lattice* hold the atoms.

    Raises
    ------
    ValueError
        No coupled bond may be free to change its length.
    '''
    if not held:
        raise ValueError('\n\nThe springs K leave a bond of beta free to change its length.\n')


def site_displacements(u, n_sites, dim):
    '''
    Check the displacements of the sites.

    Raises
    ------
    ValueError
        They must be finite, of shape (n_sites, dim).
    '''
    if u.shape != (n_sites, dim) or not np.all(np.isfinite(u)):
        raise ValueError(f'\n\nParameter displacements must be finite, of shape ({n_sites}, {dim}).\n')


####################################
# SEMICLASSICAL TRANSPORT
####################################


def orbital_operator(op, norb):
    '''
    Check an operator on the orbitals of a unit cell.

    Raises
    ------
    ValueError
        It must be a Hermitian matrix of shape (norb, norb).
    '''
    if op.shape != (norb, norb) or not np.allclose(op, op.conj().T):
        raise ValueError(f'\n\nThe operator must be a Hermitian matrix of shape ({norb}, {norb}).\n')


def field_direction(field):
    '''
    Check the direction of a magnetic field.

    Raises
    ------
    ValueError
        It must hold three finite numbers, not all zero.
    '''
    if field.shape != (3,) or field.dtype.kind not in 'iuf' or not np.all(np.isfinite(field)) \
            or not np.any(field):
        raise ValueError('\n\nParameter field must hold three real numbers, not all zero.\n')


def conducting(sigma):
    '''
    Check that a conductivity tensor can be inverted.

    Raises
    ------
    ValueError
        The model must conduct in every direction.
    '''
    s = np.linalg.svd(sigma, compute_uv=False)
    if not s[-1] > 1e-12 * s[0]:
        raise ValueError('\n\nNo resistivity: the model does not conduct in every direction '
                         'at this chemical potential.\n')


def relaxation_time(tau):
    '''
    Check a relaxation time: a positive number, or a function.

    Raises
    ------
    TypeError
        Parameter *tau* must be a real number or a function.
    ValueError
        Parameter *tau* must be positive.
    '''
    if not callable(tau):
        positive_real(tau, 'tau')


def relaxation_values(values, shape, vector):
    '''
    Check what a function *tau* returned for velocities of a given *shape*.

    Raises
    ------
    ValueError
        *tau* must return finite real numbers, positive relaxation times of
        shape (nk, n_bands) or, if *vector*, mean free paths (nk, n_bands, dim).
    '''
    if values.shape == shape and not vector:
        raise ValueError('\n\nIn a magnetic field *tau* must return relaxation times (nk, n_bands), '
                         'not vector mean free paths.\n')
    if values.shape not in (shape, shape[:2]) or values.dtype.kind not in 'iuf' or not np.all(np.isfinite(values)):
        raise ValueError('\n\nThe function *tau* must return finite real numbers, of shape {} or {}.\n'
                         .format(shape[:2], shape))
    if values.ndim == 2 and not np.all(values > 0):
        raise ValueError('\n\nThe relaxation times must be positive.\n')


def impurity_energies(energies):
    '''
    Check the energies of *boltzmann.impurity_scattering*.

    Raises
    ------
    ValueError
        *energies* must be a real number or increasing real numbers.
    '''
    frequencies(energies, 'energies')
    arr = np.atleast_1d(energies)
    if arr.ndim != 1 or not arr.size or np.any(np.diff(arr) <= 0):
        raise ValueError('\n\nParameter energies must be a number or an increasing list of numbers.\n')


def scattering_strength(strength, n_sites):
    '''
    Check the strength of the impurities on the sites of the cell.

    Raises
    ------
    ValueError
        *strength* must be a positive number, or one number per site,
        positive or zero, not all zero.
    '''
    arr = np.asarray(strength)
    if arr.shape not in ((), (n_sites,)) or arr.dtype.kind not in 'iuf' or not np.all(np.isfinite(arr)) \
            or np.any(arr < 0) or not np.any(arr > 0):
        raise ValueError('\n\nParameter strength must be a positive number, or a list of {} numbers, '
                         'positive or zero and not all zero.\n'.format(n_sites))


def scattering_states(density, energies):
    '''
    Check that impurities scatter at the given energies.

    Raises
    ------
    ValueError
        The model must have states at every energy.
    '''
    if np.any(density <= 0):
        raise ValueError('\n\nNo states to scatter into at the energies {}.\n'
                         .format(np.asarray(energies)[density <= 0]))


####################################
# DISORDER PROJECTED ONTO A BAND
####################################


def open_unit(var, var_name):
    '''
    Check if *var* is a real number in (0, 1).

    Raises
    ------
    TypeError
        Parameter *var* must be a real number.
    ValueError
        Parameter *var* must be in (0, 1).
    '''
    real_number(var, var_name)
    if not 0 < var < 1:
        raise ValueError('\n\nParameter {} must be in (0, 1).\n'.format(var_name))


def cylinder_potential(potential, width, norb):
    '''
    Check the onsite potential of *projected.HybridWannier.matrix*.

    Raises
    ------
    ValueError
        Parameter potential must be a finite real array of shape
        (n1, width, norb).
    '''
    if (potential.ndim != 3 or potential.shape[1:] != (width, norb) or not len(potential)
            or potential.dtype.kind not in 'iuf' or not np.all(np.isfinite(potential))):
        raise ValueError('\n\nParameter potential must be a finite real array of shape '
                                 '(n1, {}, {}).\n'.format(width, norb))


def wannier_tails(tail, tol):
    '''
    Check that the hybrid Wannier functions vanish before the end of the
    *n_k* cells they are computed on.

    Raises
    ------
    ValueError
        The Wannier functions do not fit in n_k cells.
    '''
    if tail >= tol:
        raise ValueError('\n\nThe Wannier functions still are {:.1e} at the end of the n_k cells: '
                                 'raise n_k (or tol).\n'.format(tail))


####################################
# TIME-DEPENDENT TRANSPORT
####################################


def driven_device(tr):
    '''
    Check that a **transport.Transport** has leads, and that its device and
    its leads are Hermitian.

    Raises
    ------
    ValueError
        The device has no lead, or is not Hermitian.
    '''
    if not tr.leads:
        raise ValueError('\n\nThe device has no lead: call add_lead first.\n')
    if abs(tr._ham - tr._ham.conj().T).max() > 1e-10 or not tr._exact(None):
        raise ValueError('\n\nThe device and its leads must be Hermitian.\n')


def drive_times(times):
    '''
    Check the output times of *transient.transient*.

    Raises
    ------
    ValueError
        Parameter times must be a 1D array of increasing times >= 0.
    '''
    if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)) or times[0] < 0 \
            or np.any(np.diff(times) <= 0):
        raise ValueError('\n\nParameter times must be a 1D array of increasing times >= 0.\n')


def lead_voltages(voltages, n_leads):
    '''
    Check the voltages of *transient.transient*.

    Raises
    ------
    TypeError
        Parameter voltages must be a dictionary {lead: function}.
    ValueError
        The leads must be among those of the device.
    '''
    if not isinstance(voltages, dict) or not all(callable(func) for func in voltages.values()):
        raise TypeError('\n\nParameter voltages must be a dictionary {lead: function of the time}.\n')
    for lead_ in voltages:
        lead_index(lead_, n_leads)


def drive_value(value):
    '''
    Check a voltage returned by a function of the time, and return it.

    Raises
    ------
    ValueError
        A voltage must be a finite real number.
    '''
    value = np.asarray(value)
    if value.shape != () or value.dtype.kind not in 'iuf' or not np.isfinite(value):
        raise ValueError('\n\nA voltage must be a finite real number at every time.\n')
    return float(value)


def device_term(mat, n):
    '''
    Check the time-dependent term of the device of *transient.transient*.

    Raises
    ------
    ValueError
        It must be n onsite energies or a Hermitian matrix of size n.
    '''
    if mat.shape != (n, n) or not np.all(np.isfinite(mat.data)) or abs(mat - mat.conj().T).max() > 1e-10:
        raise ValueError('\n\nParameter device must return the {0} onsite energies of the device '
                         'or a Hermitian matrix of shape ({0}, {0}).\n'.format(n))
