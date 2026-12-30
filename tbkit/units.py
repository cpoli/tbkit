r"""
Physical units: electronvolt, angstrom, tesla, kelvin and siemens.

tbkit is dimensionless. Energies are in the units of the hoppings, lengths
in those of the lattice, magnetic fields in flux quanta :math:`h/e` per unit
area, temperatures in units of energy (:math:`k_B = 1`) and conductances in
units of :math:`e^2/h`. Nothing changes by default. With hoppings in eV and
lengths in angstrom, this module converts the rest, in both directions::

    sys.set_magnetic_field(units.flux_density(10.))              # 10 tesla
    tr.thermoelectric(mu, units.thermal_energy(300.))            # 300 kelvin
    units.siemens(tr.transmission(energy, 0, 1))                 # G in siemens

=======================  =======================================  ==============
quantity                 tbkit, with eV and angstrom              converted to
=======================  =======================================  ==============
magnetic field           :math:`B/(h/e)`, per :math:`Å^2`         tesla
Zeeman energy            eV                                       from tesla
temperature              :math:`k_BT`, eV                         kelvin
conductance              :math:`e^2/h`                            siemens
2D conductivity          :math:`e^2/h`                            siemens
3D conductivity          :math:`e^2/h` per angstrom               siemens / m
velocity                 :math:`\partial E/\partial k`, eV Å      metre / second
time                     :math:`\hbar`/eV                         second
Seebeck coefficient      :math:`k_B/e`                            volt / kelvin
=======================  =======================================  ==============

The constants are the exact values of the SI of 2019, and for the electron
mass and the vacuum permittivity the CODATA 2022 values. All functions take
numbers or arrays.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

import tbkit.error_handling as error_handling

E_CHARGE = 1.602176634e-19
'''Elementary charge :math:`e` in coulomb (exact).'''
PLANCK = 6.62607015e-34
'''Planck constant :math:`h` in joule second (exact).'''
BOLTZMANN = 1.380649e-23
'''Boltzmann constant in joule per kelvin (exact).'''
ELECTRON_MASS = 9.1093837139e-31
'''Electron mass in kilogram (CODATA 2022).'''
EPSILON_0 = 8.8541878188e-12
'''Vacuum permittivity in farad per metre (CODATA 2022).'''
HBAR = PLANCK / (2 * math.pi)
'''Reduced Planck constant in joule second.'''

FLUX_QUANTUM = PLANCK / E_CHARGE * 1e20
r'''Flux quantum :math:`h/e` in tesla square angstrom, about 4.136e5.'''
K_B = BOLTZMANN / E_CHARGE
'''Boltzmann constant in eV per kelvin, about 8.617e-5.'''
MU_B = HBAR / (2 * ELECTRON_MASS)
r'''Bohr magneton :math:`e\hbar/2m_e` in eV per tesla, about 5.788e-5.'''
HBAR_EV = HBAR / E_CHARGE
r'''Reduced Planck constant in eV second, about 6.582e-16.'''
HBAR2_2M = HBAR**2 / (2 * ELECTRON_MASS) / E_CHARGE * 1e20
r'''Kinetic constant :math:`\hbar^2/2m_e` in eV square angstrom, about 3.810.'''
E2_EPS0 = E_CHARGE / EPSILON_0 * 1e10
r'''Coulomb constant :math:`e^2/\epsilon_0` in eV angstrom, about 180.95. The
interaction of two electrons in vacuum is E2_EPS0 / (4 pi r).'''
CONDUCTANCE_QUANTUM = E_CHARGE**2 / PLANCK
r'''Conductance :math:`e^2/h` (per spin) in siemens, about 3.874e-5.'''


def flux_density(tesla: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    r'''
    Magnetic field in flux quanta :math:`h/e` per square angstrom, the
    argument of *System.set_magnetic_field* for coordinates in angstrom.
    The flux per unit cell, *p/q* in *kspace.magnetic_supercell*, is this
    times the area of the cell.

    Parameters
    ----------
    tesla : Real number or array
        Field in tesla.

    Returns
    -------
    flux
        Same shape: the field in :math:`h/e` per square angstrom.

    Raises
    ------
    TypeError
        If *tesla* is not real.
    '''
    return error_handling.real_values(tesla, 'tesla') / FLUX_QUANTUM


def tesla(flux: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    '''
    Magnetic field in tesla, the inverse of *flux_density*.

    Parameters
    ----------
    flux : Real number or array
        Flux quanta per square angstrom.

    Returns
    -------
    field
        Same shape: the field in tesla.

    Raises
    ------
    TypeError
        If *flux* is not real.
    '''
    return error_handling.real_values(flux, 'flux') * FLUX_QUANTUM


def zeeman(tesla: float | NDArray[np.float64], g: float = 2.) -> float | NDArray[np.float64]:
    r'''
    Zeeman energy :math:`g\mu_BB/2` in eV: the coefficient of
    :math:`\sigma_z` in the onsite term of a spinful model, half of the
    splitting between the two spins.

    Parameters
    ----------
    tesla : Real number or array
        Field in tesla.
    g : Real number, default 2
        Landé factor.

    Returns
    -------
    energy
        Same shape as *tesla*, in eV.

    Raises
    ------
    TypeError
        If *tesla* or *g* is not real.
    '''
    error_handling.real_number(g, 'g')
    return error_handling.real_values(tesla, 'tesla') * g * MU_B / 2


def thermal_energy(kelvin: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    '''
    Temperature as an energy in eV, the *temperature* argument of tbkit.

    Parameters
    ----------
    kelvin : Real number or array
        Temperature in kelvin.

    Returns
    -------
    energy
        Same shape, in eV.

    Raises
    ------
    TypeError
        If *kelvin* is not real.
    '''
    return error_handling.real_values(kelvin, 'kelvin') * K_B


def kelvin(energy: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    '''
    Temperature in kelvin of a thermal energy in eV, the inverse of
    *thermal_energy*.

    Parameters
    ----------
    energy : Real number or array
        Energy in eV.

    Returns
    -------
    temperature
        Same shape, in kelvin.

    Raises
    ------
    TypeError
        If *energy* is not real.
    '''
    return error_handling.real_values(energy, 'energy') / K_B


def siemens(conductance: float | NDArray[np.float64], degeneracy: float = 1.) -> float | NDArray[np.float64]:
    '''
    Conductance in siemens. A two-dimensional conductivity has the same
    dimension: use it for *hall_conductivity* too. A three-dimensional
    conductivity in units of e^2/h per angstrom is *1e10 * siemens(sigma)*
    in siemens per metre. The resistance in ohm is the inverse.

    Parameters
    ----------
    conductance : Real number or array
        Conductance in units of e^2/h, as *Transport.transmission*.
    degeneracy : Real number, default 1
        Factor for what the model counts once: 2 for a spinless model of
        electrons.

    Returns
    -------
    conductance
        Same shape, in siemens.

    Raises
    ------
    TypeError
        If *conductance* or *degeneracy* is not real.
    '''
    error_handling.real_number(degeneracy, 'degeneracy')
    return error_handling.real_values(conductance, 'conductance') * degeneracy * CONDUCTANCE_QUANTUM


def velocity(slope: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    r'''
    Velocity :math:`\hbar^{-1}\partial E/\partial k` in metre per second.

    Parameters
    ----------
    slope : Real number or array
        Slope of a band in eV angstrom, at :math:`\hbar = 1`.

    Returns
    -------
    velocity
        Same shape, in metre per second.

    Raises
    ------
    TypeError
        If *slope* is not real.
    '''
    return error_handling.real_values(slope, 'slope') * 1e-10 / HBAR_EV


def seconds(time: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    r'''
    Time in seconds, from units of :math:`\hbar`/eV.

    Parameters
    ----------
    time : Real number or array
        Time in units of hbar/eV, as in *Propagation* with energies in eV.

    Returns
    -------
    time
        Same shape, in seconds.

    Raises
    ------
    TypeError
        If *time* is not real.
    '''
    return error_handling.real_values(time, 'time') * HBAR_EV


def volt_per_kelvin(seebeck: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    r'''
    Seebeck coefficient in volt per kelvin, from units of :math:`k_B/e`.

    Parameters
    ----------
    seebeck : Real number or array
        Seebeck coefficient in units of k_B/e, as *Transport.thermoelectric*.

    Returns
    -------
    seebeck
        Same shape, in volt per kelvin.

    Raises
    ------
    TypeError
        If *seebeck* is not real.
    '''
    return error_handling.real_values(seebeck, 'seebeck') * K_B
