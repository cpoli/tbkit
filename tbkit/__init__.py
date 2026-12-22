# Copyright 2014 Charles Poli.
#
# This file is part of TBKIT.  It is subject to the license terms in the
# LICENSE file found in the top-level directory of this distribution and at
# https://github.com/cpoli/tbkit.

"""tbkit: build and solve Tight-Binding models."""

__version__ = "0.10.0"

__all__ = [
    "Lattice", "System", "Plot", "Propagation", "Save", "KSpace",
    "reciprocal_vectors", "OrbitalSystem", "Transport", "FloquetKSpace",
    "DrivenKSpace", "StepDrive", "step_drive",
    "MeanFieldResult", "hubbard_mean_field", "ExceptionalPoints", "Encircling",
    "find_exceptional_points", "error_handling",
]

# NOTE: these are explicit imports, not `from tbkit.<module> import *`.
# A wildcard import here would rebind the `tbkit.<module>` submodule
# attributes to the classes they define (since e.g. tbkit/lattice.py both
# *is* the submodule `tbkit.lattice` and defines a `lattice` alias of the
# same name), breaking `import tbkit.lattice as lattice`-style imports.
from tbkit.lattice import Lattice
from tbkit.system import System
from tbkit.plot import Plot
from tbkit.propagation import Propagation
from tbkit.save import Save
from tbkit.kspace import KSpace, reciprocal_vectors
from tbkit.orbital import OrbitalSystem
from tbkit.transport import Transport
from tbkit.floquet import FloquetKSpace, DrivenKSpace, StepDrive, step_drive
from tbkit.meanfield import MeanFieldResult, hubbard_mean_field
from tbkit.exceptional import ExceptionalPoints, Encircling, find_exceptional_points
import tbkit.error_handling
# Model I/O (tbkit.io): appended here to keep the list above untouched.
from tbkit.io import save_model, load_model, read_wannier90
__all__ += ["save_model", "load_model", "read_wannier90"]
# Wannier90 output and _tb.dat input; tbkit.interop (ASE, PythTB, TBmodels,
# Z2Pack, qsymm, pybinding, Kwant) imports those packages only when called
from tbkit.io import write_wannier90, read_wannier90_tb
__all__ += ["write_wannier90", "read_wannier90_tb"]

# Higher-order topology, moire supercells, self-consistent interactions
from tbkit.higher_order import CornerCharges, quadrupole_moment, corner_charges
__all__ += ["CornerCharges", "quadrupole_moment", "corner_charges"]
from tbkit.moire import SupercellKSpace, MoireKSpace, supercell, twisted_bilayer
__all__ += ["SupercellKSpace", "MoireKSpace", "supercell", "twisted_bilayer"]
from tbkit.meanfield import NonCollinearResult, hubbard_mean_field_noncollinear
from tbkit.bdg import BondGapResult, GapResult, bond_gap, s_wave_gap
__all__ += ["NonCollinearResult", "hubbard_mean_field_noncollinear", "GapResult", "s_wave_gap",
            "BondGapResult", "bond_gap"]
from tbkit.meanfield import (
    ElectronLatticeResult, HartreeFockResult, electron_lattice, hartree_fock, screened_coulomb)
__all__ += ["HartreeFockResult", "hartree_fock", "screened_coulomb",
            "ElectronLatticeResult", "electron_lattice"]
from tbkit.transport import RecursiveTransport
__all__ += ["RecursiveTransport"]
# Real-space and 3D topological diagnostics
from tbkit.topology import WeylPoints, find_weyl_points, bott_index
__all__ += ["WeylPoints", "find_weyl_points", "bott_index"]
# Analysis and plotting: standard k-paths
from tbkit.kspace import high_symmetry_path, cubic_path
__all__ += ["high_symmetry_path", "cubic_path"]
# Continuum (k.p) models discretized on a grid; sympy is imported on first use
from tbkit.continuum import discretize, discretize_symbolic
__all__ += ["discretize", "discretize_symbolic"]
# Wannier functions: projection and maximal localization
from tbkit.wannier import WannierFunctions, wannierize
__all__ += ["WannierFunctions", "wannierize"]
# Localization lengths of disordered strips by the transfer matrix, finite-size scaling
from tbkit.localization import Lyapunov, ScalingFit, level_spacing_ratio, lyapunov_exponents, scaling_fit
__all__ += ["Lyapunov", "ScalingFit", "level_spacing_ratio", "lyapunov_exponents", "scaling_fit"]
# Fits of model parameters to reference bands
from tbkit.fitting import BandFit, fit_bands
__all__ += ["BandFit", "fit_bands"]
# Exact diagonalization of small interacting clusters
from tbkit.manybody import FockSector, ExactResult, exact_diagonalization, project_interaction
__all__ += ["FockSector", "ExactResult", "exact_diagonalization", "project_interaction"]
# Crystal symmetry: space-group operations, irreps, indicators, symmetrization
from tbkit.symmetry import (Operation, Irreps, find_symmetries, irreps, rotation_indicator,
                                     inversion_indicators, corner_charge, symmetrize)
__all__ += ["Operation", "Irreps", "find_symmetries", "irreps", "rotation_indicator",
            "inversion_indicators", "corner_charge", "symmetrize"]
# Conversions to physical units: used as tbkit.units
import tbkit.units
__all__ += ["units"]
# Electrostatics of gated devices: Poisson solver, Hartree-Poisson self-consistency
from tbkit.electrostatics import Poisson, HartreePoissonResult, equilibrium_density, hartree_poisson
__all__ += ["Poisson", "HartreePoissonResult", "equilibrium_density", "hartree_poisson"]
# Semiclassical transport: used as tbkit.boltzmann
import tbkit.boltzmann
__all__ += ["boltzmann"]
# Time-dependent transport: used as tbkit.transient (its main function has the module's name)
import tbkit.transient
__all__ += ["transient"]
# Disorder projected onto one band
from tbkit.projected import HybridWannier, hybrid_wannier
__all__ += ["HybridWannier", "hybrid_wannier"]
