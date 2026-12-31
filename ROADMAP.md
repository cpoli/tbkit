# Roadmap

What tbkit does not do yet. The comparison is first with
[Kwant](https://kwant-project.org) (quantum transport) and
[PythTB](https://www.physics.rutgers.edu/pythtb/) (band topology), the two
packages closest to tbkit's scope. Items 6 to 12 come from an audit
(2026-11-15) of the whole package against those two and against tkwant,
qsymm, pybinding, KITE, TBPLaS, sisl, Z2Pack, WannierTools, WannierBerri
and TBmodels, and against the history pages: what would someone doing or
teaching tight-binding physics look for and not find?

tbkit already covers more physics than Kwant or PythTB: band topology,
Hall and optical response, non-Hermitian and Floquet models, mean field,
moiré systems. The scattering matrix, conservation laws, finite
temperature and automatic lead attachment, including the completion of
ragged interfaces, are in place (see Done). For the scattering matrix,
scale is no longer the limit: with MUMPS, tbkit is as fast as Kwant or
faster up to 4x10^5 sites (see Done). On the physics side the
audit found three holes that the other packages fill in part and tbkit
did not at all: crystal symmetry (item 6), response at a finite wave vector
(item 7) and the semiclassical conductivity of a metal (item 11). It
found four more that a teaching package should fill:
exact diagonalization as the reference for mean field (item 9), spin
observables in transport (item 8), lattices without a unit
cell (item 10) and the scaling fit of a localization transition
(item 12). All seven are now done.

Items 13 to 15 come from a second review (2026-11-17), which asked a
different question: what stops someone from starting with tbkit, or from
moving to it from Kwant or PythTB? Its answer is that the missing physics
is not what holds adoption back. Getting existing models in and out,
ready-made models, a guide for users of the other packages and fitting
to bands come first, and the physics items follow in their previous order.

The items keep their numbers, because other notes cite them, so the
numbers are not the priority order. Item 5 (disorder projected onto a flat
band) is gone: its code is done (see Done), and what was left, a critical
exponent, is a research question. Every item has had its main pass, and so
have the left-outs that needed no outside data or package ("The left-outs"
under Done). What each item still leaves open is in its section; none of it
is planned. Items 16 to 22 (2026-12-27) are the plan for what comes next:
see "Goals and metrics" below.

Each item lists why it matters, the current state, and a sketch of the
approach. The project conventions (validation in `error_handling.py`, 100%
line coverage, an asserted gallery example, a history entry when there is
a breakthrough to tell) apply to all of them. In items 6 to 12 and in the
additions to items 1, 2 and 4, a reference or a number followed by
*(unverified)* was written from memory: check it against the primary
source before a test or a history entry relies on it.

## Goals and metrics (2027)

tbkit already covers more physics than the packages it is compared with, so
more physics is not what would make it the best choice for teaching and
research. Users, course material and outside validation are. Items 16 to 22
are the plan, in order.

**The number to optimize: courses and papers by other people that use
tbkit.** The others are there to move it. The baselines were taken on
2026-12-27 on the `roadmap-features` branch; the targets are for the end of
2027.

| Area | Metric | Baseline | Target |
|---|---|---|---|
| Main | courses using tbkit | none known | 3 |
| | papers using tbkit, by other people | none known | 5 |
| Education | exercises with an automatic check | 0 | 60 |
| | lecture modules | 0 (one long tutorial) | 10 |
| | examples that run in the browser | 0 of 153 | 40 |
| | time to a first band plot, for a new user | not measured | under 5 min |
| | students who finish a set task unaided | not measured | 80% |
| Research | published results reproduced, with reference and tolerance | a small set, in `paper/` | 50 |
| | independent cross-checks | 13 (6 Kwant, 7 PythTB) | 30, against 5 codes |
| | speed against Kwant and PythTB | 1.1 to 2x faster than Kwant with MUMPS (2.7x slower at 4x10^5 sites with SuperLU only); up to 2.3x faster than PythTB | never slower |
| Usability | public functions with a runnable docstring example | 0 | the 50 most used |
| | `import tbkit`, interpreter start included | 0.41 s | under 0.2 s |
| Adoption | PyPI downloads per month | 275 (Kwant 7,416; PythTB 7,915) | 1,500 |
| | outside contributors | 0 | 5 |

Downloads and stars are weak signals: bots and CI inflate the first. The
number of tests (1,230) and the line coverage (100%) are minimums to keep,
not targets.

To choose between two ideas, compare **people helped x how much it unblocks
them / effort**. Review the table every quarter. If the course modules are
not used after two quarters, talk to lecturers before writing more of them.

## 1. Performance and scale

**Why.** Many workflows (Wilson loops on fine meshes, `System.get_eig` on
large flakes, transport of 2D devices) started out dense and single-threaded.
Release 0.10.0 made most of the package faster, with unchanged results
(see Done); what is left is listed below.

**Now.** The sparse paths (KPM, the k-d tree neighbour search,
shift-invert, `RecursiveTransport`) cover part of this. The k-space
diagonalizations are batched over k and threaded, by default since
0.10.0 (`KSpace.set_workers`, see Done), and `tests/benchmark_kspace.py` times
them. The energies of transport and of `surface_spectral_function` are
threaded too (`set_workers`, see Done). The scattering matrix and the
scattering states factorize the sparse device, with MUMPS when
python-mumps is installed and the leads are wide (`Transport.solver`,
see Done), and by default every
transmission, conductance matrix, current and noise of `Transport`
comes from them (see Done). With an explicit broadening `eta`, the
same methods take only the columns of the Green's function on the lead
sites from one sparse factorization (see Done). `Transport.get_green`
computes only the requested rows and columns the same way, and
`self_energy` can return a sparse matrix; the full Green's function is
dense by nature.
Real-space `System.get_eig` is a full diagonalization, by
definition `O(N^3)` (LAPACK, threaded through BLAS), except for the
eigenenergies of long and narrow samples, solved as banded matrices; the
scalable paths are `get_eig_sparse` (shift-invert near a target energy),
`get_eig_window` (every eigenpair of an energy window by spectrum
slicing, see Done), `get_eig_region` (every eigenvalue in a rectangle of the
complex plane, for non-Hermitian Hamiltonians) and KPM. For large periodic
cells, `moire.sparse_bands` gives the bands nearest an energy from a sparse
`H(k)` (0.10.0). Spectrum slicing takes an overlap too.

**Not faster yet.** The speed pass on the modules of items 3 to 5, 8, 10
and 11 (see "Faster new solvers" under Done) gained nothing, or less than a
factor of 2, on `meanfield.electron_lattice`, `bdg.bond_gap` with several
orbitals, `Transport.density`, `current` and `source`,
`get_green(rows=, cols=)`, the banded `System.get_eig`,
`System.set_hopping_distance`, `Poisson.potential`, and
`projected.hybrid_wannier` and its `matrix`. Most of them already spend
their time in LAPACK, dense products or one sparse factorization: they need
another algorithm, not a rewrite. A second profile (2026-12-22) found no hot
spot outside those calls.

**At scale.** `tbkit.kpm` now has Chebyshev time evolution, the
spectral function `A(k, E)`, the optical conductivity and the
second-order optical conductivity besides `dos`, `ldos`, `conductivity`
and `hall_conductivity`, and `optical_conductivity` has its reactive
part and Hall components (see Done). `Propagation` takes its
Crank-Nicolson steps in blocks, by dense products or Chebyshev
expansions, and falls back to a sparse LU (see Done). Nothing of KITE's
list is missing. The second-order conductivity shares its work between
frequencies and probes the lattice by colours, which cut its cost for a
spectrum and its noise (see Done). Its energy integral still takes `O(M^4)`
operations, and its velocity gauge still cancels large terms at low
frequency, which a Fermi-sea formula like that of `hall_conductivity` would
avoid.

## 2. Interoperability and API limits

**Why.** People who use Kwant, PythTB or Wannier90 already have their
models. If tbkit cannot read them, moving means rewriting them. Before
this item, `io.py` read `_hr.dat` and tbkit's own archives, and nothing
else.

Done (0.9.0): see "Wannier90 output, `_tb.dat` and `tbkit.interop`" and
"Physical units" under Done. Left out:

- The position matrix elements of a `_tb.dat` model in the orbital
  magnetization, which needs `<0|H r|R>` and `<0|r H r|R>` (the `.uHu` file
  of Wannier90), in the spin Hall conductivity, which needs those of the
  spin times the position, in `screening.lindhard`, which needs those of
  `exp(iqr)`, and in the axion angle. They refuse such a model with
  `positions=True`.
- `paper/validation/pythtb_bridge.py` predates `interop.from_pythtb`,
  which does the same; the paper's cross-check could use the latter.

## 3. Time-dependent transport

Done (Unreleased): see "Time-dependent transport" under Done. Left out:
interactions (a potential that follows the
charge), superconducting leads, and a comparison with tkwant.

## 4. Interactions beyond on-site Hubbard mean field

Done (Unreleased): see "Hartree-Fock in k-space", "Hartree-Poisson",
"Pairing on bonds" and "Electrons coupled to the lattice" under Done. Left
out: a four-index interaction, and phonon dynamics (the lattice is
classical).

## 6. Crystal symmetry: operations, irreps, indicators, symmetrization

Done (0.8.0): see "Crystal symmetry" under Done. Left out of this
pass: the projective irreps on the zone boundary of nonsymmorphic
structures, cubic groups whose axes are not x, y, z, and magnetic groups;
the corner charge of spinful insulators; `higher_order.corner_charges` still
cuts quadrants, not thirds and sixths. The models a group allows come from
qsymm, whose Bloch models `interop.from_qsymm` imports.

## 7. Response at a finite wave vector: Lindhard function, RPA, plasmons

Done (Unreleased): see "Response at a finite wave vector" under Done. Left
out: non-orthogonal orbitals and non-Hermitian models, and the comparison
with TBPLaS, which needs a compiled install.

## 8. Spin densities, spin currents and torques

Done (Unreleased): see "Spin densities, spin currents and torques" under
Done. Left out: a published value of the orbital Hall conductivity to
compare with.

## 9. Exact diagonalization of small interacting clusters

Done (0.8.0): see "Exact diagonalization" under Done.

## 10. Aperiodic lattices: quasicrystals and amorphous networks

Done (Unreleased): see "Quasicrystals and amorphous networks" under Done.
Left out: a derivation of the fraction of confined states on the Penrose
tiling. The approximants converge to `81 - 50 tau = 0.0983`
*(unverified as a published value)*.

## 11. Semiclassical transport: conductivity, thermopower, Hall coefficient

Done (Unreleased): see "Semiclassical transport" under Done. Left out: the
comparisons with `conductivity_Ohmic` of WannierBerri and the
magnetoresistance of WannierTools.

## 12. Finite-size scaling of a localization transition

Done (Unreleased): see "Finite-size scaling" under Done. Nothing left out.

## 13. A library of named models

Done (0.9.0), with a `System` for the spinful models since (Unreleased):
see "Named models" under Done. Nothing left out.

## 14. Fitting a model to bands

Done (Unreleased): see "Fits to reference bands" under Done. Nothing left
out.

## 15. Migration guides from Kwant and PythTB

Done (0.9.0), with TBmodels and pybinding since (Unreleased): see
"Migration guides" under Done. Nothing left out.

## 16. Release, and a paper to cite

Why: researchers need a version on PyPI and something to cite. Current
state: 0.10.0 is on PyPI, the work since is in pull request #2, and the
paper is in `paper/`. Approach: merge, release, finish the paper and submit
it to SciPost.

## 17. Examples that run in the browser

Why: a student should try tbkit before installing anything. Current state:
the docs carry a JupyterLite site (tbkit is pure Python, so Pyodide installs
the PyPI wheel), with the SSH module of item 18 as its only content.
Approach: graphene, Haldane and Hofstadter next. A notebook runs the
released tbkit, so it can only use released functions.

## 18. A course in ten modules

Why: a lecturer can adopt a module, not a gallery. Current state: the SSH
module is done (Unreleased) and is the template: `docs/source/course/ssh.py`
is the single source of the student and solution notebooks, and
`tests/test_course.py` runs both. Approach: the 1D chain, graphene, SSH
(done), the Berry phase, Haldane, Kane-Mele, Landau levels, disorder,
transport and superconductivity. Each has learning goals, a notebook, about
six exercises and automatic checks.

## 19. A validation page

Why: a researcher has to trust a number before using it. Current state: the
cross-checks against Kwant and PythTB are in `paper/`, and the published
values are spread over the tests and the gallery. Approach: one page of the
docs, generated from the checks, with the reference, the tolerance and the
status of each result.

## 20. An easier first contribution

Why: tbkit has one maintainer. Current state: no `CONTRIBUTING.md`, issue
templates or GitHub Discussions. Approach: add the three, and label a few
small issues for newcomers.

## 21. Tests with real users

Why: two of the metrics above are not measured. Current state: none done.
Approach: watch 5 students and 2 researchers use tbkit, fix what stops
them, then ask 3 lecturers to try one module.

## 22. No new physics unless a user asks

Why: `kspace.py` alone has 4,926 lines, a lot for one maintainer. What items
1 to 15 leave open stays open until someone needs it.

## Done

- **The left-outs** (Unreleased, items 1 to 4, 6, 7 and 10 to 15). The
  CHANGELOG lists the functions; these are the checks.
  `System.get_eig_region` finds the spectrum of the dense matrix on 158
  small cases, counted by the winding of the determinant; 244 eigenvalues
  of a sample of more than 10,000 sites take 52 s.
  `nonlinear_optical_conductivity` takes 1.7 s instead of 5.9 s for 12
  frequencies at 128 moments, with 2 to 3 times less noise in 2D.
  `Transport.bound_states` gives the closed forms of an impurity, of a short
  Josephson junction and of a bound state in the continuum. It counts a
  state coupled to the leads by less than 1e-7 as bound, and can miss one
  that decays over more than `n_cells` cells.
  `spin_susceptibility` equals the derivative of self-consistent mean fields,
  and its spin waves approach those of the Heisenberg model (1.4% at
  U = 16 t). `corner_charge` agrees with the charge counted on C2, C3 and C6
  flakes. The Penrose approximants give a fraction of confined states that
  tends to 0.0983.

- **Faster new solvers** (Unreleased, item 1): the modules of items 3 to 5,
  8, 10 and 11, timed against their first version on small problems.
  `hartree_poisson` 25 to 31 times faster, `equilibrium_density` 17 to 29,
  `Poisson.coulomb` 23, `transient` 16 to 29, `pulse_excitations` 44,
  `random_points` 20, `tbkit.boltzmann` 8 to 19, the tilings 3,
  `bond_gap` with one orbital 7, `localization_length` 2. New algorithms: a
  recursion over layers for many energies at once
  (`transport._LayeredGreen`), the lead modes of many energies together, a
  Cholesky factorization by layers in `Poisson`, and an integral equation in
  `transient`. Results change by 2e-4 at most, in `transient`,
  `magnetoconductivity` (whose default `step` is now 0.04), the 3D
  `hall_coefficient` and `hartree_poisson` with a bias; the others agree to
  rounding or to the tolerance of the solver.

- **Time-dependent transport** (Unreleased, item 3): `tbkit.transient`.
  Each scattering state is followed under time-dependent voltages and
  device terms, by an integral equation on the driven sites, with
  semi-infinite leads. Checks: a pulse on a chain equals the exact evolution
  of a long closed chain to 2e-6 (currents) and 1e-6 (densities); a voltage
  step settles on the Landauer current of the biased device to 1e-5; the
  charge entering equals the change in the device to 1e-6.
  `transport/plot_levitons.py`: Lorentzian pulses of integer charge leave
  no hole. Limits: a pulse much narrower than the inverse bandwidth needs an
  explicit `dt`, which selects the Runge-Kutta steps of the source-sink
  method (Gaury, Weston, Waintal et al.); so do, automatically, kernels
  above 512 MB. There the ends of the leads reflect part of the slow waves
  (0.2 to 0.4% of the charge of a slow pulse at t = 640 with the default
  leads), which `n_cells` cures.

- **Disorder projected onto one band** (Unreleased, item 5):
  `tbkit.projected.hybrid_wannier`, by parallel transport, and
  `HybridWannier.matrix` and `localization_length`. Checks: the variances of
  the functions equal the quantum metric averaged over the zone to 1e-10,
  and the spectrum of `PVP` its exact diagonalization to 1e-9. At
  the band centre M/ξ stays between 0.92 and 0.98 for M = 6 to 16 in a Chern band,
  and grows with M in a trivial one. Limits: *tol* matters when ξ is as short
  as the reach of the functions; the dispersion of the band is dropped; one
  band only, and white-noise disorder only in `localization_length`.

- **Semiclassical transport** (Unreleased, item 11): `tbkit.boltzmann`,
  at a constant relaxation time. Checks: the Mott
  formula and the Wiedemann-Franz ratio at low temperature; the Drude weight
  of `optical_conductivity` within 1%; `-1/ne` and `+1/n_h e` at the two
  ends of a square band, with one sign change at half filling, and Ong's
  area; no magnetoresistance for one isotropic band, `(w_c tau)^2` for
  compensated bands, no saturation on open orbits.

- **Quasicrystals and amorphous networks** (Unreleased, item 10):
  `Lattice.from_points`, `System.set_hopping_distance` and
  `get_bonds_within`, and four generators in `lattices`. Checks: the gaps of
  the Fibonacci chain carry `p + q/tau` modulo 1 with integers; 9 to 10.5%
  of the bulk states of a Penrose flake are at E = 0, with one confined
  state exact on 10 vertices; on a random network the Bott index has the
  magnitude 1, agrees with the mean local Chern marker within 0.15, and the
  conductance in the gap is one quantum.

- **Spin densities, spin currents and torques** (Unreleased, item 8):
  `Transport.density`, `current` and `source` for any operator on a site,
  any Hermitian operator in `spin_hall_conductivity`, and
  `boltzmann.edelstein_susceptibility`. Checks: the identity gives `ldos`
  and `bond_currents`; the divergence of the current equals the source; a
  conserved spin gives the difference of its two blocks; the three
  operators of Kwant 1.5 on a Rashba strip agree to 1e-14 (its spin current
  is not symmetrized between the two sites of a bond, tbkit's is).

- **Physical units** (Unreleased, item 2): `tbkit.units`, functions that
  convert at the boundary; nothing in the package changes its conventions.
  `magnetic_field/plot_graphene_in_tesla.py` gives the 100 meV first Landau
  level of graphene at 10 T.

- **Green's functions by blocks, banded and generalized eigensolvers**
  (Unreleased, item 1): `get_green(rows=, cols=)`,
  `self_energy(sparse=True)`, `System.get_eig` on narrow samples and
  `get_eig_window` with an overlap. The CHANGELOG has the timings.

- **Electrons coupled to the lattice** (Unreleased, item 4):
  `meanfield.electron_lattice`, bonds that relax against springs, with the
  interactions of `hartree_fock`. Checks: rings against
  `manybody.exact_diagonalization`; the half-filled chain dimerizes, its gap
  approaches the weak-coupling law within 2%; it melts with temperature; a
  soliton spread over several sites holds one midgap level.

- **Pairing on bonds** (Unreleased, item 4): `bdg.bond_gap`. Checks: the
  on-site case equals `s_wave_gap`, the bond case a finite torus; extended
  s-wave wins up to a filling of 0.3 and d-wave from 0.6 on the square
  lattice, whose density of states is linear at the nodes.

- **Hartree-Poisson** (Unreleased, item 4): `tbkit.electrostatics`, a
  finite-difference `Poisson` solver between gates and `hartree_poisson`,
  for closed samples and `Transport` devices, at zero or finite bias. Checks:
  analytic capacitors, the 3D Coulomb potential, first order in the
  interaction, and the series law `1/C = 1/C_geo + 1/C_q` for graphene.

- **Finite-size scaling** (Unreleased, item 12): `localization.scaling_fit`,
  a polynomial in `(W - W_c) M^(1/nu)` and one irrelevant variable `M^y`,
  weighted by the errors, on the least squares of `fit_bands`
  (`fitting._least_squares`), with the goodness of fit and bootstrap
  intervals. `localization.level_spacing_ratio` moved out of
  `plot_anderson_transition.py`. Data from a known scaling function give
  back its parameters, and the intervals cover them as often as they
  should. `disorder/plot_anderson_scaling_fit.py`: at 0.1% errors, with
  the parameters of Slevin and Ohtsuki (checked against their Table I),
  one-parameter scaling is rejected and the corrections recover W_c and ν.
  Its own bars (M = 6 and 8, 60000 and 25000 slices) give W_c = 16.20
  (15.73, 16.55) and ν = 1.27 (0.98, 1.83), against 16.54 and 1.57. Bars
  of this size cannot resolve the correction term.

- **Hartree-Fock in k-space, extended interactions** (Unreleased, item 4,
  first two bullets): `meanfield.hartree_fock`, with on-site U and a
  density-density V on any bonds, spinless or spinful, and
  `meanfield.screened_coulomb` (Yukawa or two gates). The same iteration
  as the real-space solvers; the result is a `KSpace`. Checks: equal to
  `hubbard_mean_field` and `hubbard_mean_field_noncollinear` on the torus
  of the same mesh, and with V to a direct Hartree-Fock on that torus;
  against `manybody.exact_diagonalization`, the energy is exact to first
  order in the interaction and always an upper bound; the square lattice
  orders between 0.99 and 1.01 of the `U_c` of
  `screening.stoner_interaction`; its spin- and charge-density waves
  exchange at V = U/4, where the correlations of an exact 8-site cluster
  jump too. Limits: the Thouless check only sees orders of the given
  cell, and at T = 0 an order melting into a metal with a degenerate Fermi
  level may not converge (a small temperature cures it). Not done: a
  full four-index interaction and the projection onto a few moiré bands.

- **Response at a finite wave vector** (Unreleased, item 7): the new
  module `tbkit.screening`. `lindhard` sums over one `_eigs` call for every
  q on the mesh (a second one off it), with the sign of `dn = chi_0 dV`, so
  the Stoner criterion reads `U |chi_0(Q)| = 1`. Checks: equal to
  `meanfield._response` on a 6x6 honeycomb torus to 1e-15, at T = 0 and 0.2,
  orbital by orbital; within 1% of the closed form of the chain, with its
  peak at 2k_F; `D q^2 / w^2` with the Drude weight of
  `optical_conductivity` to 0.3% at the smallest q; the constant static
  response of doped graphene below 2k_F to a few percent.
  `hubbard_mean_field` leaves the paramagnet between 0.995 and 1.005 of the
  `U_c` of `stoner_interaction`, at (π, π). The plasmon of graphene follows
  `sqrt(2 e^2 E_F q / kappa)` within 3% at small q, and `n^(1/4)`: the
  papers' closed forms of the dynamical polarization were not compared.
  `impurity_ldos` (T-matrix) equals a direct inversion on the torus to
  1e-15, and the vacancy limit the torus without the site to 1e-10;
  `quasiparticle_interference` shows the contour at 2k. Three examples in
  `examples/screening/`.

- **Fits to reference bands** (Unreleased, item 14): `fit_bands` in
  the new module `tbkit.fitting`, with SciPy's `least_squares`. The model
  is a `KSpace` with value functions or a function that builds one, for
  onsite energies, overlaps and Slater-Koster integrals. The Jacobian is
  `<u|dH/dp - E dS/dp|u>`, diagonalized in degenerate levels, and equals
  the finite-difference one to 1e-6. Known parameters come back from a
  displaced start, and those of noisy bands scatter as their covariance
  says. `models/plot_fitting_bands.py`: three shells reproduce the
  Wannier90 graphene bands better than first neighbours, band by band.

- **Faster solvers, builders and responses** (0.10.0, item 1): vectorized
  and threaded rewrites across the package, checked against the previous
  code; the CHANGELOG has the timings and the few behaviour changes. New
  algorithms: optimal damping and Newton steps with a Thouless stability
  check in `meanfield` (`method='linear'` restores the old mixing),
  Newton-GMRES in `bdg.s_wave_gap`, preconditioned conjugate gradients
  and Anderson mixing in `wannier.wannierize`, blocks of Crank-Nicolson
  steps in `Propagation`, matrix-free Lanczos in
  `manybody.exact_diagonalization`, and the k-d tree from 200 sites (64
  on a torus) in `System`. New API: `moire.sparse_bands`, the bands
  nearest an energy from a sparse `H(k)` (8 bands of the 11908-orbital
  cell at 1.05° in 4.9 s per k-point, against 299 s dense), now used by
  `moire/plot_magic_angle_twisted_bilayer.py`; and `set_workers` in
  `kpm`, `dos` and `manybody`. `KSpace` uses up to 8 threads by default.
  Two fixes: `Lattice.remove_dangling` on stacked sites, and the adaptive
  refinement of the Berry-curvature responses, which depended on rounding
  noise.

- **Migration guides** (0.9.0, item 15; TBmodels and pybinding
  Unreleased): `coming_from_kwant.rst`, `coming_from_pythtb.rst`,
  `coming_from_tbmodels.rst` and `coming_from_pybinding.rst`, linked from the hub page
  `coming_from.rst`. Each starts with
  the one-line `tbkit.interop` conversion, then a side-by-side table of
  the same tasks and the differences of convention: hopping values are
  `H_ij` with no sign added in all three codes, a Kwant hopping value
  function and a tbkit Peierls phase give the phase of the same `H_ij`
  (the two matrices compared element by element, outside CI), PythTB takes reduced k and puts the
  orbital positions in its Bloch phases while tbkit's `get_ham` uses
  the periodic gauge (Berry phases agree with `positions=True`; the
  *unverified* of the item for 2.0 is now checked: the two `H(k)` differ
  by the diagonal unitary of the positions), and
  PythTB unwraps a line of Berry phases. One model per page ported line
  by line, the other package's half shown and not run
  (`docs/source/migration/original/`), tbkit's half run in the `docs`
  CI job with its assertions: Kwant's tutorial wire with a field window
  (conductances equal to Kwant 1.5's to 1e-12), and the Haldane model of
  `pythtb.models` (bands, C = -1 and Berry phases equal to PythTB 2.0's
  to 1e-12).
- **Spectrum slicing** (0.9.0, item 1):
  `System.get_eig_window(e_min, e_max, eigenvec, n_slice)` (also
  `OrbitalSystem`, without an overlap). The number of eigenvalues below
  an energy from Sylvester's law of inertia (negative pivots of SuperLU
  with a symmetric permutation and diagonal pivots, `system._inertia`;
  dense count if SuperLU exchanges rows), bisection until each slice
  holds at most `n_slice`, and shift-invert Lanczos with deflation per
  slice (`system._slice_pairs`): passes on `P (H - sigma)^-1 P` until the
  slice gives as many independent eigenvectors as its count, since
  Lanczos alone missed copies of the eight-fold level at `E = -t` of a
  clean graphene flake, and once returned a vector twice. Checked
  against the dense spectrum (values, residuals, orthonormality) with
  zero modes on a split point and degenerate levels larger than a slice;
  320 states of a 28,800-site disordered flake in 8 s, their number
  within 2.2% of the KPM density of states. Example:
  `large_scale/plot_spectrum_slicing.py`.

- **Second-order optical conductivity by KPM** (0.9.0, item 1):
  `kpm.nonlinear_optical_conductivity(ham, derivatives, omega1, omega2,
  component)`, as KITE's `conductivity_optical_nonlinear`, in the
  velocity gauge, with `KSpace.finite_derivatives` for the vertices
  `h^{ab...}`. The density matrix to second order, with the occupations
  moved onto one state at a time by partial fractions (which needs
  `2 eta` at `omega_1 + omega_2`), gives three traces with one delta
  function and two Green's functions, expanded in the moments
  `Tr[T_m h^a T_n h^b T_p h^c]` (one tensor serves both orders of b and
  c), plus two-index and one-index moments of `h^ab`, `h^bc` and
  `h^abc`. Checked: against the sum over eigenstates of the density
  matrix (the error falls as `(pi a / M eta)^2`, 19% to 0.5% for M = 64
  to 512); the mirror relations of gapped graphene and zero response
  with inversion; and, as `eta -> 0`, the length-gauge
  `optics.shift_current` on the Rice-Mele chain (0.972, 0.988, 0.995 at
  eta = 0.04, 0.02, 0.01), so the velocity gauge is exact in the
  tight-binding basis. The reference of Joao and Lopes (J. Phys.:
  Condens. Matter 32, 125901 (2020)) was written from memory and is
  *unverified*; the formula was derived independently. Example:
  `large_scale/plot_kpm_nonlinear_optical_conductivity.py`.

- **Wannier90 output, `_tb.dat` and `tbkit.interop`** (0.9.0, item
  2 without its units bullet). `io.write_wannier90` (`_hr.dat`,
  `_tb.dat`, `.win`, `_centres.xyz`) and `io.read_wannier90_tb`, whose
  position matrix elements the Berry-curvature and optical responses
  use with `positions=True`: `KSpace._position_hop`, the velocity
  `i[H, r]` in `_bloch_derivatives` and the curvature of the Wannier
  connection in `_kubo` (Wang, Yates, Souza and Vanderbilt 2006),
  validated on a model rewritten in a k-dependent basis.
  `tbkit.interop`: ASE (`Lattice` both ways), PythTB 1.x and 2 (both
  ways, spinful too), TBmodels (with its HDF5 file), Z2Pack (`H(k)` and
  `hm.System`), qsymm (`BlochModel`), pybinding (`Lattice` both ways,
  `Model` in), Kwant (`System` and `Transport` with its leads out, as
  `ModesLead`s with their conservation laws; finalized systems in, and,
  Unreleased, a `Builder` in with `from_kwant_builder`: a crystal as a
  `KSpace`, a device as a `Transport` with its leads and their
  conservation laws; its value functions are evaluated at the given
  parameters, and its other symmetries are not imported). Each
  checked against the package itself where installed (bands, Chern and
  Z2 invariants, symmetry groups, transmissions); CI runs stand-ins.
  PythTB 2.0 does include the orbital positions in its Bloch phases
  (convention 1), as 1.x did.

- **Named models** (0.9.0, item 13): `tbkit.models`, one
  function per model, with the parameters of the original paper as
  keyword arguments, returning a `KSpace`: `ssh`, `rice_mele`,
  `rice_mele_pump` (the Thouless pump as a 2D model), `kitaev_chain`,
  `haldane`, `qi_wu_zhang`, `kane_mele`, `bhz`, `tmd_three_band`
  (Liu et al. 2013, with `TMD_PARAMETERS` for the six MX2 and the
  spin-orbit coupling of their Table IV), `topological_insulator_3d`
  and `weyl_semimetal`. `tests/test_models.py` checks each model's
  invariant in each phase (`berry_phase`, `chern_number`,
  `z2_invariant`, `parity_z2`, `z2_indices_3d`, `majorana_number`,
  `find_weyl_points`) and the TMD Hamiltonian against Eq. (4)-(10) of
  the paper (gap 1.663 eV at K for MoS2, valence splitting 2 lambda).
  Twenty-four gallery examples now call the library; those whose subject
  is how a model is built (`plot_pipeline_bridges`, `plot_save_load`,
  `plot_kp_theory_on_a_lattice`) and the variants (non-Hermitian,
  disordered flakes, other hopping patterns) keep their own. The README
  instance is `system`, not `sys`.

- **MUMPS and Schur complements in transport** (0.9.0, item 1):
  `Transport.solver` (`'auto'`, `'mumps'`, `'superlu'`). Every sparse
  solve of `Transport` goes through `transport._solve`. With the optional
  python-mumps and leads of 50 orbitals or more, the lead quantities
  (`smatrix`, transmissions, noise, with or without `eta`) come from the
  Schur complement of the device on the lead sites, with a fallback to a
  full factorization when the device cut from its leads is singular at
  the energy; the states and currents come from a full MUMPS
  factorization. Narrow or small devices, the threads of `set_workers`
  and installations without python-mumps keep SuperLU. On the paper's
  benchmark tbkit is 1.1 to 2 times faster than Kwant from 400 to
  409,600 sites (11.5 s against 17.2 s at the largest, timed again with
  0.10.0); with SuperLU, Kwant is 2.3 to 2.7 times faster from 10^5 sites.
  Not done: a criterion for `'auto'` that sees a wide device behind
  narrow leads (it needs `solver = 'mumps'` set by hand), and
  python-mumps in CI (the tests use a NumPy stand-in there, and the
  library itself where it is installed).

- **Crystal symmetry** (0.8.0, item 6): `tbkit.symmetry`.
  `Operation` (rotation or reflection, translation, orbital matrix,
  antiunitary flag; `Operation.about` a centre, products and powers)
  and its representation `U_g(k)` on the Bloch basis (the permutation of
  the orbitals, with the phase of the lattice vector that brings each
  image back into the cell, and the spin-1/2 rotation with `spin=True`);
  `KSpace.symmetry_error(op)` takes one. `find_symmetries` tries the
  operations of the Bravais lattice with the translations that map the
  positions onto themselves, about a common centre when the structure is
  symmorphic. `irreps`: the little group, the characters of each level
  and their decomposition on the tables of the ten 2D point groups and of
  T, Th, O, Td, Oh (spinless, symmorphic); `plot_bands(irreps=)`.
  `rotation_indicator` (C mod n from the C_n eigenvalues, Fang, Gilbert
  and Bernevig 2012), `inversion_indicators` (z4 and the weak z2, Khalaf,
  Po, Vishwanath and Watanabe 2018), `corner_charge` (C4, Benalcazar, Li
  and Hughes 2019); `symmetrize` (group average of `H(R)`, as TBmodels);
  `higher_order.corner_charges(..., background=)`. Checked: 12 unitary
  operations for graphene (24 with time reversal), 6 + 6 with a
  sublattice mass and with the Haldane flux, 24 for Kane-Mele with or
  without Rashba, the same counts from qsymm 1.4 for graphene, mass and
  Haldane; `H(gk) = U H(k) U^dagger` for each; the Dirac point is E of
  C3v and splits into ¹E, ²E of C3 with the mass; compatibility of the
  characters along Γ-M-K-Γ; s and p of a cubic crystal A1g and T1u at Γ;
  orthonormal tables; C mod 4, 2 of Qi-Wu-Zhang and C mod 3, 6 of
  Haldane against `chern_number`; `(z4 mod 2; z2)` against
  `z2_indices_3d` in four phases, and z4 = 2 for two strong copies whose
  Z2 indices vanish; the corner charge 1/4, 0, 1/2 against the quadrants
  of 8x8 flakes; `symmetrize` leaves symmetric models unchanged, makes a
  noisy `read_wannier90` file exactly degenerate at K with zero
  `symmetry_error`, and equals TBmodels 1.4 to 1e-15. Examples
  `tight_binding/plot_irreps_of_graphene_bands.py` (history entry 1936
  in `models_breakthroughs.rst`), `tight_binding/plot_symmetrizing_a_wannier90_model.py`,
  `topology/plot_chern_number_from_rotation_eigenvalues.py` (entry 2012)
  and `topology/plot_symmetry_indicators.py` with
  `higher_order/plot_corner_charge_from_rotation_eigenvalues.py` (entry
  2017, symmetry indicators and topological quantum chemistry, in
  `topology_breakthroughs.rst`). The references were written from memory
  and are not yet checked against the publishers' records.

- **Sparse broadened transport, sparse Crank-Nicolson, complex KPM
  optical conductivity** (0.8.0, item 1). `Transport`: with an
  explicit `eta`, the Caroli transmissions, transmission eigenvalues,
  conductance matrix and bond currents take the columns of `G^r` on the
  lead sites from one `splu` of `E + i eta - H - sum Sigma`
  (`Transport._green_columns`); checked against the dense `get_green` to
  1e-10, and `Transport.ham` is never built. `Propagation`: one `splu`
  per Hamiltonian instead of a dense inverse, checked against the dense
  step to 1e-12 (also non-Hermitian and along a pumping cycle); 100 steps
  on 22,500 sites in 0.3 s. `kpm.optical_conductivity(..., vel_b=,
  part=)`: Hall components and the reactive part, a principal value over
  the transition spectral function `S_ab(nu)`; on a 12x12 Haldane torus
  with the exact trace, `Re sigma_yx(omega -> 0)` is `C` to 1% and
  `Re sigma_yx`, `Im sigma_xx` below the gap match
  `optics.optical_conductivity` within 1-2%. Example
  `large_scale/plot_kpm_optical_hall_conductivity.py` (7,200 sites,
  clean and disordered).

- **Chebyshev time evolution, spectral function, optical conductivity**
  (0.8.0, item 1): `kpm.time_evolution` (Bessel coefficients,
  truncated at `tol`; Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967
  (1984), checked against the publisher's record), also
  `Propagation.get_propagation(..., method='chebyshev')`;
  `kpm.spectral_function` (plane wave per sublattice, moments in pairs);
  `kpm.optical_conductivity` (`Re sigma_xx`, Kubo-Greenwood with the
  two-index moments of `conductivity`, any Fermi level and temperature).
  Checked: `expm` to 1e-12 and Crank-Nicolson to its O(dt^2) error; the
  chain's `<x^2> = 2 t^2 tau^2` to 1e-10; `moire.unfold` on a 6x6
  disordered supercell to 1e-10; the exact Chebyshev-broadened
  Kubo-Greenwood sum to 1e-3 (the energy quadrature); the universal
  `pi/4 e^2/h` and `optics.optical_conductivity` within 3-5% on a
  45,000-site torus (16 random vectors; 4 give about 10% of noise).
  Examples `large_scale/plot_chebyshev_time_evolution.py` (history
  entry 1984 in `models_breakthroughs.rst`, now 17),
  `large_scale/plot_kpm_spectral_function.py`,
  `large_scale/plot_kpm_optical_conductivity.py`.

- **Exact diagonalization** (0.8.0, item 9): `tbkit.manybody`.
  `FockSector` holds the basis of a sector (N_up, N_down), or of spinless
  fermions, as bit patterns; `exact_diagonalization(ham, n_up, n_dn, U,
  V)` builds the sparse Hamiltonian with one vectorized pass per bond
  (fermion signs by popcount, no loop over configurations) and returns
  the lowest states (dense below 1500 states, else `eigsh`; 12 sites at
  half filling in about 2 s), with densities, double occupancy, density
  and spin correlations and the total spin. For flat bands,
  `project_interaction` projects V onto Bloch states, and
  `exact_diagonalization(..., W=, momentum=)` takes the resulting
  two-body interaction in one sector of total momentum.
  `KSpace.finite_ham(..., twist=)` gives twisted boundary conditions.
  Checked: the dimer energy and `4t^2/U`; U = 0 against the filled
  levels; a brute-force Jordan-Wigner build; the Nagaoka example, whose
  inline Fock-space code it replaced. Examples:
  `correlations/plot_exact_diagonalization_vs_mean_field.py` (the
  energy and local moment of `hubbard_mean_field` against the exact ones
  on an 8-site ring, the Heisenberg limit), and two history entries in
  `interactions_breakthroughs.rst` (now 14):
  `correlations/plot_lieb_wu_hubbard_chain.py` (1968; rings of up to 12
  sites against the Lieb-Wu energy and Mott gap, which they reproduce
  within 0.5% once extrapolated) and `correlations/plot_fractional_chern_insulator.py`
  (2011; checkerboard flat band at filling 1/3 on a 4x6 torus, three
  ground states at momenta (0, 0), (0, 2), (0, 4) and their spectral
  flow under flux insertion). The references of both entries were
  checked against the publishers' records.

- **Transfer-matrix localization length** (0.8.0):
  `localization.lyapunov_exponents(h0, v, energies, disorder, n_slices)`
  returns the Lyapunov exponents and the localization length of a long
  strip with box disorder (MacKinnon and Kramer 1981), with errors from
  pieces of the strip, several energies on the same strip, and couplings
  to more than one slice. Slices are drawn and discarded, never stored.
  Example: `disorder/plot_transfer_matrix_localization_length.py`
  (Thouless's formula, and the crossing of the 3D Anderson transition);
  history entry 1981 in `fields_breakthroughs.rst`.

- **Longer sublattice tags** (0.8.0): tags of up to 8 characters
  (`'Mo'`, `'Se1'`) in `Lattice.coor` (`'U8'`) and `System.hop`
  (`'U16'`). Bond selectors take a pair of tags, `('Mo', 'S')`, matched
  on the tags of the two sites, so concatenations cannot collide;
  `'ab'` strings, `'U1'` arrays for `add_sites` and old archives keep
  working.

- **Blocking type check and live releases** (0.8.0): `mypy tbkit`
  passes (the NumPy >= 2.3 stub errors were fixed module by module), so
  the `typecheck` job no longer has `continue-on-error`. The release
  workflow is active: PyPI trusted publishing, the `pypi` environment and
  Zenodo, which published 0.7.0 with its DOI (in `CITATION.cff` and the
  README).

- **38-fold non-Hermitian symmetry classes history breakthrough**
  (0.7.0): `KSpace.non_hermitian_class` names the class of
  Kawabata, Shiozaki, Ueda and Sato (2019) from up to seven operators
  (TRS, PHS, CS and their dagger partners, SLS, pseudo-Hermiticity),
  closed under products, as `tenfold_class` does for the Hermitian
  classes; `canonical=True` folds the 54 names of their tables into the
  38 classes. `symmetry_error(..., transpose=True)` checks symmetries
  with H^T or H^dagger. The 2018/2019 entry in `driven_breakthroughs.rst`
  (now 12) has its asserted example `non_hermitian/plot_38_fold_way.py`.
  This was the last candidate of the former item 6 (history
  breakthroughs); interactions and driven have 12 entries each.

- **Flat-band superconductivity history breakthrough** (0.7.0):
  `bdg.superfluid_weight` (curvature of the BdG grand potential in a
  vector potential) and the 2015 Peotta-Törmä entry in
  `interactions_breakthroughs.rst` (now 12), with its asserted example
  `superconductivity/plot_flat_band_superconductivity.py`. The passing
  mention in the 1980 quantum-metric entry moved into it.

- **The rest of `Transport` on the sparse factorization** (0.7.0):
  `transmission_matrix`, `conductance_matrix`,
  `four_terminal_resistance`, `bond_currents`, `local_currents`,
  `transmission_eigenvalues`, `shot_noise` and `fano_factor` default to
  `eta=None`: S-matrix blocks and scattering states from one `splu` per
  energy, never the dense device. An explicit `eta` keeps the dense
  Caroli path.

- **Batched per-k loops** (0.7.0): `biorthogonal_berry_curvature`
  (one stacked `eig` and link determinants over the mesh),
  `quantum_geometric_tensor` (one batched diagonalization, now also over
  many k-points) and the Floquet `get_ham` (`DrivenKSpace._hams`: all
  k-points evolved together, one stacked exponential per step).

- **Threads over energies** (0.7.0): `Transport.set_workers` and
  `RecursiveTransport.set_workers` run the energies of `transmission`,
  `shot_noise`, `fano_factor` and the Fermi-window integrals in a
  `ThreadPoolExecutor`; `surface_spectral_function` spreads its k-points
  (and chunks of energies) over the `KSpace` workers.

- **Driven and open systems history breakthroughs** (0.6.0): five
  entries in `driven_breakthroughs.rst` (now 11), each with its own
  asserted example: Landau-Zener tunnelling and Zener breakdown
  (1932/1934), dynamic localization and coherent destruction of
  tunnelling (1986/1991), discrete optics in waveguide arrays
  (1999/2003), the photovoltaic Hall effect (2009) and the generalized
  Brillouin zone (2018/2019). Oka-Aoki moved out of the Floquet
  topological insulator entry (now 2011), and the GBZ out of the skin
  effect entry; `non_hermitian/plot_skin_effect.py` dropped its GBZ
  section for `non_hermitian/plot_generalized_brillouin_zone.py`.

- **Fields history breakthroughs** (0.6.0): six entries in
  `fields_breakthroughs.rst` (now 13), each with its own asserted
  example: Rashba spin-orbit coupling (1959/1984), Zak's magnetic
  translation group (1964), Lifshitz tails (1964), the inverse
  participation ratio and multifractality (1970/1980), Aubry-André
  localization (1980) and vacancy zero modes in graphene (2006). The IPR
  definition moved from the Anderson entry into its own.

- **Flat bands and interactions history breakthroughs** (0.6.0):
  four entries in `interactions_breakthroughs.rst` (now 11), each with
  its own asserted example: the Bogoliubov-de Gennes equations (1966,
  Andreev bound states), Nagaoka and Mielke-Tasaki flat-band
  ferromagnetism (1966/1991-1992, exact diagonalization of one-hole
  clusters and the kagome flat band), magnetism of triangular graphene
  nanoislands (2007) and Majorana nanowires (2010). The de Gennes text of
  the BCS entry and the nanowire sentence of the Kitaev entry moved to
  the new entries. `correlations/plot_lieb_theorem.py` now shows the
  ferrimagnet of the Lieb lattice, leaving the graphene triangles to
  `correlations/plot_triangular_graphene_nanoislands.py`.

- **Models history breakthroughs** (0.6.0): six entries in
  `models_breakthroughs.rst` (now 16), each with its own asserted
  example: Brillouin zones and the Setyawan-Curtarolo paths (1930/2010),
  Löwdin orthogonalization (1950), Monkhorst-Pack grids (1976), fermion
  doubling (1981), Lopez Sancho decimation (1985) and zigzag edge states
  of graphene ribbons (1996). The zigzag half of
  `topology/plot_edge_states.py` moved to
  `tight_binding/plot_zigzag_edge_states.py`. New API along the way:
  `mesh_grid`/`mesh_bands(..., monkhorst_pack=True)` and a public
  `kspace.cubic_path`.

- **Completing lead interfaces** (0.6.0):
  `Transport.attach_lead(..., extend=True)` adds to the device the lead
  sites it lacks, as Kwant's `attach_lead` does: a flood fill from the
  lead's first cell over the lead's hoppings, cell by cell towards the
  device, until every site reached is present (refused if it would pass
  the device's far end). The added sites carry the lead's onsite energies
  and hoppings and come after the device's, so earlier leads keep their
  sites; the method returns the enlarged Hamiltonian and the site
  positions. Example: `examples/transport/plot_completing_lead_interfaces.py`
  (a ragged strip gives back the full one; a graphene disc between zigzag
  leads).

- **Project infrastructure for review** (0.5.0): the docs build,
  which re-runs every asserted gallery example, and the paper's code
  listings run in CI (job `docs`); ruff lints `tbkit` (job `lint`) and
  mypy runs as an advisory job; a release workflow builds on a `v*` tag,
  publishes to PyPI by trusted publishing, creates the GitHub Release from
  the CHANGELOG section and rebuilds gh-pages; `GrapheneLattice` and
  `GrapheneSystem` have docstrings.
  Since 0.9.0 the docs are published locally (`make -C docs publish`),
  not by the release workflow.

- **Automatic lead attachment** (0.5.0):
  `Transport.attach_lead(sys, ks, direction)` takes a lead as a 1D
  `KSpace` (for example a ribbon) placed in the device's coordinates. It
  matches the device sites to lead orbitals by position and tag, takes
  the outermost matched cell along `direction` as the interface, and
  couples it with the lead's own hoppings (`lead_from_kspace`). No
  coupling matrix or site list to write by hand, and a lead may cover only
  part of a wider device. Example:
  `examples/transport/plot_automatic_lead_attachment.py` (narrow leads at
  different heights on a wide cavity).

- **Wannier disentanglement and interpolation** (0.5.0):
  `wannier.wannierize` takes more bands than trial orbitals, an outer
  energy `window` and a `frozen` inner window, and first selects at each
  k the `n_wann`-dimensional subspace that minimizes Ω_I (Souza, Marzari
  and Vanderbilt 2001, with linear mixing), then runs the spread
  minimization in it. `WannierFunctions.kspace()` returns the
  Wannier-basis Hamiltonian H_mn(R) as a `KSpace` (Wigner-Seitz images,
  built by the same code as `io.read_wannier90`), which reproduces the
  frozen bands on the mesh and interpolates between its points. Example:
  `models/plot_disentangling_entangled_bands.py` (the π bands of flat
  and buckled sp3 graphene).

- **Wannierization** (0.5.0): `wannier.wannierize(ks, bands,
  trial, nk)` projects an isolated band group onto trial orbitals (Löwdin
  orthogonalization on the k-mesh), then minimizes the Marzari-Vanderbilt
  spread by conjugate gradients. The overlaps include the orbital
  positions, so the centres agree with the Wilson-loop ones. It returns a
  `WannierFunctions` with the functions on the sites of a finite `System`
  (`wf.system`), their centres and spreads, and Ω_I, Ω_D and Ω_OD. A
  Chern band shows the obstruction: the projection becomes singular and
  the spread grows with the mesh.
  Examples: `models/plot_building_maximally_localized_wannier_functions.py`,
  `topology/plot_wannier_obstruction_of_chern_bands.py`.

- **Berry-phase response beyond the Hall conductivity** (0.5.0):
  `KSpace.orbital_magnetization` (the modern theory, Thonhauser et al.
  and Xiao et al. 2005, at any Fermi level and temperature; its slope in a
  gap is the Chern number, checked against the Streda formula on a
  `System` flake), `anomalous_nernst_conductivity` and
  `thermal_hall_conductivity` (entropy- and c2-weighted Berry curvature,
  Xiao et al. 2006 and Qin, Niu and Shi 2011; they satisfy the Mott and
  Wiedemann-Franz relations exactly), all sharing the Kubo pair sums of
  `hall_conductivity`, and `KSpace.axion_angle` (the second Chern form
  integrated along a gapped parameter path). Finite temperature in the
  k-space Kubo formulas was already in place. Examples:
  `magnetic_field/plot_orbital_magnetization.py`,
  `hall_effects/plot_anomalous_nernst_effect.py`,
  `plot_thermal_hall_effect.py`, `topology/plot_axion_angle.py`.

- **Continuum discretization** (0.5.0): `continuum.discretize`
  turns a k·p Hamiltonian (a sympy expression, matrix or string in
  `k_x, k_y, k_z`) into a `KSpace` on a chain, square or cubic grid, with
  finite differences as in `kwant.continuum`. Its free symbols become
  value-function parameters, `discretize_symbolic` shows the hoppings,
  and `bridges.finite_system` gives the `System`. sympy is optional
  (`tbkit[continuum]`). Position-dependent coefficients (a potential
  V(x), a gate) are not supported: they need a real-space builder, not a
  `KSpace`. Example: `examples/models/plot_kp_theory_on_a_lattice.py`.

- **Analysis and plotting** (0.5.0): fat bands
  (`KSpace.band_weights`, `plot_bands(weights=...)`, by orbital,
  sublattice or any operator such as `spin_operator`), spin textures
  (`spin_texture`, `plot_spin_texture`), Fermi surfaces in 2D and 3D
  (`fermi_surface`, `plot_fermi_surface`, by marching triangles and
  tetrahedra, without scikit-image), standard k-paths for the 1D and 2D
  Bravais lattices and the cubic, tetragonal and hexagonal ones
  (`high_symmetry_path`), the tetrahedron density of states
  (`dos.tetrahedron_dos`, `plot_dos(kernel='tetrahedron')`), and plot
  helpers for the surface spectral function, the Wannier-centre flow and
  the Berry curvature. Examples:
  `tight_binding/plot_fermi_surfaces.py`,
  `plot_projected_bands_and_spin_textures.py`, `plot_tetrahedron_method.py`.

- **Conservation laws and finite temperature in transport** (0.5.0):
  `add_lead(..., conservation_law=Q)` finds the lead modes in each
  eigenspace of Q, and `SMatrix` addresses blocks as `(lead, block)`, for
  Andreev reflection (tau_z) and spin-resolved transport (sigma_z).
  `Transport.conductance` and `thermoelectric` (conductance, thermopower,
  thermal conductance) integrate over the Fermi window, and
  `conductance_matrix`/`four_terminal_resistance` take a `temperature`.
  The symmetry detectors (`symmetry_error`, `tenfold_class`) are not yet
  used to find Q automatically. Examples:
  `examples/superconductivity/plot_andreev_reflection.py`,
  `examples/transport/plot_thermoelectric_transport.py`.

- **Scattering-matrix transport** (0.5.0): exact lead modes from the
  generalized eigenproblem of the transfer matrix (`lead_modes`, QZ, no
  `eta`, singular couplings allowed), the S-matrix from one sparse LU
  factorization of the device plus the modes' boundary conditions
  (`Transport.smatrix`, the Groth et al. 2014 formulation), and the
  scattering states and the LDOS (`Transport.wave_function`,
  `Transport.ldos`). `Transport.transmission` wraps it by default, and
  passing `eta` keeps the Caroli formula. Example:
  `examples/transport/plot_scattering_matrix.py`.

- **Missing topological invariants** (0.5.0): spin Chern numbers
  (`KSpace.spin_chern_number`, on `sector_chern_numbers`), mirror Chern
  numbers (`KSpace.mirror_chern_number`), the four 3D Z2 indices in one
  call (`KSpace.z2_indices_3d`), Kitaev's Majorana number
  (`bdg.majorana_number`, `bdg.pfaffian`), and the new `tbkit.topology`
  module (the Bott index, the entanglement spectrum, also k-resolved as
  `KSpace.entanglement_spectrum`, and `find_weyl_points` with
  chiralities). Examples: `topology/plot_spin_chern_number.py`,
  `plot_mirror_chern_number.py`, `plot_bott_index.py`,
  `plot_entanglement_spectrum.py`, plus the updated Kitaev chain, 3D
  topological insulator and Weyl semimetal examples.

- **Batched and threaded k-space diagonalization** (0.5.0): one
  Bloch sum and stacked NumPy eigensolvers per memory-bounded chunk of
  k-points, in `get_bands`, `mesh_bands`, `berry_curvature` and the Wilson
  loops, across threads with `KSpace.set_workers(n)`. About 10x faster
  on one thread. Benchmark: `tests/benchmark_kspace.py`. Example:
  `examples/large_scale/plot_batched_k_space.py`.

- **Parametrized Hamiltonians** (0.5.0): value functions
  `t(site_i, site_j, **params)` and `onsite(site, **params)` in
  `System.set_hopping`/`set_onsite` and `KSpace.set_hopping`, evaluated
  per call by `get_ham(**params)` (`KSpace.set_params` for the other
  methods). Example: `examples/tight_binding/plot_parametrized_hamiltonians.py`.

- **Packaging and CI** (0.5.0): a `py.typed` marker, Python 3.14 in
  the CI matrix, and a CI job on the minimum supported NumPy, SciPy and
  matplotlib, which found two NumPy 2-only calls.

- **Surface spectral functions of semi-infinite crystals** (0.4.2):
  `KSpace.surface_spectral_function`, the iterative surface Green's
  function, on either side, surface or bulk. Example:
  `examples/topology/plot_3d_topological_insulator.py`.

## Where tbkit stands

| | tbkit | Kwant | PythTB |
|---|---|---|---|
| Model building | Real-space `System` and Bloch `KSpace`, with bridges between them, value functions (`get_ham(**params)`), k·p discretization, fits to reference bands, and lattices without a unit cell (quasicrystals, amorphous networks) | Graph `Builder` with symmetries and value functions; k·p discretization, since 1.5 also in a Landau-level basis (`discretize_landau`) | `TBModel` (2.0; `tb_model` kept as an alias), any periodic and real-space dimensions, parametrized terms, predefined models (`pythtb.models`) |
| Transport | S-matrix from exact lead modes (sparse), automatic lead attachment (completing ragged interfaces), conservation-law blocks, scattering states and LDOS, finite temperature and thermoelectrics; Landauer, multi-terminal, currents and shot noise, on the sparse S-matrix by default since 0.7.0 (dense with an explicit `eta`); recursive Green's function; densities, currents and sources of any operator on a site (spin torques); time-dependent voltages (`tbkit.transient`); bound states; semiclassical transport with a constant, state-dependent or impurity relaxation time (`tbkit.boltzmann`) | S-matrix, lead modes, wavefunctions, conservation laws, sparse solver; densities, currents and sources of any onsite operator (`kwant.operator`); Peierls phases with leads (`magnetic_gauge`, `add_peierls_phase`) | None |
| Band topology | Chern, spin and mirror Chern, Wilson loops, 2D Z2 and the four 3D indices, Fu-Kane parities, Majorana number, Weyl points, quantum geometry, tenfold way, higher order, local Chern marker, Bott index, entanglement spectrum | Minimal (via qsymm) | Berry phases, Wilson loops, hybrid Wannier centres; since 2.0 also Chern numbers, Berry curvature, quantum metric, local Chern marker, axion angle, second Chern number, Wannier functions with disentanglement |
| Crystal symmetry | Space-group operations and their Bloch representation, a symmetry finder, irreps at high-symmetry points (all 2D and 3D point groups and their double groups, except on the zone boundary of nonsymmorphic structures), rotation and inversion indicators, the corner charges of C2, C3, C4 and C6 insulators, irreducible k-meshes, symmetrization (`tbkit.symmetry`); no generator of symmetric models, but qsymm's can be imported | qsymm: finds the symmetries of a model, generates the models a group allows | None |
| Surface states | Ribbons and slabs, semi-infinite surface spectral function | Leads and `kwant.physics` | Finite slabs (`cut_piece`) |
| Response | Anomalous, spin and orbital Hall, Edelstein susceptibility, orbital magnetization, anomalous Nernst and thermal Hall, axion angle, Kubo-Bastin, optics, Berry curvature dipole, shift current; Lindhard function, RPA, plasmons, spin waves, impurity T-matrix in the bulk and at a surface | Kubo conductivity (KPM) | Berry curvature and velocities, no conductivity routines |
| Localization | Lyapunov exponents and localization lengths of disordered bars, level spacing ratio, finite-size scaling fit with corrections (`tbkit.localization`); disorder projected onto one band (`tbkit.projected`) | No dedicated routines | None |
| Interactions | Hartree-Fock on finite systems and on k-meshes, with on-site and extended interactions; gap equations on sites and on bonds; electrons coupled to a classical lattice; Hartree-Poisson with gates; exact diagonalization of small clusters | None | None |
| Non-Hermitian, Floquet | Extensive | None | None |
| Scale | NumPy/SciPy; k-meshes batched and threaded; SuperLU, or MUMPS with python-mumps, for the S-matrix; shift-invert and spectrum slicing (Hermitian or not) for the eigenstates of large flakes; sparse shift-invert bands of large moiré cells; KPM for spectral, linear and second-order optical quantities | Cython and MUMPS, about 10^6 sites | Vectorized NumPy since 2.0 |

Measured on one thread (`paper/benchmarks/run_benchmarks.py`, tbkit 0.10.0,
Kwant 1.5.0, PythTB 2.0.2): on k-meshes tbkit is up to 2.3 times faster
than PythTB 2, except for the band energies of the smallest problem, and
with 32 orbitals on the largest mesh it uses 6x (Chern number), 8x (Wilson
loops) and 50x (band energies) less memory; for the scattering matrix tbkit
with MUMPS is 1.1 to 2 times faster than Kwant from 400 to 4x10^5 sites
(with SuperLU alone, Kwant is 2.7 times faster at 4x10^5 sites).
Kwant 1.5.0 (June 2024) and PythTB 2.0.2 were still the latest releases
on 2026-12-22.

### The other packages

What each has that tbkit lacks, from their feature lists as read on
2026-11-15. The versions of tkwant, qsymm, pybinding-dev, WannierBerri,
TBmodels, Z2Pack and sisl were checked on PyPI on 2026-12-22; the feature
lists were not read again.

- **tkwant** 1.1.0 (June 2023): time-dependent one-body and many-body
  states of an open device (now in `tbkit.transient`, item 3), and a
  time-dependent mean field, which tbkit lacks.
- **qsymm** 1.4.0 (December 2023): the generator of symmetric k·p and
  Bloch models, which `interop.from_qsymm` imports (its symmetry finder is in
  `tbkit.symmetry`, item 6).
- **pybinding** 0.9.5 (2020), continued as pybinding-dev 1.0.6 (March
  2025): KPM spectral densities of any operator (item 1), and a material
  repository (graphene, phosphorene, group 6 TMDs; left out below).
- **KITE** 1.1 (July 2022): `arpes`, `conductivity_optical`,
  `conductivity_optical_nonlinear` and `gaussian_wave_packet` by
  Chebyshev expansion, on 10^9 and more sites. All four are now in
  `tbkit.kpm` (item 1, see Done), on the sizes a single NumPy process
  reaches.
- **TBPLaS** 2.0.1 (July 2025): the Lindhard function, the dielectric
  function and plasmons (now in `tbkit.screening`, item 7), time
  propagation at scale and GPUs (item 1), quasicrystals (now in
  `tbkit.lattices`, like the Sierpinski fractals).
- **WannierTools** 2.6.2: the ordinary magnetoresistance (now in
  `tbkit.boltzmann`, item 11) and
  the quasiparticle interference of surface states (`impurity_ldos` with
  `surface`, item 7). Its bulk,
  slab and ribbon bands, surface spectral function, Fermi arcs, Wilson
  loops, Z2, Chern and mirror Chern numbers, Weyl chiralities and
  anomalous Hall conductivity are all in tbkit. Its search for nodes
  also finds nodal lines; `find_weyl_points` finds points only.
- **WannierBerri** 26.12 (December 2026): `conductivity_Ohmic`
  (now `tbkit.boltzmann`, item 11) and symmetry-reduced k-meshes
  (`symmetry.irreducible_mesh`, item 6); the gyrotropic
  responses and the frequency-dependent spin Hall conductivity (left
  out below).
- **TBmodels** 1.4.3 (April 2021): its HDF5 format (its models are read by
  `interop.from_tbmodels`, item 2; `symmetrize` is in
  `tbkit.symmetry`, item 6), and
  `construct_kdotp`, the inverse of `continuum.discretize` (left out).
- **Z2Pack** 2.2.1 (February 2025): nothing missing. `wannier_flow`,
  `z2_invariant`, `z2_indices_3d` and `chern_number` cover it; item 2
  adds the export for cross-checks.
- **sisl** 0.20.0 (October 2026): post-processing of DFT (Siesta)
  Hamiltonians and of TBtrans output. A different scope; nothing taken.

### Looked at and left out

Checked on 2026-11-15 and not given an item, so that the next audit does
not start from them again.

- **Already computable, missing only an example or a history entry.**
  Quantum oscillations (`magnetic_supercell` and the density of states
  against 1/B, with the Onsager area from `fermi_surface`); d-wave and
  chiral p-wave superconductors (`bdg_kspace` takes any pairing, and
  `chern_number` applies to the result); the current-phase relation of a
  Josephson junction (the phase derivative of the `bdg_ham` spectrum,
  which the BdG example mentions and does not plot); weak localization
  and universal conductance fluctuations (`Transport` with disorder);
  the phonon bands of a network of springs (a `KSpace` whose eigenvalues
  are ω²). These are candidates for history entries, not missing
  functionality.
- **Phonons from force constants and electron-phonon scattering.** The
  dynamical matrix is the case above. Scattering rates and the
  Eliashberg function belong to first-principles codes. The adiabatic
  Peierls distortion went into item 4.
- **Magnons and spin models.** Linear spin-wave theory needs a
  classical ground state of a spin Hamiltonian and a bosonic Bogoliubov
  transformation. Neither is in tbkit (`screening.spin_susceptibility` gives
  the spin waves of an itinerant order), and no package compared here has
  them (SpinW and Sunny do). A separate domain: undecided.
- **A plane-wave continuum model of moiré bands**
  (Bistritzer-MacDonald). `moire.twisted_bilayer` is atomistic: 11908
  orbitals at 1.05°, 2.3 GB per dense Bloch matrix. Since 0.10.0
  `moire.sparse_bands` computes the flat bands at that angle in seconds
  per k-point, so single-particle bands no longer need the continuum
  model. A self-consistent mean field (`meanfield.hartree_fock`, item 4) of
  the atomistic cell on a mesh of k-points would still need it. Undecided.
- **Nonlinear propagation** (the discrete nonlinear Schrödinger
  equation, for the discrete solitons the waveguide-array entry
  mentions). A small addition to `Propagation`; photonics only.
- **A library of named models.** Left out on 2026-11-15 as a
  convenience; now item 13.
- **A JAX backend and GPUs** (looked at on 2026-11-17). A second array
  backend doubles the code behind `_bloch_sum` and `_eigs`, which the
  package keeps single on purpose, and the 100% coverage with it. The
  fits of `fit_bands` get exact gradients without it. Gradients of
  eigenvectors are ill-defined at degeneracies, where the topology is.
  The real-space bottlenecks are sparse factorizations and shift-invert,
  which a GPU array library does not speed up for free. TBPLaS has GPUs.
- **One model definition for `System` and `KSpace`.** The two take
  different hopping lists (`{'n', 't'}` by neighbour order,
  `{'i', 'j', 'R', 't'}` by cell). Merging them touches the separation
  of the two pipelines; the bridges and item 13 cover the newcomer's
  case.
- **More nonlinear and gyrotropic responses** (injection current, second
  harmonic generation, the gyrotropic magnetic effect), and
  `optics` in 3D. Research tools with few users; the shift current and
  the Berry curvature dipole are in.
- **Nodal lines, DMFT and impurity solvers, excitons (Bethe-Salpeter),
  Lindblad dynamics.** Outside the single-particle and mean-field scope.
