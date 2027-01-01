# Changelog

## Unreleased

### Added

- **Documentation reorganized.** New pages: getting started (installation,
  quickstart, conventions, troubleshooting), "Find a function" (a task, its
  function, an example), a hub for the migration guides, and how to cite. The
  API reference has one page per module, grouped by topic; links to the old
  single page redirect. The tutorial's code now runs from top to bottom, and
  `tests/test_docs_snippets.py` runs the code of these pages. Building the
  docs needs `sphinx-design` (in the `docs` extra).
- **Docstrings completed.** Every parameter in the API reference has a type and
  a description, every module an introduction, and the terse or outdated
  entries (`Plot`, `Lattice`, `lattices`, `screening`) are rewritten.
- **Twelve history entries**: spin waves (1930/1952), Shirley's Floquet
  Hamiltonian (1965), weak localization and universal conductance
  fluctuations (1979/1985), the Andreev bound states of a Josephson junction
  (1991), the ringing current of a resonant level (1993/1994), chiral p-wave
  superconductors (2000), Klein tunnelling in graphene (2006), the valley Hall
  effect (2007), the topological Anderson insulator (2009), nodal-line
  (2011/2016) and Dirac (2012/2014) semimetals and altermagnets (2019/2024).
  New examples `floquet/plot_shirley_floquet_hamiltonian.py`,
  `disorder/plot_weak_localization.py`,
  `superconductivity/plot_chiral_p_wave.py`,
  `transport/plot_klein_tunnelling.py`,
  `hall_effects/plot_valley_hall_effect.py`,
  `topology/plot_topological_anderson_insulator.py`,
  `three_dimensions/plot_nodal_line_semimetal.py`,
  `three_dimensions/plot_dirac_semimetal.py` and
  `correlations/plot_altermagnet.py`.
- **Hartree-Fock in reciprocal space** (`meanfield.hartree_fock`): the
  mean field of an infinite crystal, on a k-mesh of a `KSpace` model,
  spinless or spinful (any orientation of the moments), at zero or finite
  temperature. The interactions are an on-site U and a density-density V
  on any bonds, both with their Hartree and Fock terms. The iteration is
  that of `hubbard_mean_field`. An order with a larger period than the
  model needs its enlarged cell (`moire.supercell`): the stability check
  only sees the orders of the cell it is given. The result's `kspace` is a
  `KSpace` of the same type as the model, so the band and topology tools
  apply to it. `meanfield.screened_coulomb` lists the bonds of a Yukawa or
  gate-screened Coulomb interaction, and `KSpace.with_spin` turns a
  spinless model into two spin copies. New examples
  `correlations/plot_spin_and_charge_density_waves.py` and
  `correlations/plot_generalized_wigner_crystal.py`.
- **Response at a finite wave vector** (new module `tbkit.screening`).
  `lindhard` gives the density response `chi_0(q, omega)` of a `KSpace`,
  static or dynamical, total or resolved by orbital, with the sign of
  `dn = chi_0 dV` (negative when static). `rpa` adds an interaction,
  `stoner_interaction` gives the critical Hubbard U at each q,
  `dielectric_function`, `loss_function` and `plasmon_energies` the
  screening and plasmons. `impurity_ldos` solves a point impurity or a
  vacancy exactly with the T-matrix, and `quasiparticle_interference`
  Fourier-transforms the result. New gallery section `screening`, with
  three examples.
- **`fit_bands`: fit the parameters of a model to reference bands**
  (new module `tbkit.fitting`), by nonlinear least squares with
  Hellmann-Feynman derivatives, degenerate levels and overlaps included.
  The model is a `KSpace` with value functions, or a function that builds
  one (onsite energies, overlaps, Slater-Koster integrals). It returns the
  parameters with their standard errors and covariance, the residual of
  each band and the fitted `KSpace`. New example
  `models/plot_fitting_bands.py`.
- **Finite-size scaling of a localization transition**:
  `localization.scaling_fit` fits data at several sizes and disorder
  strengths to one-parameter scaling, with or without corrections
  (Slevin and Ohtsuki 1999). It returns the critical disorder, the
  exponents ν and y with bootstrap intervals, and the goodness of fit.
  `localization.level_spacing_ratio` gives the mean ratio of consecutive
  level spacings. New example `disorder/plot_anderson_scaling_fit.py`.

- **Electrostatics of gated devices** (new module `tbkit.electrostatics`).
  `Poisson` solves the potential of charges between metallic gates on a
  grid, in 2D or 3D, and `hartree_poisson` makes it consistent with the
  electrons of a finite sample, isolated or attached to the leads of a
  `Transport`, at zero or finite bias. New examples
  `screening/plot_quantum_capacitance.py` and
  `transport/plot_gated_point_contact.py`.
- **Pairing on bonds** (`bdg.bond_gap`): the gap equation of an attraction
  on any bonds of a `KSpace`, singlet or triplet of zero spin along z, at fixed
  chemical potential or filling. The free energy tells which symmetry
  wins, and the result is a `KSpace` of the quasiparticles. New example
  `superconductivity/plot_d_wave_pairing.py`.
- **Electrons coupled to the lattice** (`meanfield.electron_lattice`): the
  atoms relax against springs while the hoppings follow the lengths of the
  bonds, with the interactions of `hartree_fock` if any. New example
  `correlations/plot_peierls_instability.py`.
- **Physical units** (new module `tbkit.units`): conversions between
  tbkit's dimensionless fields, conductances and currents and tesla,
  siemens, amperes and kelvin, for energies in eV and lengths in Å. The
  dimensionless conventions stay the default. New example
  `magnetic_field/plot_graphene_in_tesla.py`.
- **Densities and currents of any local operator** in a `Transport`
  device: `density`, `current` and `source`, per lead and per energy, for a
  spin component as well as the charge. `source` is the rate at which the
  Hamiltonian creates the quantity, the torque for a spin. New examples
  `transport/plot_spin_accumulation.py` and
  `transport/plot_spin_transfer_torque.py`.
- `OrbitalSystem.get_eig_window` accepts a non-orthogonal basis: the
  slices of `H v = E S v` are counted by the inertia of `H - sigma S`.
- `Transport.get_green(rows=, cols=)` computes only the requested blocks of
  the Green's function, from one sparse factorization, and
  `Transport.self_energy(sparse=True)` returns a sparse matrix.
- **Semiclassical transport** (new module `tbkit.boltzmann`): the Boltzmann
  equation at a constant relaxation time on the bands of a `KSpace`.
  `transport_distribution` and `thermoelectric` (conductivity, Seebeck
  coefficient, electronic thermal conductivity, zT), `hall_coefficient` at
  weak field, `magnetoconductivity` along the orbits of the Fermi surface
  at any field, and `edelstein_susceptibility` for the spin (or any
  operator) that a current induces. New examples
  `transport/plot_transport_distribution.py`,
  `transport/plot_magnetoresistance_orbits.py`,
  `transport/plot_edelstein_effect.py` and
  `hall_effects/plot_weak_field_hall_coefficient.py`.
- `KSpace.spin_hall_conductivity` takes any Hermitian operator as well as a
  spin axis, for example an orbital moment. New example
  `hall_effects/plot_orbital_hall_effect.py`.
- **Quasicrystals and amorphous networks.** `Lattice.from_points` makes a
  lattice of any set of points, as a flake or in a periodic box;
  `System.set_hopping_distance` sets the bonds by length, with a number or
  a function of the bond vector, and `System.get_bonds_within` lists them.
  `lattices.fibonacci`, `lattices.penrose`, `lattices.ammann_beenker` and
  `lattices.random_points` generate such point sets. New examples
  `disorder/plot_fibonacci_chain.py`,
  `disorder/plot_penrose_confined_states.py` and
  `topology/plot_amorphous_chern_insulator.py`.
- **Disorder projected onto one band** (new module `tbkit.projected`):
  `hybrid_wannier` gives the maximally localized hybrid Wannier functions of
  an isolated band of a 2D `KSpace` on a cylinder. `HybridWannier.matrix`
  projects a potential on them (`PVP`), and
  `HybridWannier.localization_length` streams white-noise disorder through
  the transfer matrix. New example `flat_bands/plot_projected_disorder.py`.
- **Time-dependent transport** (new module `tbkit.transient`):
  `transient.transient` gives the currents, charges and densities of a
  `Transport` device under time-dependent lead voltages and any
  time-dependent term in the device, for non-interacting electrons.
  `transient.pulse_excitations` counts the electrons and holes that a
  voltage pulse creates. New examples `transport/plot_transient_current.py`
  and `transport/plot_levitons.py`.
- **Eigenvalues of a non-Hermitian Hamiltonian in a region of the complex
  plane**: `System.get_eig_region` finds all of them in a rectangle, from
  sparse factorizations, and checks their number against the winding of the
  determinant around the rectangle. New example
  `large_scale/plot_complex_spectrum_slicing.py`.
- **Bound states of an open device**: `Transport.bound_states` gives the
  states of the device and its semi-infinite leads that no lead feeds
  (impurity levels, Andreev levels, bound states in the continuum). New
  example `transport/plot_andreev_bound_states.py`.
- **Spin response**: `screening.spin_susceptibility`, the coupled charge and
  spin response of a spinful `KSpace`, with a Hubbard interaction and around
  a magnetic order. `stoner_interaction` takes spinful models, and
  `impurity_ldos(surface=)` puts the impurity at the surface of a
  semi-infinite crystal. New example `screening/plot_spin_waves.py`.
- **Relaxation times that depend on the state**: `tau` in `tbkit.boltzmann`
  can be a function, and `impurity_scattering` computes one for dilute
  impurities in the Born approximation, with vertex corrections.
- **More of crystal symmetry** (`tbkit.symmetry`): `irreps` covers the 32
  point groups, double groups (spinful models) and nonsymmorphic groups
  inside the zone; `corner_charge` the C2, C3, C4 and C6 insulators;
  `irreducible_mesh` gives the irreducible k-points and their weights.
- `bdg.bond_gap` solves finite `System` samples and spinful models, and the
  pairing of one spin species (`spinless=True`).
- `optics.berry_curvature_dipole` and `shift_current` take the position
  matrix elements of a Wannier90 `_tb.dat` model, which they refused.
- `fit_bands`: `bounds` on the parameters, `follow=True` to follow bands
  through crossings, and non-Hermitian models.
- `localization.scaling_fit(order_disorder=)`: scaling variable nonlinear
  in the disorder.
- **New models**: `models.kagome`, `lieb`, `ssh_2d`, `bbh` and `graphene`
  (third neighbours, with overlaps), and the third-neighbour parameters
  `TMD_PARAMETERS_TNN` for `tmd_three_band`.
- **New lattices**: `lattices.penrose_approximant` and
  `ammann_beenker_approximant` (periodic cells of the tilings),
  `sierpinski_gasket` and `sierpinski_carpet`.
- `interop.from_tbmodels` and `interop.from_qsymm` import the models of
  TBmodels and the Bloch models that qsymm generates.
- `interop.from_kwant_builder` imports a Kwant `Builder` before its
  finalization: a `KSpace` when it has a translational symmetry, otherwise a
  `Transport` with its leads and their conservation laws.
- **Spinful models as finite systems**: `bridges.finite_system` and
  `WannierFunctions.system` return an `OrbitalSystem` with spin for a
  spinful model, which they refused before, non-reciprocal hoppings
  included. `OrbitalSystem.set_hopping_block(..., hermitian=False)` sets
  blocks in one direction only (non-reciprocal hoppings by hand).
- Migration guides from TBmodels and from pybinding, and a superconducting
  junction in the guide from Kwant.
- **A course, with its first module** (`docs/source/course/`): the SSH
  chain, in six exercises with automatic checks. The notebook runs in the
  browser (JupyterLite) or locally, and a second one has the solutions. The
  `docs` extra now needs `jupyterlite-sphinx` and
  `jupyterlite-pyodide-kernel`.

### Changed

- `System.get_eig()` (eigenenergies only) solves long and narrow Hermitian
  samples from the bands of the matrix after a reverse Cuthill-McKee
  ordering, without building the dense matrix: 4 to 24 times faster for
  ribbons of 3000 to 4000 sites and up to 40 wide with real hoppings, 2 to
  40 times with complex ones.
- `kpm.nonlinear_optical_conductivity` takes 3.5 times less time for 12
  frequencies (1.2 times for one), and its random vectors now probe the
  lattice by colours, which makes the noise 2 to 3 times smaller in 2D from
  about 30 vectors. The values for a given seed change within the noise;
  `probing=False` gives the previous random vectors.
- `localization.lyapunov_exponents` works in real arithmetic when the
  slices are real.
- **CI runs the gallery examples again.** The `docs` job runs every
  gallery example, the paper listings and the migration-guide ports on
  each push, so a change that breaks an asserted result fails CI.
- **Every push to `master` publishes the docs**, with the coverage report, once
  CI passes (`.github/workflows/docs.yml`). `make -C docs publish` still works.
- Building the documentation runs only the new gallery examples and those that ran code
  changed since; the other plots are reused.
- CI runs only the tests affected by a push or pull request (`docs/affected_tests.py`),
  on Linux. Every test, with coverage, runs nightly and before a release, which is not
  published if one fails.
- The type check in CI rechecks only what changed, except nightly and before a release.

### Fixed

- The documentation homepage declares the site root, not `/index.html`, as
  its canonical URL, `og:url` and sitemap entry, so search engines can
  index the address that other sites link to.
- The stability check of `hubbard_mean_field` and
  `hubbard_mean_field_noncollinear` could raise `ArpackNoConvergence` on
  systems with more than 128 densities. ARPACK's tolerance is relative to
  the eigenvalue, so it could not be met when the lowest one is zero, as
  for a rotation of the moments. The operator is now shifted by its own
  scale. No result was wrong.
- `Lattice` compared the square of the norm of a primitive vector with its
  limit of 0.1, so it refused vectors shorter than 0.316, among them those of
  graphene in nanometres (0.246). The norm itself is now compared, as
  documented. No result was wrong.

## 0.10.0 -- 2026-12-22

### Changed

- **`tbkit.meanfield` is about 8x faster** (`hubbard_mean_field` and
  `hubbard_mean_field_noncollinear`, summed over the six correlations
  gallery examples: 32 s to 4 s single-threaded; 8-16x on the
  nanoisland, edge magnetism and Lieb examples, 2-5x on the flat-band,
  120-degree and exact-diagonalization ones, whose degenerate shells, soft
  spin modes and many tiny calls remain slow). The new default `method='fast'` replaces linear
  mixing by optimal damping (Cances and Le Bris: each step lowers the
  energy) with Newton steps near the solution, built on the static
  Lindhard response. Every solution is checked for Thouless stability, and
  a saddle point (such as an unstable paramagnet) is left along its
  unstable mode, unless that mode breaks a symmetry of the start. The
  diagonalizations reuse their buffers and take real Hamiltonians as real.
  Solutions are more accurate at the same `tol`, because convergence also
  requires the Newton correction (the error along soft modes) below `tol`:
  energies of the honeycomb and triangular test cases are within 1e-10 of
  the fully converged ones, against 1e-7 with linear mixing. Same-start
  results are the same states, apart from cases where linear mixing ended
  on an unstable solution. `method='linear'` restores the previous
  iteration.
- **`tbkit.symmetry` is about 23x faster** (summed over its entry points
  on graphene, Kane-Mele, Haldane, QWZ, 2D SSH and sp-cubic models).
  `symmetrize` is 55-75x faster: it accumulates all group images of the
  hopping matrices with one vectorized `bincount` instead of a loop over
  hoppings. `rotation_indicator` and `corner_charge` are 13-16x faster
  (orbits found on the integer k-grid, eigenvalues cached per k-point).
  `find_symmetries` is 3-11x faster: all candidate operations share one
  Bloch Hamiltonian on the test mesh and one Bloch sum per batch of
  images (`symmetry._errors`, also behind `KSpace.symmetry_error`), the
  lattice rotations are found in one vectorized pass, and `_closure`
  hashes the group elements. Results are unchanged: operations, irreps,
  indicators and symmetry errors are identical, and symmetrized hoppings
  agree to 4e-15 (another summation order).
- **`tbkit.wannier.wannierize` is 20-90x faster on isolated band groups
  and 30-40x faster with disentanglement** (SSH, Haldane and buckled
  graphene, k-meshes of 40 to 64x64; 8x on a 16x16 Kane-Mele mesh, where
  the band diagonalization and setup dominate). The maximal localization
  preconditions its conjugate gradients with the inverse k-mesh Laplacian
  (by FFT), so it converges in a few steps (3 instead of 31-287) rather
  than a number growing with the mesh. The disentanglement replaces the
  plain linear mixing of `Z` by Anderson mixing of the last 5 steps,
  rejecting any step that would raise `Omega_I` (69-127 steps instead of
  871 to over 2000), so `dis_history` still decreases at every step. The
  line search evaluates only the total spread. Spreads equal or are lower
  than before: on isolated groups they agree to 1e-8. On an entangled
  chain that used to stop at `max_iter` and `dis_iter` without
  converging, both now converge, with a spread lower by 7e-4.
  `history` and `dis_history` are shorter, and `mixing` now sets the
  linear part of each Anderson step.
- **`Propagation` is 5-80x faster.** Small systems (up to 256 sites,
  160 if Hermitian, run for at least as many steps as sites) apply the
  dense Crank-Nicolson propagator to blocks of about sqrt(steps) states
  per matrix product (10-35x). Larger Hermitian systems no longer solve
  a sparse LU per step: a window of up to 128 steps, `f(H)^k psi` with
  `f(E) = (1 - iE dz/2)/(1 + iE dz/2)`, is one Chebyshev expansion
  (coefficients for all k from one DCT, vectors from the recursion of
  `kpm._Operator`) plus one matrix product. Speed-ups: 15-25x in 2D,
  25-80x in 3D, 5-7x for chains, where the time to write the output
  bounds the gain. Very large steps (more than 4 sparse products per
  step) and non-Hermitian Hamiltonians keep sparse LU, whose step is now
  one solve (`1 - iH dz/2 = 2 - (1 + iH dz/2)`). Pumping stages solve
  banded Hamiltonians (chains) with `scipy.linalg.solve_banded` (8-11x).
  `prop_smooth_1d` (behind `plt_propagation_1d`) is vectorized (4-8x).
  Results agree with the previous stepping to 1e-13 (dense and LU paths:
  rounding error). `Propagation.prop` is now a transposed
  (Fortran-ordered) view.
- **`System.set_hopping` is 20-90x faster on lattices of 1000-5000
  sites** (open boundaries 50-90x from 2500 sites, periodic 20-30x).
  `System.dense_max` drops from 5000 to 200 sites, so mid-size lattices
  find their bonds with the k-d tree instead of computing, sorting and
  scanning all N^2 pair distances; both paths give the same bonds.
  Between 200 and 5000 sites, `vec_hop` now stays empty and `nmax` counts
  only the neighbour orders asked for, as it already did for larger
  lattices.
- **Periodic `System`s build 20-40x faster from about 650 sites, 10-20x
  at 300-450** (`System(lat, periodic=True)` + `set_hopping` +
  `get_ham`; e.g. 900-site square torus 65 ms -> 1.7 ms, 800-site
  honeycomb 56 ms -> 1.5 ms, 400 sites 12-19 ms -> 0.9 ms). The k-d tree
  takes over on a torus from `System.dense_max_periodic` (new, 64)
  sites. It images only the sites near the boundary, not every site
  under every period shift. It sizes its radius on the open sample first
  and searches the torus once. It caches the torus geometry and reuses
  the bond vectors in `get_bonds`. Bonds are unchanged (dense vs tree
  pinned in `tests/test_large_lattices.py::TestSparsePeriodic`). Between
  65 and 200 sites, periodic `System`s now leave `vec_hop` empty, as
  larger ones do.

- **`tbkit.occupation.fermi_level` is 3-27x faster** (20-27x at T = 0 on
  k-meshes of 10^4 to 10^5 points, 5-19x at finite temperature, 3-5x on
  finite spectra of 200-2000 levels). With equal weights (`System`,
  `KSpace.get_fermi_level`) the levels around the filling come from a
  selection, not a full sort. At finite temperature, a Newton iteration
  safeguarded by bisection replaces `brentq` and sums only the levels
  within 36 T of a bracket set by the T = 0 filling. Fermi levels agree
  with the previous version to 1e-15. A full spectrum at finite
  temperature now always gives the top level + 50 T: before, it raised a
  ValueError or returned that value, depending on rounding.
  `fermi_dirac` makes one array pass fewer, with identical results.
- **The Bloch sum with derivatives (`KSpace._bloch_sum`) is 1.3-1.5x
  faster** (velocities, Berry curvature, optics; Hamiltonians alone
  1.0-1.2x, where `eigh` dominates). The phases
  exp(ik·R) are computed as cos + i sin of
  an elementwise dot product (`kspace._phases`) instead of a complex
  `exp` of a matrix product, the derivative weights scale the hopping
  blocks rather than the (nk, cells) phases, and the orbital-position
  gauge is one factor. Results agree to rounding (1e-15 relative).
- **`tbkit.optics` is 2.3-8x faster** (warm runs, 8 workers, models of
  2 to 6 bands): `joint_dos` and `berry_curvature_dipole` gain the
  most, `optical_conductivity` and `shift_current` 2.5-4.5x.
  - The k-mesh is split into chunks that run on the threads of
    `KSpace.set_workers`.
  - Two-band models are diagonalized in closed form, not by a stacked
    `eigh`.
  - The Gaussian and thermal (`-f'`) windows are summed only over the
    transitions within 10 widths (resp. 50 temperatures) of each
    frequency, dropping terms below 2e-22 of the peak.
  - The Lorentzian of `optical_conductivity` is a sum over real
    kernel blocks, in NumPy loops rather than small BLAS products,
    which Accelerate serializes across threads.

  Results agree with the previous version to 1e-13.
- **`tbkit.manybody.exact_diagonalization` is 1.2-3.3x faster**, and
  the 12-site Hubbard ring at half filling (853776 states) drops from
  2.2 s to 0.67 s. Above `DENSE_MAX`:
  - The ground state now comes from plain Lanczos with a checked
    residual, instead of `eigsh`.
  - A spinful sector is never assembled: it is applied as
    `h_up ⊗ 1 + 1 ⊗ h_dn + D` on the (up, down) wave-function matrix.
  - The sparse products and vector passes run in fixed blocks shared
    among threads. The new `tbkit.manybody.set_workers` sets the thread
    count (default: the number of CPUs, at most 8). Results are the
    same for any thread count.
  - Matrices are built from their entries without sorting.

  Energies and observables agree with the previous version to 1e-13.
- **`OrbitalSystem` models are built 17-30x faster** on honeycomb
  flakes of 800 to 3200 sites. The benchmark builds two models from
  scratch, then calls `get_ham`: an sp3 model with Slater-Koster
  hoppings and an overlap, and a spinful model with Slater-Koster,
  Kane-Mele, Rashba, Zeeman, atomic SOC, orbital onsite and a Peierls
  phase. Before, every bond got its own `sk_block`, `np.kron` and index
  grid, and every `set_*` call redid the dense distance pass. Now each
  tag pair gets one batched call to the new
  `slater_koster._sk_blocks`, which builds all the rotations and
  d-orbital representations at once. Above `OrbitalSystem.bond_tree_min`
  (200) sites, bonds come from the k-d tree. Kane-Mele ν_ij is computed
  by a vectorized path join. `get_ham` assembles the matrix from one
  COO triplet per block shape. The Hamiltonians and overlaps are
  unchanged, bit for bit. Two behaviour changes: `set_peierls_phase`
  now calls `phase` once per block list with arrays, as `System` does;
  and the per-site blocks of `set_zeeman` and `set_atomic_soc` share one
  array per tag.
- **Moiré bands are 61x faster at the magic angle** with the new
  `tbkit.moire.sparse_bands`, which gives the `n_bands` bands nearest an
  energy. The benchmark is the 8 bands nearest E = 0 of `twisted_bilayer(31)`
  (11908 orbitals, θ = 1.05°) at one k-point: 4.9 s, against 299 s for
  dense `get_bands`. The speedup is 9x at m = 20 (5044 orbitals) and the
  energies agree to 1e-14. H(k) is built sparse by the new
  `KSpace._bloch_sparse`, which shares `KSpace._hop_arrays` with
  `_bloch_sum`. It is factorized once with the MMD_ATA ordering, which
  fills the factor up to 3x less than the default COLAMD at these sizes,
  and solved by shift-invert `eigsh`. The k-points run on the threads of
  `set_workers`. `KSpace._bloch_ham` now adds the onsite terms in place
  instead of allocating two dense norb x norb matrices per call, which
  makes it 1.2x faster at m = 31.
- **`tbkit.neighbours` is 20x faster overall** (`neighbour_bonds`,
  `neighbour_hoppings`, `shell_index` on eight lattices at orders 1, 3 and
  10, old vs new code back to back). The speedup is 14-46x on cells of 24
  to 120 orbitals and about 2x on small standard lattices, where fixed
  NumPy overhead dominates. The shells were searched in a box of cells
  grown one layer at a time, and every candidate bond was rebuilt at each
  step. Each orbital pair now gets its own box, sized from the bond
  density and doubled only when needed, with a BLAS distance prefilter.
  Outputs are unchanged, bit for bit, including the bond order.
- **`Lattice.get_lattice` is 18-33x faster on lattices of 10^4 sites or
  more** (`tbkit.lattices` square, triangular, honeycomb, kagome, Lieb at
  100 x 100 and 300 x 300 cells, best of 15, old vs new code back to back;
  2-14x at 30 x 30, where the fixed Python overhead dominates). The sites
  were sorted with `np.sort` on the structured array, which compares
  records field by field. They are now enumerated in runs already sorted
  by (y, x), or (z, y, x), and merged by one stable sort on a complex key
  (`lattice._sort_index`), with tags written as their code points.
  `add_sites` uses the same sort. `coor` is unchanged, bit for bit,
  including the order of coincident sites (by tag).
- **Lattice subtraction (`-`, `-=`) is 150x faster, `remove_dangling`
  13-29x, `clean_coor` 10-16x** (old vs new code back to back, best of N).
  `-` (honeycomb, 300 x 300 cells minus 150 x 150) went from 9.3 s to
  60 ms: `Lattice.overlaps` looped in Python over the sites of the other
  lattice, and now pairs sites with a Chebyshev-radius k-d tree search
  that covers the whole `np.isclose` tolerance, then applies the same
  `np.isclose` test.
  - `remove_dangling` (discs of 23 000 to 68 000 sites, 2D and 3D):
    honeycomb 226 ms to 8.7 ms, simple cubic 379 ms to 13 ms. Sites
    with vacancies, which take several peeling rounds, gain 22-88x. It
    finds the shortest bonds on a grid of cells sorted by radix sort
    (a k-d tree when the sites are too unevenly spread for a grid), and
    peels dangling chains on one bond graph instead of building a new
    tree for every removed site.
  - `clean_coor` (honeycomb, 180 000 sites): 45 ms to 3.6 ms. It sorts
    exact integer keys of the coordinates rounded to 1e-4 with 16-bit
    radix passes instead of `np.unique` on a structured array; the
    order and the site kept from each group of duplicates are those of
    `np.unique`.
  - The results are unchanged (checked against the old algorithms in
    `tests/test_large_lattices.py`).
- **`kpm` is up to 12x faster.** Measured on a 4+6-core Apple M4, old vs
  new code back to back:
  - `dos` on 10^6 sites (512 moments, 10 vectors): 27 s to 2.4 s (11x).
  - `spectral_function` (10^6 sites, 20 k-points): 28 s to 2.5 s (12x).
  - `ldos`: 5x. `time_evolution`: 2x. Complex Hamiltonians: 3-4x.
  - `conductivity`: 1.5-2x. `hall_conductivity`, `optical_conductivity`
    and `nonlinear_optical_conductivity`: 1-1.3x, because the dense
    O(M^2 N) moment products dominate them, as before.

  What changed:
  - Sparse products run on fixed row blocks in threads (SciPy releases the
    GIL). A real Hamiltonian acts on complex vectors as on real columns.
  - The dot products of the moments are fused into each row block.
  - The Chebyshev recursion runs in place, with no negation pass.
  - `conductivity` computes only Re mu_mn.
  - New `kpm.set_workers` sets the thread count (default: CPUs, at most 4).
    Results do not depend on it. Outputs agree with the previous version to
    rounding (relative 1e-9 or better).

- **`GrapheneSystem.get_butterfly` is 2.4-20x faster on centred flakes.**
  Measured on a 4+6-core Apple M4 (N = 50, old vs new code back to back):
  - `hexagon_zigzag(20)` (2400 sites): 3.3 s to 0.26 s (13x).
  - `circle(41)` (3180 sites): 9.3 s to 0.46 s (20x).
  - `hexagon_armchair(8)`: 10x. `hexagon_zigzag(10)`: 7.6x.
  - `circle(40)`, `triangle_zigzag(40)`: 6x. `triangle_armchair(20)`:
    3.7x. `square(20)`: 2.4x.

  What changed:
  - The point operations about the origin that keep the strained
    Hamiltonian (`C_3v` for a triaxially strained flake with that
    symmetry) block-diagonalize it in a symmetry-adapted basis.
  - Blocks that are rows of one representation share a spectrum, so they
    are diagonalized once.
  - When an operation swaps the sublattices and reverses the strain (`C_6v`
    flakes), the spectrum at -beta is reused.

  The gain follows the flake's symmetry about the origin: a flake with
  none there keeps the previous speed. Results agree with the full
  diagonalization to 1e-13.
- **`higher_order` is 3-11x faster.** Measured on this machine:
  - `quadrupole_moment` is 6x faster at nk = 20, 9x at nk = 40 and 11x at
    nk = 80.
  - `wannier_bands` and `wannier_sector_polarization` are 5.5-6x faster.
  - `corner_charges` is 6-7x faster up to 16 x 16 cells and 3.3x at
    24 x 24 cells.

  What changed:
  - The occupied states of the mesh go through `KSpace._subspaces`.
  - One `eig` per Wilson line gives the Wannier states at every base
    point, by conjugating the loop with the partial products. It replaces
    one loop per base point.
  - Link unitaries use a Newton-Schulz polar iteration, with SVD only for
    nearly singular links.
  - The nested loop needs only the determinants of the links.
  - `quadrupole_moment` diagonalizes the mesh once for both directions.
  - `corner_charges` uses the real divide-and-conquer solver on real flake
    Hamiltonians.

  Results equal the old ones to 2e-13. The remaining time is mostly the
  diagonalization of the k-mesh or of the flake.
- **`KSpace` uses threads by default; `wannier_flow` is 1.2x faster serial,
  5x with threads.** `KSpace.workers` now defaults to the number of CPUs,
  at most 8 (as `kpm`), not 1: on a 10-core Mac, `mesh_bands`,
  `get_bands`, `berry_curvature` and the other k-mesh tools run about 4x
  faster with no change to user code. A chunk is split across threads
  only when it holds about a millisecond of work (`2**18 / norb**3`
  k-points), so calls at a few k-points start no threads.
  `set_workers(1)` restores the old behaviour. `wannier_flow` (and so
  `z2_invariant`) diagonalizes the k-points of all its Wilson loops
  together through the new `KSpace._loops` (in batches of about 64 MB of
  eigenvectors, `kspace._LOOP_BATCH`). It used to make one small
  `_subspaces` call per line, which threads made slower: 16 orbitals,
  200 x 101 k-points, 0.54 s serial and 0.78 s with 8 threads, now 0.44 s
  and 0.15 s. The Wilson matrices are the same products in the same order.
- **`floquet` is 1.5-23x faster.** `FloquetKSpace.get_ham` at one k-point
  is 23x faster, its band grids, Chern numbers and `k_path` 3.3-3.6x,
  `step_drive` Chern numbers 8x, `evolution_operator` and
  `effective_hamiltonian` 3x, `winding_number` 2-2.2x and
  `edge_state_count` 2.4x. The Bloch Hamiltonians of every vector potential
  A(t_m) come from one `_bloch_sum` at the shifted momenta k + A, with the
  orbital phases put back. 2x2 exponentials use their closed form. The
  time-ordered product is a tree of stacked matrix products. All k-points
  are diagonalized together through the Cayley transform of U, which is
  Hermitian (`eigh`). A matrix whose eigenvectors fail a 1e-12 residual
  check falls back to the Schur form used before. `winding_number`
  evaluates all Gauss-Legendre nodes of all steps in batches. The
  speedups are smallest for ribbons, where LAPACK `expm` and `eigh` on
  40x40 blocks dominate, and for `DrivenKSpace`, where the user's
  Hamiltonian callable dominates. Results agree with the old ones to
  2e-14. `test_default_unchanged` now compares to 1e-12, not bit for bit.
- **`graphene` strain is 27-160x faster, `get_butterfly` 7-15x.**
  `set_hop_linear_strain` and `get_beta_lims` find the nearest-neighbour
  bonds with the k-d tree search (`System._sparse_distances`) at every
  size, not from the table of all pairwise distances (1728-site disc:
  158 ms to 6 ms; 4698 sites: 1.2 s to 8 ms). `get_butterfly` finds the
  bonds once and builds the Hamiltonian twice, since it is linear in the
  strain. Without onsite terms the spectrum is plus/minus the singular
  values of the half-size 'a'-'b' block, plus the zero modes of unbalanced
  sublattices, rather than a full diagonalization. Real matrices are
  diagonalized as real (2400 sites, 5 strains: 14 s to 0.9 s). Bonds are unchanged, and
  spectra agree with the old ones to 1e-13.
- **`bdg.s_wave_gap` is 16x faster** on the gallery's BCS workload (L=12
  torus from T=0 to 1.2 Tc plus the proximity chain: 1.77 s to 0.11 s,
  748 diagonalizations to 40), and up to 57x near Tc (0.95 Tc: 284 to 5).
  The linearly mixed fixed-point iteration is replaced by Newton's method
  with an analytic Jacobian (Daleckii-Krein, from the same eigenvectors)
  and GMRES, guarded against falling into the normal state Delta = 0. Gaps
  agree with the old solver to its tolerance; `iterations` now counts
  Newton steps, and `mixing` only damps the steps of a growing gap.
- **`dos.density_of_states` (Gaussian) is 20-60x faster** on uniform
  grids (`Plot.dos`, `KSpace.plot_dos`): each level goes to its nearest
  grid point and the Gaussian is summed as a short convolution, cut where
  it falls below 1e-17 of its peak. Results agree with the dense sum to
  1e-13 of the peak; the Lorentzian and non-uniform grids keep it.
- **`dos.tetrahedron_dos` is 4-14x faster** (6x on a 64^3 mesh, 14x on
  200^2), same results to 1e-14: the edge index of every mesh point is
  found once and sorted with the vertex energies, each simplex evaluates
  one polynomial piece per crossing, and fixed slabs of the mesh are
  shared among threads. New `dos.set_workers(n)` (default
  `min(4, cpu_count)`, as `kpm.set_workers`); the result does not depend
  on it.

### Fixed

- **`Lattice.remove_dangling` no longer fails on stacked sites.** When
  every site had 7 or more others at the same position (once dangling
  sites were gone), the 8 nearest neighbours of each site were all at
  distance 0. The shortest bond then came from an empty array, and
  `remove_dangling` raised `ValueError: zero-size array to reduction
  operation minimum`. It now takes the shortest nonzero distance among
  all pairs within the bound. If peeling leaves no bond of that length,
  it starts again with the next one, as the old loop did whenever it
  ended without error (`test_probed_sites_all_stacked`).
- **The adaptive refinement of the Berry-curvature responses no longer
  depends on rounding noise.** `refine > 1` picked the hot cells with
  `np.argsort` of the curvature size. When symmetric cells tied at the
  cutoff, rounding noise chose among them: `hall_conductivity` of the
  Haldane model (`nk=16`, `refine=3`) moved by 3.5e-4 between a model and
  its Wannier90 round trip on Linux, whose sizes differ by 2e-10. Sizes
  within 1e-7 (relative) of their predecessor in the descending order are
  now ties, ranked by mesh index (rounding them would still split
  near-equal sizes across a rounding edge).

## 0.9.0 -- 2026-11-21

### Added

- **Migration guides** (roadmap item 15): "Coming from Kwant" and
  "Coming from PythTB" in the docs, each with a side-by-side table of
  the same tasks, the differences of convention, and one model ported
  line by line whose numbers agree with the other package (run, with
  their assertions, by `make -C docs publish`).
- **Wannier90 output and `_tb.dat` input** (`tbkit.io`, roadmap item 2):
  - `write_wannier90(ks, seedname)` writes `seedname_hr.dat`,
    `seedname_tb.dat`, `seedname.win` and `seedname_centres.xyz` (also
    `write_hr`, `write_tb` alone), for 2D and 3D models, with 12
    decimals: `read_wannier90` gives the bands back to 1e-12.
  - `read_wannier90_tb(tb, ...)` (and `read_tb`) reads Wannier90's
    `seedname_tb.dat`: the cell, the Hamiltonian and the matrix elements
    of the position operator between the Wannier functions. The centres
    become the orbital positions, and the other elements are kept
    (`elements=True`, the default; `save_model` stores them).
  - With them, the responses of `positions=True` use the whole position
    operator (Wang, Yates, Souza and Vanderbilt 2006): the velocity is
    `i[H, r]` and the band curvature gains that of the Wannier
    functions' own Berry connection, in `hall_conductivity`,
    `anomalous_nernst_conductivity`, `thermal_hall_conductivity` and
    `optics.optical_conductivity`. Checked on the Haldane model rewritten
    in a k-dependent basis (non-commuting, curling connection): the
    anomalous Hall conductivity of the metal is that of the original
    model to 1e-11, where the centres alone are off by up to 0.2 e²/h.
    `spin_hall_conductivity`, `orbital_magnetization`, `axion_angle`,
    `optics.berry_curvature_dipole` and `optics.shift_current` refuse
    such a model with `positions=True` instead of ignoring the elements.
- **Models exchanged with other codes** (`tbkit.interop`, roadmap item 2).
  None of these packages is a dependency: each function imports its
  package when called, never on `import tbkit`.
  - ASE: `lattice_from_ase(atoms)` and `lattice_to_ase(lat)` (the unit
    cell, or with `sites=True` the finite sample as a cluster).
  - PythTB, 1.x (`tb_model`) and 2 (`TBModel`): `from_pythtb`,
    `to_pythtb`, spinful models included. Both store
    `<i,0|H|j,R>`, so the hoppings translate one to one; PythTB 2.0
    still includes the orbital positions in its Bloch phases. Checked
    against PythTB 1.8.0 and 2.0: the same bands (to 1e-15), Chern
    numbers and Z2 invariants, on the Haldane and Kane-Mele models of the
    paper.
  - TBmodels: `to_tbmodels(ks, path=)` (and its HDF5 file). Z2Pack:
    `z2pack_hamiltonian(ks)`, the callable `H(k)` of `z2pack.hm.System`,
    and `to_z2pack(ks, bands=)`; Z2Pack's Chern number has tbkit's sign
    on the surface `lambda t1, t2: [t2, t1]`. qsymm: `to_qsymm(ks)`, a
    `BlochModel` (qsymm finds the 24 operations of graphene that
    `find_symmetries` finds).
  - pybinding: `to_pybinding(ks)` (a `Lattice`) and `from_pybinding`
    (a `Lattice` to a `KSpace`, a `Model` to its matrix and positions).
    pybinding's Bloch phases are `e^{-ik.R}`: its `H(k)` is tbkit's
    `H(-k)`.
  - Kwant: `to_kwant(sys_or_transport, sys=)`, a `Builder`. A
    `Transport`'s leads become a copy of their first cell plus a
    `ModesLead` of the lead's `h0`, `v` and conservation law: Kwant gives
    the same transmissions, spin-resolved blocks included (to 1e-10).
    `from_kwant(fsys, params=)`: the Hamiltonian matrix and orbital
    positions of a finalized system.
  - Not done: the optional physical units of item 2 (eV, Angstrom, tesla,
    e²/h), which the roadmap puts after items 13, 14 and 1.

- **A library of named models: `tbkit.models`.** One call per model,
  with the parameters of the original paper as keyword arguments, and a
  `KSpace` as the result, so every band, topology and response tool
  applies; `bridges.finite_system` cuts the same model into a `System`
  (spinless models), `bridges.finite_model` into a sparse Hamiltonian
  (all). The models: `ssh`, `rice_mele`, `rice_mele_pump` (the Thouless
  pump, the cycle as a second momentum), `kitaev_chain`, `haldane`,
  `qi_wu_zhang`, `kane_mele`, `bhz`, `tmd_three_band` (the three-band
  model of the group-VIB dichalcogenides of Liu et al., PRB 88, 085433
  (2013), with `TMD_PARAMETERS` for MoS2, WS2, MoSe2, WSe2, MoTe2 and
  WTe2 and, with `spin=True`, their spin-orbit coupling),
  `topological_insulator_3d` and `weyl_semimetal`. Each gives, in each
  phase, the invariant its gallery example asserts, and the gallery
  examples that are not about building the model now call the library.
- **Every eigenstate in an energy window: `System.get_eig_window(e_min,
  e_max, eigenvec=False, n_slice=50)`** (also `OrbitalSystem`, without
  an overlap). Spectrum slicing for Hermitian Hamiltonians: the number
  of eigenvalues below an energy comes exactly from Sylvester's law of
  inertia (the negative pivots of a sparse LDL^dagger factorization by
  SuperLU), the window is bisected until each slice holds at most
  `n_slice` eigenvalues, and each slice is solved by shift-invert
  Lanczos with deflation, so that the copies of a degenerate level that
  Lanczos alone misses are found too. Nothing is dense: the 320 states
  in |E| <= 0.15t of a disordered graphene flake of 28,800 sites take
  8 s. Example: `large_scale/plot_spectrum_slicing.py`.
- **Second-order optical conductivity by the kernel polynomial method:
  `kpm.nonlinear_optical_conductivity(ham, derivatives, omega1, omega2,
  component)`**, KITE's `conductivity_optical_nonlinear`:
  sigma^abc(omega1, omega2) of a large sample (second-harmonic
  generation, shift and injection currents, optical rectification) in
  the velocity gauge, from the three-index Chebyshev moments
  Tr[T_m h^a T_n h^b T_p h^c] and the two- and one-index moments of the
  higher derivatives. `KSpace.finite_derivatives(n_cells, component)`
  gives the derivatives h^{ab...} of the Hamiltonian of a finite sample
  with respect to the vector potential. Checked against the sum over
  eigenstates of the density matrix to second order (the error falls as
  (pi a / M eta)^2: 2-5% at 0.17) and, in the limit of small
  broadening, against the length-gauge `optics.shift_current` (to 1.2%
  at eta = 0.02t on the Rice-Mele chain). Example:
  `large_scale/plot_kpm_nonlinear_optical_conductivity.py`.

### Changed

- The README quick start names its `System` instance `system`: `sys`
  shadowed the standard-library module.

- **The docs are built and published locally.** The `docs` CI job builds
  the pages without running the gallery examples (`make -C docs
  html-noplot`), and the release workflow no longer deploys them.
  `make -C docs publish` runs the examples, the paper listings, the
  migration-guide ports and the coverage report, and pushes the result
  to the gh-pages branch (`NOPUSH=1` stops before the push).

- **Faster scattering matrices with MUMPS.** `Transport` has a `solver`
  attribute: `'mumps'` (the optional
  [python-mumps](https://gitlab.kwant-project.org/kwant/python-mumps)
  package, `conda install -c conda-forge python-mumps`), `'superlu'`
  (SciPy, as before) or `'auto'`, the default. `'auto'` takes MUMPS when
  it is installed and a lead has at least 50 orbitals, and SuperLU
  otherwise: on small devices and on narrow ones, however long, SuperLU
  is as fast or faster. In the threads of `set_workers` it also keeps
  SuperLU, because MUMPS factorizes one matrix at a time (tbkit guards
  it with a lock). Without python-mumps nothing changes.
  Where only the leads matter (`smatrix`, the transmissions, their
  eigenvalues, the conductance matrix and the noise, with or without
  `eta`), MUMPS returns the Schur complement of the device on the lead
  sites and tbkit solves that small dense system, with no triangular
  solve over the device. When the device cut from its leads has an
  eigenvalue at the energy (a clean strip at `E = 0`), the Schur
  complement is ill-conditioned: tbkit sees it by its size and
  factorizes the whole matrix instead, as it does for `wave_function`,
  `ldos` and the currents, which need the whole solution.
  On the benchmark of the paper (a disordered square device with two
  square leads, one thread), `smatrix` takes 0.26 s instead of 0.54 s
  at 25,600 sites, 1.7 s instead of 5.3 s at 102,400 sites and 11.7 s
  instead of 47 s at 409,600 sites, with the same transmissions to
  1e-12. Kwant 1.5.0 takes 0.33 s, 2.3 s and 17.1 s: tbkit is now 1.1
  to 2 times faster than Kwant at every size of the benchmark, and
  uses 0.6 to 0.8 of its memory from 25,600 sites on.
- **Less memory for the lead amplitudes with SuperLU.** The solutions
  of the column blocks stayed in memory until the last block, although
  only their lead rows are kept. They are now freed block by block: at
  409,600 sites the peak memory of `smatrix` goes from 5.1 GB to 2.2 GB.

## 0.8.0 -- 2026-11-16

### Added

- **Crystal symmetry** (`tbkit.symmetry`, roadmap item 6):
  - `Operation(rotation, translation, orbitals, antiunitary)`: a
    space-group operation (`Operation.about` a centre, `rotation` and
    `mirror` matrices, products `g1 @ g2` and powers), and
    `representation(ks, op, k)`, its matrix `U_g(k)` on the Bloch basis
    (permutation of the orbitals with lattice phases, the spin-1/2
    rotation with `spin=True`). `KSpace.symmetry_error` accepts an
    `Operation`.
  - `find_symmetries(ks, orbitals=, antiunitary=)`: the operations of the
    Bravais lattice that leave the model invariant, about a common centre
    for a symmorphic structure (graphene: the 12 of C6v, 24 with time
    reversal, as qsymm finds).
  - `irreps(ks, k)`: the little group of k and the irreducible
    representation of each level (the ten 2D point groups and T, Th, O,
    Td, Oh; spinless, symmorphic). `KSpace.plot_bands(irreps=)` writes
    them at the nodes of the path.
  - Symmetry indicators: `rotation_indicator` (the Chern number modulo n
    from the C_n eigenvalues), `inversion_indicators` (z4 and the weak
    z2 of a 3D inversion- and time-reversal-symmetric insulator),
    `corner_charge` (the corner charge of a C4-symmetric insulator).
  - `symmetrize(ks, ops)`: the group average of the hoppings, which gives
    a noisy Wannier90 model its exact degeneracies back (equal to
    TBmodels' `symmetrize`).
  - `higher_order.corner_charges(..., background=)`: an ionic background
    other than the neutralizing one.
  - Gallery examples `tight_binding/plot_irreps_of_graphene_bands.py`,
    `tight_binding/plot_symmetrizing_a_wannier90_model.py`,
    `topology/plot_chern_number_from_rotation_eigenvalues.py`,
    `topology/plot_symmetry_indicators.py` and
    `higher_order/plot_corner_charge_from_rotation_eigenvalues.py`, with
    the history entries 1936 (Bouckaert, Smoluchowski and Wigner), 2012
    (Fang, Gilbert and Bernevig) and 2017 (symmetry indicators and
    topological quantum chemistry).
- **Chebyshev time evolution, spectral function and optical conductivity
  of large samples** (`tbkit.kpm`, roadmap item 1), on the Chebyshev
  recursion of the kernel polynomial method, without diagonalizing:
  - `time_evolution(ham, psi_init, times)`: `exp(-iHt)` expanded with
    Bessel coefficients (Tal-Ezer and Kosloff 1984), exact to machine
    precision at any step. `Propagation.get_propagation(...,
    method='chebyshev')` uses it; the default stays Crank-Nicolson, which
    also takes non-Hermitian Hamiltonians.
  - `spectral_function(ham, positions, k, orbitals)`: `A(k, E)` from the
    moments of one plane wave per sublattice (KITE's `arpes`), equal to
    `moire.spectral_function`'s unfolding on a torus.
  - `optical_conductivity(ham, vel, omega, e_fermi, temperature)`:
    `Re sigma_xx(omega)` from the Kubo-Greenwood formula with two-index
    moments, in e^2/h, the real part of `optics.optical_conductivity`.
  `spectral_function` computes its moments in pairs (half the products),
  and the two-index moments of `conductivity` are accumulated in blocks
  (half the memory). Gallery examples
  `large_scale/plot_chebyshev_time_evolution.py` (with the history entry
  1984, the Chebyshev propagator), `large_scale/plot_kpm_spectral_function.py`
  and `large_scale/plot_kpm_optical_conductivity.py`.

- **Reactive and Hall parts of the KPM optical conductivity**
  (`kpm.optical_conductivity`, roadmap item 1): `vel_b=` gives an
  off-diagonal component `sigma_ab` (with `vel=vy, vel_b=vx`, the optical
  Hall conductivity `sigma_yx`), and `part='imag'` or `part='complex'`
  the reactive part, a principal value over the spectral function of the
  transitions (Kramers-Kronig), from the same moments. The default
  (`part='real'`, no `vel_b`) returns the same numbers as before. Checked
  on a Haldane torus with the exact trace against
  `optics.optical_conductivity` on the same k-mesh: `Re sigma_yx(omega ->
  0)` is the Chern number to 1%, and `Re sigma_yx` and `Im sigma_xx`
  below the gap agree within 1-2%. Gallery example
  `large_scale/plot_kpm_optical_hall_conductivity.py`.
- **Exact diagonalization of small interacting clusters** (`tbkit.manybody`).
  `exact_diagonalization(ham, n_up, n_dn, U=, V=)` gives the lowest
  eigenstates of the (extended) Hubbard model of any single-particle
  matrix in the sector (N_up, N_down), or of spinless fermions
  (`n_dn=None`), exactly: sparse Fock-space Hamiltonian, Lanczos above
  1500 states, about 12 sites at half filling. The `ExactResult` gives
  densities, double occupancies, density and spin correlations and the
  total spin. `project_interaction` projects a density-density
  interaction onto a set of single-particle states (a flat band), and
  `exact_diagonalization(..., W=, momentum=)` takes the resulting
  two-body interaction in one sector of total crystal momentum.
  `FockSector` exposes the basis and the sparse Hamiltonian.
- **Twisted boundary conditions**: `KSpace.finite_ham(n_cells,
  periodic=True, twist=theta)` threads a flux `theta / 2 pi` through
  each cycle of the torus (the spectrum of the mesh shifted by
  `theta_a / N_a`).
- Gallery examples `correlations/plot_exact_diagonalization_vs_mean_field.py`,
  `correlations/plot_lieb_wu_hubbard_chain.py` and
  `correlations/plot_fractional_chern_insulator.py`, with the history
  entries 1968 (Lieb and Wu) and 2011 (fractional Chern insulators). The
  Nagaoka example uses `exact_diagonalization` instead of its own
  Fock-space code.
- **Sublattice tags longer than one character** (`'Mo'`, `'Se1'`, up to 8
  characters). The `tag` field of `Lattice.coor` is `'U8'` (it was
  `'U1'`) and that of `System.hop` is `'U16'` (it was `'U2'`, still
  `tag_i + tag_j`). A bond selector `'tag'` of `System.set_hopping`,
  `change_hopping_*`, `KSpace.set_hopping`/`set_overlap` and
  `neighbour_hoppings` may be a pair of tags, `('Mo', 'S')`. It matches
  the tags of the two sites, so `('M', 'oS')` and `('Mo', 'S')` stay
  distinct although both join to `'MoS'`. Two-character strings (`'ab'`)
  work as before. `OrbitalSystem.set_slater_koster` accepts
  pairs as keys of its per-pair bond integrals, and `read_wannier90` and
  `continuum.discretize` accept longer tags. `add_sites` still takes `'U1'`
  arrays (any tag field from `'U1'` to `'U8'`), and `load_model` reads
  archives written with the old dtypes.

### Changed

- **Crank-Nicolson time evolution is sparse.** `Propagation.get_propagation`
  and `get_pumping` factorize `i - dz H/2` once per Hamiltonian
  (`scipy.sparse.linalg.splu`) instead of inverting a dense matrix: 100
  steps on a 22,500-site square lattice take 0.3 s, where the dense
  inverse needed 8 GB. The states are the same to rounding (1e-15).
- **Broadened transport paths are sparse.** With an explicit `eta` (and
  for non-Hermitian leads or `lead_in == lead_out`), `Transport.transmission`,
  `transmission_matrix`, `conductance_matrix`, `four_terminal_resistance`,
  `transmission_eigenvalues`, `shot_noise`, `fano_factor`, `bond_currents`
  and `local_currents` take only the columns of `G^r` on the lead sites,
  from one sparse LU of `E + i eta - H - Sigma`, instead of inverting the
  dense device. The results are the same to rounding. Only `get_green`
  and `self_energy`, which return full matrices, still build the dense
  `Transport.ham`.
- **`s_wave_gap` is about 5x faster for real models.** When `ham` and
  `delta0` are real, the BdG matrix is diagonalized in real arithmetic
  (`eigh` of a real symmetric matrix) instead of complex. The gap is the
  same to rounding, and `delta` and `states` are still complex arrays.
- **The type check is blocking.** `mypy tbkit` has passed since the NumPy
  >= 2.3 stub fixes, so the CI job `typecheck` no longer runs with
  `continue-on-error`: a type error now fails CI.

## 0.7.0 -- 2026-10-30

### Added

- **Threads over energies.** `Transport.set_workers(n)` and
  `RecursiveTransport.set_workers(n)` spread the energies of
  `transmission`, `shot_noise`, `fano_factor` and the Fermi-window
  integrals (`conductance`, `thermoelectric`, `conductance_matrix` and
  `four_terminal_resistance` at a finite temperature) over `n` threads
  (`concurrent.futures`, as `KSpace.set_workers` does for k-points).
  `KSpace.surface_spectral_function` now uses the `KSpace` workers too,
  one task per k-point, with the energies split into chunks when there
  are fewer k-points than threads. The default stays one thread, with
  unchanged results.
- **`quantum_geometric_tensor` over many k-points.** `k` can be an
  array of shape (nk, dim); the result then has shape (nk, dim, dim).
  A single k-point still returns one (dim, dim) tensor.
- **Superfluid weight.** `bdg.superfluid_weight(ks, delta, mu, nk,
  temperature)` gives the superfluid weight tensor of an s-wave
  superconductor: the curvature of the BdG grand potential per unit
  volume in a uniform vector potential (Peierls phases on the bond
  vectors, fixed onsite pairing, the spin-down electrons the
  time-reversed partners of `ks`). It is n/m for a dispersive band and,
  for an isolated flat band, the quantum-metric formula of Peotta and
  Törmä (2015). `error_handling.pairing_amplitudes` takes the name of
  the parameter it checks.
- **History: flat-band superconductivity** (2015, Peotta-Törmä) in
  `interactions_breakthroughs.rst`, with its own asserted example,
  `superconductivity/plot_flat_band_superconductivity.py` (dimerized
  Lieb flat band and the Harper-Hubbard Chern band). The passing mention
  in the quantum-metric entry now points to it.
- **Non-Hermitian symmetry classes.** `KSpace.non_hermitian_class`
  names the 38-fold class (Kawabata, Shiozaki, Ueda and Sato 2019; Zhou
  and Lee 2019) from the operators of time reversal, particle-hole and
  chiral symmetry, their transposed or conjugated partners (TRS†, PHS†),
  sublattice symmetry and pseudo-Hermiticity. It checks each one, closes
  them under products (refusing a leftover unitary symmetry), and
  returns the name in Kawabata et al.'s tables (for example 'AI†',
  'BDI + S-+', 'D + η+'), or with `canonical=True` the representative of
  the 38 classes. `KSpace.symmetry_error` takes `transpose=True` for
  symmetries with H^T (H^dagger together with `antiunitary`).
- **History: the 38-fold way** (2018/2019) in `driven_breakthroughs.rst`,
  with its own asserted example, `non_hermitian/plot_38_fold_way.py`.

### Changed

- **Batched per-k loops.** `biorthogonal_berry_curvature` (and
  `biorthogonal_chern_number`) diagonalizes the whole mesh with one
  stacked `eig`, takes the left eigenvectors from the inverse of the
  right ones and computes the link determinants as stacked arrays.
  `quantum_geometric_tensor` gets every projector it needs, at k and at
  k +- dk, from one batched diagonalization. The Floquet `get_ham` of
  `DrivenKSpace` and `FloquetKSpace` (and so their bands, Berry
  curvature and Chern numbers) evolves all the k-points together, one
  stacked matrix exponential per time step, instead of one evolution
  per k-point. Results agree with the old loops to 5e-12 or better.
  Speedups on one thread: 7x for the biorthogonal curvature of a
  non-Hermitian Haldane model (60 x 60 mesh), 60x for the tensor over
  a 30 x 30 mesh and 30x for H_F of driven graphene at 200 k-points
  (60 time steps).
- **The rest of `Transport` on the sparse factorization.**
  `transmission_matrix`, `conductance_matrix`, `four_terminal_resistance`,
  `bond_currents`, `local_currents`, `transmission_eigenvalues`,
  `shot_noise` and `fano_factor` now default to `eta=None`, as
  `transmission` already did: the transmissions and transmission
  eigenvalues come from the blocks of the scattering matrix, and the
  currents from the scattering states (`G Gamma_q G^+ = sum_a psi_a
  psi_a^+`, on the bonds of the sparse device only), all from one sparse
  factorization per energy. The dense matrix is never built. Before,
  they inverted the dense device with Sancho-Rubio leads at
  `eta = 1e-9`. The results agree with that path to O(eta), about 1e-7
  on the Hall bar of the tests, and are now exact up to the band edges
  of the leads: the rows of the conductance matrix sum to zero to
  1e-10, not 1e-6, and the Hall plateau R_xy = 1 comes out within 5e-10
  instead of 2e-7. On a disordered 60 x 20 strip, the local currents,
  Fano factor and conductance matrix at one energy take 0.044 s
  instead of 0.76 s. A 400 x 50 strip (20,000 sites, 0.85 s), whose
  dense Green's function would take 6.4 GB, now fits.
  `transmission_eigenvalues` keeps its length, min(len(sites_in),
  len(sites_out)), with the closed channels as zeros. Passing an `eta`
  keeps the dense Caroli path. Non-Hermitian leads fall back to it with
  `eta = 1e-9`, as does `lead_in == lead_out` for the eigenvalues and
  the noise.

## 0.6.2 -- 2026-10-29

### Changed

- **Faster Bloch matrices.** `KSpace._bloch_sum`, behind every Bloch
  matrix of the package (`get_ham`, overlaps, Peierls phases, the
  velocities of the Kubo and optical responses, Floquet grids), now
  groups the hoppings by lattice vector and builds H(k) at many
  k-points as one matrix product, sum over R of exp(ik.R) T_R, with
  the orbital positions as row and column phases. It used to evaluate
  one complex exponential per hopping and k-point. On the 32-orbital
  benchmark model of the paper (200 x 200 mesh, one thread), building
  the matrices takes 0.13 s instead of 2.7 s, with the same matrices
  to 4e-16. End to end, band energies take 1.5 s instead of 3.9 s, the
  Chern number 2.8 s instead of 5.2 s and the Wilson-loop flow 2.9 s
  instead of 5.2 s, now faster than PythTB 2 (2.1 s, 8.2 s and 3.4 s).
  Models whose hoppings fill less than `KSpace.group_fill`
  (1%) of the dense per-R blocks, such as large moiré supercells, keep
  the hopping-by-hopping sum, which is cheaper there and needs no
  dense blocks.

## 0.6.1 -- 2026-10-15

### Changed

- **Faster scattering matrices.** `Transport.smatrix` and the default
  `Transport.transmission` are 3.2 to 3.8 times faster on the
  benchmark of the paper (a disordered square device with two
  square leads: 16.8 s to 5.3 s at 102,400 sites, 176 s to 46 s at
  409,600 sites, one thread), with the same transmissions to 1e-11.
  Kwant is now 2.4 to 2.7 times faster at those sizes, down from 6.5
  to 10.
  The lead modes took most of the time: a complex QZ of the 2m x 2m
  transfer-matrix pencil, then one m x m `eigh` per propagating
  mode. `_lead_modes` now uses the ordinary eigenproblem when the
  lead hopping `v` is well conditioned (QZ only for a singular `v`),
  real arithmetic for real leads, and the eigenvectors of one `eig`
  for the non-degenerate propagating modes. The device solve keeps
  only the lead rows of the solution, from a sparse right-hand side
  densified in column blocks, which lowers the peak memory.

### Fixed

- **Published coverage report.** The README's link to the HTML
  coverage report (https://cpoli.github.io/tbkit/coverage/) returned
  404: coverage.py writes a `.gitignore` of `*` into its HTML
  directory, so the git-based gh-pages deploy left the report out.
  The release workflow now deletes that file before deploying.
- **Canonical docs URL.** `html_baseurl` is set, so every docs page
  declares its canonical `https://cpoli.github.io/tbkit/` address to
  search engines.

## 0.6.0 -- 2026-10-13

### Added

- **The history page is split by theme**: `docs/source/history.rst`
  became `docs/source/history/`, an index plus one page per section of
  the example gallery (models, fields, topology, response, interactions,
  driven).

- **Five history breakthroughs on driven and open systems**, each with
  its own asserted example: Landau-Zener tunnelling and Zener breakdown
  (1932/1934, `dynamics/plot_landau_zener_tunnelling.py`), dynamic
  localization and coherent destruction of tunnelling (1986/1991,
  `floquet/plot_dynamic_localization.py`), discrete optics in waveguide
  arrays (1999/2003, `dynamics/plot_discrete_optics_in_waveguide_arrays.py`),
  the photovoltaic Hall effect (2009,
  `floquet/plot_photovoltaic_hall_effect.py`) and the generalized
  Brillouin zone (2018/2019,
  `non_hermitian/plot_generalized_brillouin_zone.py`, which takes over
  the GBZ section of `non_hermitian/plot_skin_effect.py`).

- **Four history breakthroughs on flat bands and interactions**, each
  with its own asserted example: the Bogoliubov-de Gennes equations
  (1966, `superconductivity/plot_bogoliubov_de_gennes_equations.py`),
  Nagaoka and Mielke-Tasaki flat-band ferromagnetism (1966/1991-1992,
  `correlations/plot_flat_band_ferromagnetism.py`), magnetism of
  triangular graphene nanoislands (2007,
  `correlations/plot_triangular_graphene_nanoislands.py`, which takes
  over the graphene triangles of `correlations/plot_lieb_theorem.py`; that
  example now shows the ferrimagnet of the Lieb lattice) and Majorana
  nanowires (2010, `superconductivity/plot_majorana_nanowire.py`).

- **Six history breakthroughs on fields, strain and disorder**, each with
  its own asserted example: Rashba spin-orbit coupling (1959/1984,
  `orbitals/plot_rashba_spin_orbit_coupling.py`), Zak's magnetic
  translation group (1964, `magnetic_field/plot_magnetic_translation_group.py`),
  Lifshitz tails (1964, `disorder/plot_lifshitz_tails.py`), the inverse
  participation ratio and multifractality (1970/1980,
  `disorder/plot_inverse_participation_ratio.py`), Aubry-André
  localization (1980, `disorder/plot_aubry_andre_localization.py`) and
  vacancy-induced zero modes in graphene (2006,
  `disorder/plot_vacancy_zero_modes.py`). The IPR definition moved from
  the Anderson entry into its own.

- **`Transport.attach_lead(..., extend=True)` completes a ragged
  interface.** A device whose edge does not end with a complete lead cell
  (a disc under a strip, a graphene flake under a zigzag lead) was refused.
  With `extend=True`, the missing lead sites are added to the device, with
  the lead's onsite energies and hoppings, by a flood fill from the lead
  towards the device (as in Kwant). They are appended after the device's
  sites, and the method returns the enlarged Hamiltonian and the site
  positions. The default (`extend=False`) is unchanged. Example:
  `transport/plot_completing_lead_interfaces.py`.

- **`KSpace.mesh_grid(..., monkhorst_pack=True)` and `mesh_bands(...,
  monkhorst_pack=True)` build the Monkhorst-Pack grid** (2r - q - 1)/2q,
  symmetric about Gamma: the same points as the default Gamma-centred
  grid for odd q, shifted by half a step for even q. The default
  (`False`) is unchanged.

- **`kspace.cubic_path(points, names, a, axes)`** builds a k-path of a
  cubic crystal from high-symmetry points tabulated in units of 2pi/a
  along the cubic axes (optionally rotated). It was a helper nested in
  `high_symmetry_path`, which now uses the public function; exported from
  `tbkit`.

- **Six history breakthroughs on building and solving models**, each with
  its own asserted example: Brillouin zones and the Setyawan-Curtarolo
  paths (1930/2010, `tight_binding/plot_brillouin_zones_and_high_symmetry_paths.py`),
  Löwdin orthogonalization (1950, `orbitals/plot_lowdin_orthogonalization.py`),
  Monkhorst-Pack grids (1976, `tight_binding/plot_monkhorst_pack_grids.py`),
  fermion doubling (1981, `models/plot_fermion_doubling.py`), Lopez Sancho
  decimation (1985, `tight_binding/plot_surface_greens_function.py`) and
  zigzag edge states of graphene ribbons (1996,
  `tight_binding/plot_zigzag_edge_states.py`, which takes over the zigzag
  half of `topology/plot_edge_states.py`; that example now covers only the
  Kane-Mele helical edge states).

### Changed

- **`System.get_eig()` is about twice as fast on real Hamiltonians.** The
  Hamiltonian is stored as complex, so the eigenvalues of a real one (no
  magnetic field, no complex hoppings) went through the complex Hermitian
  solver. Without eigenvectors, a matrix with no imaginary part is now
  diagonalized with the real one: the same eigenvalues, about 2.2x faster at
  1000 sites. The eigenvector path is unchanged (`rn` stays complex). The
  3D Anderson-transition example runs in half the time, and the whole
  gallery about 14% faster.

### Fixed

- **`System.get_eig_sparse` killed the Python process at a two-fold
  eigenvalue.** It first factorized `H - sigma` at `sigma` itself and
  shifted only if SuperLU raised. With an eigenvalue exactly at `sigma`
  that is two-fold (two vacancies on one sublattice of graphene, at the
  default `sigma = 0`), SuperLU passes a negative size to BLAS instead of
  raising, and Apple's Accelerate aborts the process (`BLAS error:
  Parameter m passed to cblas_zgemv was -1`), real or complex matrices
  alike. The factorization now always uses `sigma` offset by about 1e-9
  (relative to the largest matrix element); the eigenvalues are
  unchanged.

## 0.5.0 -- 2026-10-03

### Fixed

- **The skin-effect example failed on some LAPACK builds**
  (`non_hermitian/plot_skin_effect.py`, seen with conda-forge NumPy 2.5.3
  on macOS). It compared the ring spectrum with E(k) after sorting both by
  angle, but E(k = pi) = -1.5 is real, and the sign of its roundoff
  imaginary part puts it first or last. The spectra are now compared as
  sets.

- **tbkit works again on the NumPy versions it declares** (`numpy>=1.24`).
  `import tbkit.system` (and so `import tbkit`) raised
  `ModuleNotFoundError: No module named 'numpy.char'` on NumPy < 2.0,
  because `system.py` imported `numpy.char` as a submodule, which exists
  only from NumPy 2.0; it now uses the `np.char` attribute. The
  finite-temperature branch of `kpm.hall_conductivity` called
  `np.trapezoid` (NumPy >= 2.0 only) and now calls
  `scipy.integrate.trapezoid`. The tests and three gallery examples
  (`moire/plot_band_unfolding.py`, `large_scale/plot_kernel_polynomial_method.py`,
  `tight_binding/plot_visualizing_a_model.py`) did the same. A test that
  required Petermann factors K >= 1 exactly now allows roundoff
  (NumPy 1.24 gives 1 - 1.1e-16). Pinned by the new CI job below.

### Added

- **The paper** (`paper/`): the manuscript for SciPost Physics Codebases,
  with cross-checks against Kwant 1.5.0 (transmission, transmission
  eigenvalues, lead modes, spin-resolved blocks, agreement to 2e-13) and
  PythTB 2.0.2 (bands, Chern numbers, Berry phases, quantum metric, hybrid
  Wannier centres, to 1e-10 or better), benchmarks against both, and the
  scripts behind every figure and table. See `paper/README.md`.

- **CI and releases.** The docs build, which re-runs every gallery
  example, now runs in CI (job `docs`), with the paper's code listings. Ruff
  lints `tbkit` (job `lint`, rules in `pyproject.toml`) and mypy runs as an
  advisory job. A `v*` tag triggers `.github/workflows/release.yml`: wheel
  and sdist, PyPI by trusted publishing, the GitHub Release from this file,
  and the gh-pages rebuild.

- **Docstrings for `GrapheneLattice` and `GrapheneSystem`**, the last public
  classes without one.

- **Wannier disentanglement and interpolation.** `wannierize` now also
  takes entangled bands: with more `bands` than trial orbitals, an outer
  energy `window=(E_min, E_max)` or a `frozen=(E_min, E_max)` inner window,
  it first picks at each k the `n_wann`-dimensional subspace of the window
  that minimizes Ω_I (Souza, Marzari and Vanderbilt 2001: an eigenproblem
  per k, iterated with linear `mixing`, at most `dis_iter` steps, until Ω_I
  changes by less than `dis_tol`), keeping the frozen states exactly, then
  localizes within it. `WannierFunctions` gains `dis_history`,
  `dis_converged`, `ham_k` (the Hamiltonian in the Wannier gauge) and
  `kspace(cutoff=1e-10)`, the Wannier-interpolated `KSpace`, H_mn(R) on
  the Wigner-Seitz images of the supercell, built by the same code as
  `io.read_wannier90`. For an entangled group, `gauge` has shape
  (N, len(bands), n_wann). Fewer trial orbitals than bands no longer raise
  a ValueError. Example: `models/plot_disentangling_entangled_bands.py`
  (the π bands of sp3 graphene, flat and buckled), with a new history
  entry.

- **Wannier functions.** The new module `tbkit.wannier` builds the
  maximally localized Wannier functions of an isolated group of bands of
  any `KSpace` model: `wannierize(ks, bands, trial, nk=12)`. It projects
  the Bloch states onto trial orbitals (a list of orbital indices, or an
  array of orbital combinations), applies Löwdin orthogonalization, then
  minimizes the Marzari-Vanderbilt spread by conjugate gradients with a
  parabolic line search. It returns a `WannierFunctions` with:
  - `functions`: the amplitudes on the `N1 x N2 x ...` cells of the mesh,
    indexed like the rows of `finite_ham(nk)`. `wf.system` gives the
    finite `System` (spinless models).
  - `centers` and `spreads`, and the parts `omega_i`, `omega_d` and
    `omega_od` of the total spread.
  - `gauge`, the unitary U(k), plus `history`, `converged` and
    `min_singular_value`, the smallest singular value of the projection.

  The overlaps include the orbital positions, so the centres agree with
  `KSpace.wannier_centers`. Spinful, 3D and embedded (a 2D lattice in 3D)
  models are supported. An isolated group that touches other bands on the
  mesh raises a ValueError (disentangle it instead, see above), as does a
  singular projection. New examples:
  `models/plot_building_maximally_localized_wannier_functions.py` (SSH
  chain and gapped graphene) and
  `topology/plot_wannier_obstruction_of_chern_bands.py` (the Haldane
  model: the spread diverges with the mesh in the Chern phase), with a new
  history entry for the second.

- **Automatic lead attachment.** `Transport.attach_lead(sys, ks,
  direction=1, conservation_law=None)` attaches a lead given as a 1D
  `KSpace` (e.g. a ribbon) to the device built from the `System` *sys*.
  The device sites at the lead's positions (with its tags) are matched to
  lead orbitals; the outermost matched cell along *direction* is the
  interface, coupled through the lead's hopping matrix `v`. No coupling
  matrix or site list to write by hand, and a lead may cover only part of
  a wider device. An incomplete interface cell raises a ValueError (the
  device is not extended automatically). Example:
  `examples/transport/plot_automatic_lead_attachment.py` (narrow leads at
  different heights on a wide cavity); the tutorial's transport section
  now uses `attach_lead`.

- **Berry-phase response beyond the Hall conductivity.** Four new
  `KSpace` methods. They share the Kubo pair sums of `hall_conductivity`,
  so they are finite at band crossings and take the same mesh, `plane`,
  `k_fixed`, `positions` and adaptive `refine` options:
  - `orbital_magnetization(e_fermi, temperature=0.)`: the modern theory
    (Thonhauser, Ceresoli, Vanderbilt and Resta 2005; Xiao, Shi and Niu
    2005). It is in units of e/h times energy, with the sign of
    `hall_conductivity`, so that dM/dmu = sigma_xy (Streda) in a gap.
  - `anomalous_nernst_conductivity(e_fermi, temperature)`: the
    entropy-weighted Berry curvature (Xiao et al. 2006), equal to the Mott
    integral of the T = 0 Hall conductivity.
  - `thermal_hall_conductivity(e_fermi, temperature)`: Qin, Niu and Shi
    (2011). It gives kappa/T = (pi^2/3) C on a Chern plateau.
  - `axion_angle(bands, param, values)`: theta of a 3D insulator along a
    gapped path of a value-function parameter, from the second Chern form
    (gauge invariant, no smooth gauge needed). A cycle changes theta by
    2 pi C_2.

  New examples: `magnetic_field/plot_orbital_magnetization.py` (with a
  real-space Streda check on a flake),
  `hall_effects/plot_anomalous_nernst_effect.py`,
  `hall_effects/plot_thermal_hall_effect.py` and
  `topology/plot_axion_angle.py`, each with a history entry.

- **Continuum discretization (k·p to tight-binding).** The new module
  `tbkit.continuum` turns a continuum Hamiltonian into a lattice model.
  `discretize(hamiltonian, a)` takes a sympy expression or matrix, or a
  string (with `sigma_0`, `sigma_x`, `sigma_y`, `sigma_z` and `kron`),
  polynomial in `k_x, k_y, k_z`, and returns a `KSpace` on a chain,
  square or cubic grid of spacing `a`. Each `k^n` is replaced by half-step
  finite differences (step `a` for even `n`, `2a` for odd `n`, as in
  Kwant's `kwant.continuum`), which is exact to O(a^2). Free symbols
  become value-function parameters (`get_ham(k, M=...)`, `set_params`),
  and `bridges.finite_system` gives the real-space `System`.
  `discretize_symbolic` returns the hopping matrices as sympy matrices in
  `a`. Only translation-invariant models (constant coefficients) are
  supported, and `a` must be at least sqrt(0.1) (the shortest `Lattice`
  vector). sympy is an optional dependency: `pip install tbkit[continuum]`.
  New example: `examples/models/plot_kp_theory_on_a_lattice.py` (the BHZ
  model: O(a^2) convergence, Chern number, edge states of a flake), with a
  history entry (Luttinger-Kohn 1955, Kane 1957).

- **Fat bands and spin textures.** `KSpace.band_weights(projector)` gives
  the weight of each band on an orbital, a list of orbitals, a sublattice
  tag or the expectation value of any Hermitian operator, at the k-points
  of the last `k_path` (or any `ks`). `plot_bands(weights=...)` colors the
  bands by it (`style='color'`, with a colorbar, diverging around zero for
  signed weights) or draws dots sized by it (`style='size'`). Within a
  group of degenerate bands, each band gets the group average, which does
  not depend on the eigenvectors returned (a Kramers pair has zero spin).
  `spin_operator(axis)`, `spin_texture(ks, band)` and
  `plot_spin_texture(band, energy)` (arrows along the constant-energy
  contour, colored by the out-of-plane spin) serve spinful models. New
  example: `examples/tight_binding/plot_projected_bands_and_spin_textures.py`.

- **Fermi surfaces.** `KSpace.fermi_surface(energy)` returns the
  constant-energy lines of a 2D model or surfaces of a 3D one, folded into
  the first Brillouin zone: marching triangles and tetrahedra on the
  linear interpolation of the bands, with no new dependency.
  `plot_fermi_surface` draws them with the zone. The Weyl semimetal example
  now draws its Fermi arcs this way. New example:
  `examples/tight_binding/plot_fermi_surfaces.py` (nesting, Dirac pockets
  of radius E/v_F, Lifshitz transitions).

- **Standard k-paths.** `high_symmetry_path(lat)` recognizes the Bravais
  lattice from `prim_vec` (any basis and orientation) and returns the
  high-symmetry points and their labels for `k_path` and `plot_bands`:
  1D, the five 2D lattices, and simple cubic, fcc, bcc, simple tetragonal
  and hexagonal in 3D (Setyawan-Curtarolo paths up to their first
  break). Other 3D lattices raise a ValueError.

- **Tetrahedron density of states.** `dos.tetrahedron_dos(energies)`
  integrates the linear interpolation of the bands exactly on a 1D, 2D or
  3D mesh (Blochl et al. 1994, without the curvature correction), and
  `KSpace.plot_dos(kernel='tetrahedron')` uses it. On the square lattice it
  is within 0.3% of the exact density of states on an 80 x 80 mesh, where
  a Gaussian is off by 6%. New example:
  `examples/tight_binding/plot_tetrahedron_method.py`, with a history entry
  (Jepsen-Andersen 1971, Lehmann-Taut 1972).

- **Plot helpers.** `KSpace.plot_berry_curvature` (the curvature density
  over the first Brillouin zone, with the Chern number),
  `plot_wannier_flow` (the Wilson-loop spectrum) and
  `plot_surface_spectral_function` (an ARPES-like map along a path, on a
  logarithmic scale). The Haldane and kagome examples use the first.

- **Scattering-matrix transport.** `transport.lead_modes` gives the exact
  propagating modes of a lead (momenta, velocities, unit-current wave
  functions) from the generalized eigenproblem of its transfer matrix,
  solved by QZ so that a singular inter-cell coupling is allowed. It
  needs no broadening `eta`. `Transport.smatrix(energy)` returns an
  `SMatrix` (`data`, `lead_info`, `submatrix`, `transmission`,
  `num_propagating`) from one sparse LU factorization of the device
  plus the lead boundary conditions (Groth et al. 2014, as in Kwant).
  `Transport.wave_function(energy, lead)` gives the scattering states
  and `Transport.ldos(energy)` the density of states they carry.
  `Transport` now stores the device sparse and builds the dense `ham`
  only when a Green's-function method needs it. A 20,000-site strip
  takes about 0.2 s per energy. New example:
  `examples/transport/plot_scattering_matrix.py`, with a history entry
  (Fisher-Lee 1981, Ando 1991).

- **Conservation laws in transport.** `Transport.add_lead(...,
  conservation_law=Q)` (and `lead_modes(..., conservation_law=Q)`) take a
  Hermitian Q that commutes with the lead's `h0` and `v`, and find the
  modes in each eigenspace of Q, numbered in increasing eigenvalue
  (`LeadModes.blocks`). `SMatrix.submatrix`, `transmission` and
  `num_propagating` accept `(lead, block)`. This gives Andreev reflection
  at an NS junction (tau_z in the normal lead) and spin-resolved
  transmission (sigma_z). The S-matrix of a BdG chain reproduces the BTK
  conductance within 0.01 e^2/h. New example:
  `examples/superconductivity/plot_andreev_reflection.py`, with a history
  entry (Andreev 1964, Blonder-Tinkham-Klapwijk 1982).

- **Finite temperature and thermoelectrics in transport.**
  `Transport.conductance(mu, temperature)` averages the transmission over
  the Fermi window (`-df/dE`, trapezoidal rule on `n_points` energies
  within 36 k_B T). `Transport.thermoelectric(mu, temperature)` returns the
  conductance, the thermopower and the electronic thermal conductance
  (Sivan-Imry moments L0, L1, L2). It is checked against the Mott formula
  and the Wiedemann-Franz law. `conductance_matrix` and
  `four_terminal_resistance` take `temperature` and `n_points` (default
  0, unchanged results). New example:
  `examples/transport/plot_thermoelectric_transport.py`, with a history
  entry (Sivan-Imry 1986).

- **Periodic boundaries in real space.** `System(lat, periodic=True)`
  wraps the n1 x n2 (x n3) cells of `get_lattice` into a torus, and
  `periodic=(True, False)` makes a cylinder. Distances and bond angles
  are those of the shortest image, so `set_hopping` by neighbour order,
  angle and tag also sets the bonds that wrap around. The spectrum of a
  torus equals the `KSpace` bands on the matching k-mesh (checked for
  graphene with three neighbour orders, Haldane, 3D cubic and spinful
  Kane-Mele with Rashba in `OrbitalSystem`). Vacancies (`remove_sites`
  after `get_lattice`), disorder and `set_hopping_manual` work as before.
  `set_peierls_phase` integrates along the short bond, which gives
  twisted boundary conditions for a uniform vector potential.
  `set_magnetic_field` and `get_local_chern_marker` refuse periodic
  systems, and `get_bott_index` (also on `OrbitalSystem`) gives the
  Chern number of a 2D torus. A neighbour order that reaches half-way
  around the torus is refused. `bridges.finite_system(..., periodic=True)`
  now returns a periodic System, and `kspace_from_system` reads the flag
  by default (`periodic=None`). `save_model` stores the flag; periodic
  Systems are written as archive version 2, everything else still as
  version 1. Plots leave out the bonds that wrap around. New example:
  `examples/tight_binding/plot_periodic_boundaries.py`.

- **More topological invariants.**
  - `KSpace.spin_chern_number` (Prodan 2009): the Chern numbers of the
    two sectors of the projected spin P s_z P. It stays quantized with
    Rashba coupling, and with time reversal broken, as long as the spin
    gap stays open. It is built on `KSpace.sector_chern_numbers`, which
    does the same for any Hermitian operator.
  - `KSpace.mirror_chern_number` on a mirror-invariant plane, for
    topological crystalline insulators. It takes a `mirror` operator with
    M^2 = +-1 and checks that it commutes with H(k) on the plane.
  - `KSpace.z2_indices_3d`: the four 3D indices (nu0; nu1 nu2 nu3) from the
    six time-reversal-invariant planes, with a consistency check on nu0.
  - `bdg.majorana_number` (Kitaev's sign Pf A(0) Pf A(pi) in the Majorana
    basis, and (-1)^C in 2D), with a Parlett-Reid `bdg.pfaffian`.
  - A new module, `tbkit.topology`. `bott_index` computes the Loring-Hastings
    Chern number of a finite sample on a torus (disorder, quasicrystals).
    `entanglement_spectrum` gives the correlation-matrix spectrum of a
    region of a finite sample (`KSpace.entanglement_spectrum` is the
    k-resolved version). `find_weyl_points` finds the Weyl points of a
    3D model by scanning the gap on a mesh and refining by Newton's
    method, and returns their chiralities, the Berry flux through a small
    sphere around each.
  - New examples: `topology/plot_spin_chern_number.py`,
    `topology/plot_mirror_chern_number.py`, `topology/plot_bott_index.py`
    and `topology/plot_entanglement_spectrum.py`. The Kitaev chain, 3D
    topological insulator (now identifying the weak phase (0;111)) and
    Weyl semimetal examples use the new tools.

- **Batched and threaded k-space diagonalization.** `KSpace` builds the
  Bloch matrices of a whole set of k-points with one Bloch sum and
  diagonalizes them with stacked NumPy solvers (in memory-bounded
  chunks), instead of one `scipy.linalg` call per k-point. This covers
  `get_bands`, `k_path`, `mesh_bands`, `get_fermi_level`, `plot_dos`,
  `berry_curvature`/`chern_number` and the Wilson loops (`berry_phase`,
  `wannier_centers`, `wannier_flow`, `z2_invariant`). Overlaps go through
  a batched Cholesky reduction. On a 16-orbital model with 40,000
  k-points, `mesh_bands` drops from 7.8 s to 0.8 s, `berry_curvature`
  from 2.2 s to 0.3 s and `wannier_flow` from 4.3 s to 0.7 s.
  `KSpace.set_workers(n)` spreads the chunks over `n` threads
  (`concurrent.futures`, no new dependency), a further 2-4x on a laptop.
  The energies agree with the previous solver to rounding; eigenvectors
  may differ by a phase, which leaves gauge-invariant results unchanged.
  Floquet models (`get_ham` overridden) are still built one k-point at a
  time, then diagonalized in batches. `tests/benchmark_kspace.py` times
  these paths. New example:
  `examples/large_scale/plot_batched_k_space.py`.

- **Parametrized Hamiltonians (value functions).** A hopping or onsite
  energy may be a callable instead of a number:
  `t(site_i, site_j, **params)` in `System.set_hopping` (and
  `change_hopping_square`/`_ellipse`) and `KSpace.set_hopping` (explicit
  and neighbour-order forms, spinful 2x2 values included), and
  `onsite(site, **params)` in `System.set_onsite`. The sites are
  structured arrays (fields `x`, `y`, (`z`), `tag`, `index`) holding
  every bond or site at once, so each function runs once per Hamiltonian.
  `System.get_ham(**params)` and `KSpace.get_ham(k, **params)` evaluate
  them, passing each function only the parameters its signature names.
  `KSpace.set_params(**params)` sets the values that every other `KSpace`
  method uses (bands, topology, `finite_ham`, `ribbon`, `bdg_kspace`, ...).
  On a `System`, modifiers applied after `set_hopping`
  (`set_peierls_phase`, `set_magnetic_field`, `set_hopping_dis`,
  `set_onsite_dis`) compose with the functions, and `set_hopping_def`,
  `set_onsite_def` or a later `set_hopping` on the same bonds replace
  them. Plain numbers work as before. `save_model`, `KSpace.set_overlap`
  and `magnetic_supercell` refuse value functions. New example:
  `examples/tight_binding/plot_parametrized_hamiltonians.py`.
- A `py.typed` marker (PEP 561) and the `Typing :: Typed` classifier, so
  type checkers use tbkit's type hints.
- CI: Python 3.14 in the test matrix, and a `test-minimum-versions` job
  that runs the suite on NumPy 1.24, SciPy 1.10 and matplotlib 3.7.
- `ROADMAP.md`: a Weyl-point finder with chiralities, finite temperature
  in the k-space Kubo formulas, interactions beyond on-site Hubbard mean
  field (k-space Hartree-Fock, extended interactions, Hartree-Poisson),
  and docstrings for the graphene classes.

### Changed

- **`Transport.transmission` uses the scattering matrix by default**
  (`eta=None`). It is exact up to the band edges of the leads: 1e-9
  below the band edge of a chain, an impurity's transmission is right to
  1e-6, where the Caroli formula with `eta = 1e-9` is off by 20%. Inside
  the bands the two agree to about 1e-8. Passing `eta` (for example
  `eta=1e-9`, the old default) gives the Caroli formula as before. The
  default also falls back to Caroli with `eta = 1e-9` for non-Hermitian
  leads and for `lead_in == lead_out`. The other `Transport` methods keep
  the Caroli formula and their `eta=1e-9` default.

## 0.4.2 -- 2026-09-27

### Added

- **Surface spectral functions of semi-infinite crystals.**
  `KSpace.surface_spectral_function(ks, energies, direction, side=1,
  eta=1e-2, bulk=False)` returns `A_s = -Im Tr G_00 / pi`
  of the outermost unit cell of a crystal that is semi-infinite along
  `prim_vec[direction]` (towards `+a_d` or `-a_d` with `side`) and periodic
  along the other primitive vectors. With `bulk=True`, it returns the same
  quantity for a cell deep in the bulk, i.e. the bulk bands projected onto
  the surface zone. Hoppings that reach several cells along the surface
  normal are grouped into principal layers. Spinful and non-reciprocal
  (`hermitian=False`) models work; overlaps raise a ValueError. The result
  depends only on the in-plane momentum. Tests: the semi-infinite chain
  (analytic surface and bulk functions, including E = 0 at eta = 1e-9, and
  the sum rule), agreement to 1e-10 with the outer cell of 120-200-cell
  ribbons and slabs (a Haldane-like model with a two-cell bond, on both
  edges and along both primitive vectors; a spinful 3D model along a2 and
  a3), the Hatano-Nelson chain against the Hermitian chain with
  t = sqrt(tR tL), and decoupled layers. Example:
  `topology/plot_3d_topological_insulator.py`: the strong index of a
  cubic 3D topological insulator across its phases, a single (001)
  surface Dirac cone of velocity 1 at Gamma-bar (at M-bar for 8 < M < 12),
  and an empty gap in the trivial phase. History entry: three-dimensional
  topological insulators (2007/2009).
- `ROADMAP.md`: the features still missing (scattering matrix and lead
  modes, automatic lead attachment, conservation laws, parametrized
  Hamiltonians, continuum discretization, Wannierization, performance,
  interoperability), compared with Kwant and PythTB.

### Changed

- `transport.surface_green` now runs on the same vectorized decimation as
  the surface spectral function (many energies at once). It still picks
  the best-conditioned grouping of 1-3 cells, now per energy, and it
  balances the couplings of non-reciprocal chains, which a scaling of
  cell n by r^n does not change, so the renormalized couplings no longer
  overflow. Its results are unchanged.

## 0.4.1 -- 2026-09-27

### Added

- **Hoppings by neighbour order in k-space.** `KSpace.set_hopping` and
  `KSpace.set_overlap` accept the selectors of `System.set_hopping`
  (`{'n', 't'}`, optionally `'ang'` and `'tag'`, in 1D, 2D and 3D, with
  spin): the bonds of the infinite lattice are found from `unit_cell` and
  `prim_vec` by the new `tbkit.neighbours` (`neighbour_shells`,
  `neighbour_bonds`, `neighbour_hoppings`), with the conventions of
  `System` (bond orientation, angles, tags); a negative angle addresses
  the reversed bonds (non-reciprocal models with `hermitian=False`). The
  explicit `{'i', 'j', 'R', 't'}` form is unchanged. Example:
  `models/plot_neighbour_hoppings.py` (third-nearest-neighbour graphene
  with overlaps, checked against closed-form energies at Gamma and K).
- **Bridges between System and KSpace.** New `tbkit.bridges`:
  `kspace_from_system` reads the Bloch model off a translation-invariant
  `System` (open, or a torus with `periodic=True`; Hermitian or
  non-reciprocal), `finite_model` returns the sparse Hamiltonian of a
  finite sample of a `KSpace` model with its site positions and tags (spin
  included), `finite_system` builds a ready-to-use `System` (open or
  torus) whose `sys.hop` follows the conventions of `System.set_hopping`,
  and `cell_orbitals` maps the sites of a finite lattice to unit-cell
  orbitals and cells. Tests prove the round trip: the spectrum of a System
  on an N1 x N2 (x N3) torus equals the KSpace bands on the same mesh.
  Example: `models/plot_pipeline_bridges.py` (the Haldane model, set up
  with the real-space selectors in both pipelines, on a 30 x 30 torus).
- **Saving and loading models.** New `tbkit.io`: `save_model` writes a
  `Lattice`, `System` or `KSpace` (onsite terms, hoppings, overlaps, spin,
  non-reciprocal flag, sites) to a versioned `.npz` archive (format
  `'tbkit-model'`, version 1, plain arrays, no pickle), and `load_model`
  reads it back; round-trip tests reproduce every Hamiltonian bit for bit.
  Example: `models/plot_save_load.py` (a spinful Kane-Mele model and a
  disordered flake, saved and reloaded).
- **Wannier90 import (maximally localized Wannier functions).**
  `tbkit.io.read_wannier90` turns `seedname_hr.dat` (with its degeneracy
  weights) into a `KSpace`, with the lattice vectors of `seedname.win`
  (Angstrom or bohr) or given ones, the orbital positions of
  `seedname_centres.xyz` (or given ones), tags, 2D layers (`dim=2`), a
  hopping cutoff, and non-Hermitian files; `read_hr`, `read_win_cell` and
  `read_centres` read the files. Tests use hand-written `_hr.dat` files
  with known bands (a cubic lattice with a hopping split over degenerate
  Wigner-Seitz vectors, graphene, a Hatano-Nelson chain). Example:
  `models/plot_maximally_localized_wannier_functions.py`, reading
  Wannier90-format graphene files shipped with it. History entry:
  maximally localized Wannier functions (1997/2008).
- `tbkit` exports `save_model`, `load_model` and `read_wannier90`.
- **Higher-order topology.** New `tbkit.higher_order`: `bbh_model` (the
  Benalcazar-Bernevig-Hughes quadrupole insulator), `wannier_bands`
  (Wannier bands and Wannier-sector states from the Wilson loop at every
  base point of a mesh diagonalized in one vectorized Bloch sum),
  `wannier_sector_polarization` (the nested Wilson loop; a ValueError when
  the sector has no Wannier gap), `quadrupole_moment`
  (`q_xy = 2 p_y^{nu_x-} p_x^{nu_y-}`), `flake_positions` and
  `corner_charges` (quadrant charges of a finite flake, `CornerCharges`).
  Tested against the BBH values (`q_xy = p = 1/2` for `|gamma| < |lambda|`,
  0 beyond), the exact spectrum of the dimerized limit, four zero modes
  whose weight in the `r x r` corner cells is `(1 - (gamma/lambda)^(2r))^2`,
  and corner charges `+-1/2`. Example:
  `higher_order/plot_quadrupole_insulator.py`; history entry: quantized
  electric multipole insulators (2017).
- **Supercells, band unfolding and moiré bilayers.** New `tbkit.moire`:
  `supercell` (any integer supercell matrix of a `KSpace`, spinful and
  with overlaps; a `SupercellKSpace`), `unfold` (Ku-Berlijn-Lee /
  Popescu-Zunger weights) and `spectral_function` (unfolded
  `A(k, omega)`, e.g. of a disordered supercell); `twisted_bilayer`
  (commensurate moiré cells of honeycomb or square layers, hoppings from
  any function of the bond vector, a `MoireKSpace`), `commensurate_angle`,
  `pz_hopping` (Moon-Koshino Slater-Koster form) and
  `magic_angle_parameter` (Bistritzer-MacDonald `w`, `alpha`, `v*/v`).
  Tested: pristine supercells unfold exactly onto the primitive bands, the
  coherence factors of a staggered chain, the sum rule, the commensurate
  angles (1.05 degrees at `m = 31`), `w ~ 110` meV and a first magic angle
  near 1.1 degrees, a tight-binding Dirac velocity within 1-1.5% of
  Bistritzer-MacDonald at 9.4 and 6.0 degrees, and central bands 15 times
  narrower at the magic `alpha`. The 1.05-degree cell (11908 orbitals) is
  too large for dense Bloch matrices, so the flat bands are shown at 6.0
  degrees with scaled interlayer hoppings (same `alpha`). Examples:
  `moire/plot_band_unfolding.py`, `moire/plot_magic_angle_twisted_bilayer.py`;
  history entries: band unfolding (2010), magic-angle twisted bilayer
  graphene (2011/2018).
- **Self-consistent interactions.** `meanfield.hubbard_mean_field_noncollinear`
  (spin-rotation invariant Hartree-Fock, `V_i = U(n_i - rho_i)`, spinful
  `(2N, 2N)` Hamiltonians accepted; `NonCollinearResult`), and
  `bdg.s_wave_gap` (the real-space BCS/BdG gap equation, uniform or
  site-dependent attraction, any temperature; `GapResult`). Tested: the
  collinear limit reproduces `hubbard_mean_field` (energy to 1e-8), spin
  rotation invariance, the 120-degree order of the half-filled triangular
  model with the Heisenberg-limit energies `-1.5` and `-4/3 t^2/U` per bond
  (120-degree and up-up-down); the clean-lattice gap equals the k-space BCS
  solution, `T_c` within 1% of the linearized gap equation, and
  `Delta(0)/T_c = 1.764` within 2%. Examples:
  `superconductivity/plot_bcs_gap_equation.py`,
  `correlations/plot_noncollinear_120_degree_order.py`; history entries:
  BCS theory (1957), frustration and 120-degree order (1973/1988).
  `hubbard_mean_field` and the existing BdG functions are unchanged.

- **Optical conductivity.** New `tbkit.optics`: `optical_conductivity`
  (the Kubo-Greenwood `sigma_xx`, `sigma_xy`, `sigma_yx`, `sigma_yy` of a
  2D `KSpace` at any photon energy, Fermi level, temperature and
  broadening `eta`, in `e^2/h`; interband, plus the intraband Drude term
  at `T > 0`; velocities from `KSpace._bloch_derivatives`), `joint_dos`
  and `cell_area`. Tested against graphene's universal
  `sigma_0 = e^2/(4 hbar)` (`pi/4 e^2/h` per spin, to 0.5%), the
  Dirac-cone joint density of states, Pauli blocking, the f-sum rule
  (interband in an insulator, with the Drude weight in a metal), and the
  DC limit `sigma_yx(0) = hall_conductivity` (TKNN sign). Example:
  `optics/plot_graphene_universal_absorption.py` (absorbance `pi alpha`).
  History entry: universal absorption of graphene (2008).
- **Nonlinear optical response.** `tbkit.optics.berry_curvature_dipole`
  (the Sodemann-Fu dipole `D_a`, a Fermi-surface integral over the thermal
  window, at any Fermi levels), `shift_current` (the Sipe-Shkrebtii
  `sigma^abc(0; omega, -omega)` of any 2D component, Gaussian broadening)
  and `generalized_derivative` (interband positions `r^b_nm` and their
  covariant derivatives `r^b_nm;a` as a sum over states, with the exact
  `d^2H/dk_a dk_b` from `KSpace._bloch_sum`). Tested against the analytic
  dipole of the tilted massive Dirac cone (within 1.5%), a gauge-invariant
  finite-difference shift vector, the Rice-Mele closed form of Fregoso,
  Morimoto and Moore (Phys. Rev. B 96, 075421 (2017)), and the `C3v` and
  inversion selection rules. Examples: `optics/plot_nonlinear_hall_berry_curvature_dipole.py`,
  `optics/plot_bulk_photovoltaic_shift_current.py`. History entries: the
  shift current (1981/2000) and the nonlinear Hall effect (2015/2019).
- **Richer transport.** New methods of `tbkit.transport.Transport`:
  `transmission_matrix` and `conductance_matrix` (Landauer-Buttiker, for
  any number of leads), `four_terminal_resistance` (source, drain and
  voltage probes), `bond_currents` and `local_currents` (the current
  injected by one lead, per unit energy), `transmission_eigenvalues`,
  `shot_noise` and `fano_factor`. New `tbkit.transport.RecursiveTransport`
  (the recursive Green's function: two-terminal transmission, eigenvalues
  and Fano factor of long quasi-1D devices from slice-sized inversions,
  sparse input, linear cost in the length) and `slices_from_positions`;
  `tbkit` exports `RecursiveTransport`. Tested against the dense
  `Transport` (to 1e-9), quantized Hall-bar plateaus `R_xy = h/(nu e^2)`
  with `R_xx = 0` (nu = 1, 2), current conservation, the ballistic Fano
  factor 0 and `F = 1 - T` for one channel. Examples:
  `transport/plot_hall_bar_edge_channels.py`,
  `transport/plot_shot_noise_fano_factor.py` (ballistic 0, tunnel 1,
  diffusive 1/3) and `transport/plot_recursive_green_function.py`
  (Thouless's 1D localization length, a 100 000-site wire). History
  entries: the recursive Green's function (1981), Buttiker's edge channels
  (1988) and shot noise (1989-1992).

### Removed

- The five pre-0.2 Jupyter notebooks (`examples_lattice`, `examples_system`,
  `examples_graphene`, `examples_propagation`, `logo`). They were never run
  by the tests or the gallery, used wildcard imports, the lowercase alias
  classes, silenced warnings and wrote figures to disk, and asserted
  nothing. Their content that no gallery example covered is now in three
  asserted gallery scripts: `tight_binding/plot_building_finite_lattices.py`
  (cuts, dangling sites, lattice arithmetic, `clean_coor`, rotations),
  `tight_binding/plot_defects_and_impurities.py` (a vacancy zero mode on the
  majority sublattice, an impurity bound state at `eps + 3t^2/eps`) and
  `dynamics/plot_wavepacket_interference.py` (Aharonov-Bohm caging on a
  hexagonal ring, a state trapped at a domain wall with the eigenstate
  return probability). The rest (strained flakes and pseudo-Landau levels,
  zigzag-triangle zero modes, non-Hermitian chains) was already covered by
  the strain, correlations and non-Hermitian examples. The logo image stays
  in `docs/source/_static`.

## 0.4.0 -- 2026-09-27

### Added

New physics, each with tests, a gallery example that asserts its claims, and
an entry in `docs/source/history.rst`:

- **Three dimensions.** `Lattice` accepts 3D positions and three primitive
  vectors (`get_lattice(n1, n2, n3)`, `slab`, `shift_z`, `change_sign_z`,
  `space_dim`); `System` finds 3D neighbours; `KSpace` takes
  three-component `'R'`, `chern_number(..., plane=, k_fixed=)` works on any
  plane of a 3D Brillouin zone, and `ribbon()` cuts slabs. Examples:
  `three_dimensions/plot_anderson_transition.py` (the 3D metal-insulator
  transition from level statistics) and
  `three_dimensions/plot_weyl_semimetal.py` (Weyl points and Fermi arcs).
- **Topology tools** on `KSpace`: `berry_phase` (Zak phase),
  `wannier_centers`, `wannier_flow`, `z2_invariant` (Soluyanov-Vanderbilt
  Wilson-loop flow), `parity_z2` (Fu-Kane), `orbital_positions`,
  `quantum_geometric_tensor`, `symmetry_error`, `tenfold_class`; the
  real-space `System.get_local_chern_marker` (Bianco-Resta); and
  `kspace.magnetic_supercell` for rational fluxes `p/q` (TKNN). Examples in
  `topology/`: `plot_zak_phase`, `plot_kane_mele_z2`, `plot_fu_kane_parity`,
  `plot_tknn_hofstadter`, `plot_quantum_geometry`, `plot_tenfold_way`,
  `plot_local_chern_marker`; and `magnetic_field/plot_peierls_substitution`.
- **Non-Hermitian bands.** `KSpace.set_hopping(..., hermitian=False)` for
  non-reciprocal hoppings, `is_hermitian`, `finite_ham` (open or periodic
  finite samples), `get_ham_beta`, `spectral_winding`, and `gbz` (the
  generalized Brillouin zone). Example: `non_hermitian/plot_skin_effect.py`.
- **Green's functions and occupations.** `System.get_green`, `get_ldos`,
  `get_fermi_level`, `get_occupations`, `get_charge_density`,
  `get_total_energy`, `KSpace.get_fermi_level`, and the new
  `tbkit.occupation` (`fermi_dirac`, `fermi_level`).
- **Transport.** New `tbkit.transport`: `surface_green` (Sancho-Rubio
  decimation), `lead_from_kspace`, and `Transport` (leads, self-energies,
  Green's function, Caroli/Landauer transmission). Example:
  `transport/plot_landauer_conductance.py` (quantized point-contact steps).
- **Large lattices.** `System` finds neighbours with a k-d tree above
  `System.dense_max` (5000) sites; `System.get_eig_sparse` (shift-invert);
  new `tbkit.kpm` (kernel polynomial method: `dos`, `ldos`, `conductivity`,
  `dos_from_levels`, Jackson and Lorentz kernels). Example:
  `large_scale/plot_kernel_polynomial_method.py`.
- **Several orbitals per site.** New `tbkit.slater_koster` (`sk_block`
  for s, p and d orbitals, `sk_kspace`, `orbital_angular_momentum`),
  overlap matrices (`KSpace.set_overlap`, generalized eigenproblems, Loewdin
  orthogonalization for the topology tools), and the new
  `tbkit.orbital.OrbitalSystem` for spinful multi-orbital real-space models
  (Zeeman, atomic and Kane-Mele spin-orbit, Rashba, Peierls phases,
  Slater-Koster hoppings). Example: `orbitals/plot_slater_koster.py`.
- **Interactions.** New `tbkit.meanfield.hubbard_mean_field` (collinear
  unrestricted Hartree-Fock). Examples:
  `correlations/plot_hubbard_edge_magnetism.py` and
  `correlations/plot_lieb_theorem.py`.
- **Superconductivity.** New `tbkit.bdg` (`bdg_ham`, `pairing_bonds`,
  `pairing_s_wave`, `bdg_kspace`, `particle_hole`). Example:
  `superconductivity/plot_kitaev_chain.py`.
- **Floquet.** New `tbkit.floquet` (`evolution_operator`, `quasienergies`,
  `effective_hamiltonian`, `harmonics`, `sambe_hamiltonian`, and
  `FloquetKSpace` for driven Bloch models); `KSpace.get_ham_peierls`.
  Example: `floquet/plot_floquet_chern_insulator.py`.
- **Anomalous Floquet phases.** `floquet.DrivenKSpace` (a driven Bloch
  model from any `H(k, t)`; `FloquetKSpace` is now its subclass),
  `floquet.step_drive` (piecewise-constant drives of `KSpace` models,
  ribbons, `System` flakes or matrices, evolved exactly as a product of
  step exponentials; `floquet.StepDrive` in real space),
  `DrivenKSpace.winding_number` (the Rudner-Lindner-Berg-Levin invariant,
  spectrally discretized, with its tolerance documented) and
  `DrivenKSpace.edge_state_count` (chiral states of a driven ribbon, per
  edge). `effective_hamiltonian`, `quasienergies` and `FloquetKSpace` take
  an `epsilon` branch cut; the default (`None`) computes exactly what it
  did before (pinned by a test). Example:
  `floquet/plot_anomalous_floquet_phases.py`.
- **Hall conductivities at any Fermi level.** `KSpace.hall_conductivity`:
  the intrinsic anomalous Hall conductivity from the Kubo formula (the
  finite-at-degeneracies form, with `dH/dk` built analytically from the
  hoppings), in a gap or in a band, at zero or finite temperature, in 2D
  (units `e^2/h`), on a plane of a 3D model, or as the full 3D Hall vector
  (`e^2/(h length)`); `positions=True` (bond vectors `R + tau_j - tau_i`,
  the physical velocity) or `False` (periodic gauge), which agree for full
  bands only; Loewdin orthogonalization with an overlap; optional adaptive
  mesh refinement (Wang, Yates, Souza and Vanderbilt 2006). In a gap it
  equals `chern_number` (TKNN's sign; the Ohm's-law `sigma_xy` is its
  negative, as stated in the docstring). `KSpace.spin_hall_conductivity`:
  the spin current `{s, v_x}/2`, in units of `e/2pi`. `KSpace.finite_velocity`
  (velocity operators from the bond vectors, valid on a torus) and
  `finite_ham(..., sparse=True)`. `tbkit.kpm.hall_conductivity`: the
  Kubo-Bastin Hall conductivity by the kernel polynomial method (Garcia,
  Covaci and Rappoport 2015), its antisymmetric (Hall) part, at any Fermi
  level and temperature. Examples: `hall_effects/plot_anomalous_hall_effect.py`,
  `hall_effects/plot_anomalous_hall_disorder.py`,
  `hall_effects/plot_intrinsic_spin_hall_effect.py`.
- **Exceptional points of 2D bands.** New `tbkit.exceptional`, for a 2D
  `KSpace` or any callable `H(p)` of a parameter plane:
  - `track_eigenvalues` follows the eigenvalues around a loop by
    continuation (adaptive steps, never sorting), and `vorticity` gives the
    eigenvalue vorticity of Shen, Zhen and Fu (+-1/2 at an EP, 0 at a DP).
  - `discriminant` computes `prod (E_m - E_n)^2` from the resultant of the
    characteristic polynomial, without eigenvalues, and
    `discriminant_winding` its winding (`W = -2 sum nu`).
  - `find_exceptional_points` returns an `ExceptionalPoints` result:
    plaquette windings refined by Newton's method, charges, Jordan-block
    orders from the Petermann factor, exceptional rings when the
    discriminant is real, and `total_charge` (zero by the doubling
    theorem).
  - `fermi_arcs`, `petermann_factors` and `circle`.
  - `encircle` returns an `Encircling` result: biorthogonal parallel
    transport, the state swap and the four-loop return at an EP, Berry
    phase pi at a DP.

  `KSpace.biorthogonal_berry_curvature` and `biorthogonal_chern_number`
  give the LR, RL, RR and LL Chern numbers of a band separated by a real or
  imaginary line gap. Examples: `topology/plot_diabolical_points.py`,
  `non_hermitian/plot_exceptional_points_fermi_arcs.py`,
  `non_hermitian/plot_exceptional_point_vorticity.py`,
  `non_hermitian/plot_exceptional_point_encircling.py` and
  `non_hermitian/plot_exceptional_points_chern_number.py`.
- `tight_binding/plot_isolation_of_graphene.py`, so the 2004 graphene entry
  of the history has an example of its own.
- `tbkit` exports `OrbitalSystem`, `Transport`, `FloquetKSpace`,
  `DrivenKSpace`, `StepDrive`, `step_drive`,
  `MeanFieldResult`, `hubbard_mean_field`, `ExceptionalPoints`,
  `Encircling` and `find_exceptional_points`; the API reference, tutorial,
  index and README cover the new modules.
- History entries: Landauer (1957/1988), Hubbard (1963), scaling theory of
  localization (1979), quantum metric (1980), Zak phase (1989), skin effect
  (1996/2018), tenfold way (1997), Kitaev chain (2001), kernel polynomial
  method (2006), Fu-Kane (2007), Floquet topological insulators
  (2009/2011), anomalous Floquet phases (2010-2013), anomalous Hall effect
  (1954-2004), intrinsic spin Hall effect (2003/2004), local Chern marker (2011), Weyl semimetals (2011/2015),
  diabolical points (1984), exceptional points in momentum space
  (2015-2018). The
  Peierls, Slater-Koster, TKNN and 2004 graphene entries now link examples
  of their own, so no example is shared between two entries.

### Fixed

Bugs that produced silently wrong numbers:

- `System.get_ham()` built a non-Hermitian Hamiltonian with half of its bonds
  missing whenever the sites were not sorted by `(y, x)`: after
  `Lattice.rotation()` (by 90 or -45 degrees, for example), `clean_coor()`, or
  `lat += other`. `set_hopping` took "`i < j`" to mean "bond angle in
  `[0, 180)`", which only sorted sites guarantee. Once the stored bonds had
  mixed-sign angles, `get_ham` treated them as a deliberate non-Hermitian
  upper + lower fill and skipped the Hermitian conjugate. A 3x3 honeycomb flake
  rotated by 90 degrees got 21 nonzero entries instead of 42. Bonds are now
  oriented by their angle (new private `System.get_bonds`), and the
  "replace a previous hopping" masks test the angle sign instead of `i < j`.
  Sorted lattices, including every lattice straight from `get_lattice`, get the
  same bonds, in the same order, as before.
- `GrapheneSystem.set_hop_linear_strain()` had the same site-order dependence.
  It also oriented each bond "outwards" by matching the angles 30 and 150
  degrees, so a rotated flake got a non-Hermitian Hamiltonian with the wrong
  strain pattern. Bonds are now oriented from their `'b'` site to their `'a'`
  site, which is what the angle matching did for an unrotated flake. A circular
  flake rotated by 120 degrees now has exactly the spectrum of the unrotated one.
- `KSpace.berry_curvature()` / `chern_number()` flipped sign for a left-handed
  `prim_vec` (with `a1 x a2 < 0`), because the plaquette loop then runs
  clockwise. The same Haldane model gave `C = +1` or `C = -1` depending only on
  the order of its two primitive vectors. The flux is now multiplied by the
  orientation of `prim_vec`.
- The Haldane gallery example, and the Kane-Mele term in the edge-state
  example and in the tutorial, put the complex second-neighbour hopping on
  the vectors `a1, a2, a1 - a2`. That set is not related by 120-degree
  rotations, so it breaks the lattice's C3 symmetry and opens a gap at K and
  K' three times smaller than the model's: `2*sqrt(3)*t2` instead of Haldane's
  `6*sqrt(3)*t2`. The example then "pinned down numerically" a critical mass of
  `sqrt(3)*t2*|sin(phi)|` in place of Haldane's `3*sqrt(3)*t2*|sin(phi)|`. The
  examples now use `a2, -a1, a1 - a2`, and the Haldane example asserts the gaps
  `2|M +- 3 sqrt(3) t2|` at K and K'.
- `KSpace.set_onsite()` accepted complex onsite energies (and non-Hermitian 2x2
  blocks), but `get_bands` diagonalized with `eigvalsh`, which silently dropped
  the imaginary part: a chain with onsite `1j` gave `E(k=0) = 2` instead of
  `2 + 1j`. A non-Hermitian `H(k)` now goes to the general eigensolver:
  `get_bands` returns complex energies sorted by real part, `berry_curvature`
  uses the right eigenvectors, and `plot_bands` plots the real part. Hermitian
  models still get real energies from `eigh` (new `KSpace.is_hermitian()`).
- `System.set_hopping()` with both `'ang'` and `'tag'` selected bonds within
  1 degree, but sized the result with the `1e-3` degree tolerance, so it crashed
  when two bonds of the same order were less than a degree apart. Both now
  use `ATOL`.
- `System.set_hopping_def()` silently ignored a key given as `(j, i)` when
  `sys.hop` stores the bond as `(i, j)`, which is always the case for a
  Hermitian model built by `set_hopping`. It now sets `H_ji = val` (that is,
  `t_ij = conj(val)`). A pair that is not a hopping at all is still ignored.
- `Propagation.get_pumping()` with `steps < len(hams) + 1` gave every stage zero
  steps, and its last loop overwrote the initial state `prop[:, 0]` with an
  uninitialized column (`nan` with `norm=True`). The initial state is now kept,
  and the state evolves under `hams[-1]`. With enough steps the result is
  unchanged.
- `Propagation.get_animation_nb(prop_type='imag')` animated the real part. It
  also scaled the colormap by the last frame only, so earlier frames saturated.
- `Propagation.get_animation()` took its axis limits from the first and last
  site. Those are the extreme `y` of a `(y, x)`-sorted lattice, not the extreme
  `x`, so sites of a hexagonal flake fell outside the frame.
- `Plot.spectrum()` / `spectrum_complex()` defaulted to the y-range
  `[-max(E), max(E)]`. An all-negative spectrum got an inverted range with
  every point off screen. The range now spans `[min, max]`.
- `System.get_intensity_en()` compared complex energies with the limits instead
  of their real part (the same fix 0.3.0 made in `Plot`).

Broken on correct usage:

- `error_handling.hop_sites` compared `max(i)` with `max(i)`, never checking
  `j`, and tested `sites < max` instead of `sites <= max`. After
  `remove_sites`, stale hoppings reached scipy's `index 8 exceeds matrix
  dimension 8` instead of the intended message, which also named a method that
  does not exist (`clean_hopping`, not `clear_hopping`).
- `KSpace.plot_dos()` (through `mesh_bands`) overwrote the band structure that
  `k_path` had stored, so a later `plot_bands()` crashed on mismatched shapes.
  `get_bands()` never set the distances that `plot_bands()` plots against,
  despite `plot_bands` documenting it as a valid source. `mesh_bands` no longer
  touches the stored bands, and `get_bands` stores the cumulative k-distance.
- `Plot.butterfly()` read `sys.betas` instead of its own `betas` argument, so it
  failed for anything but a `GrapheneSystem` that had run `get_butterfly`. Its
  default title was also overwritten by the empty `title=''`.
- `Plot.intensity_area()` ignored `figsize`, and `Plot.lattice(plt_hop=True)`
  drew each bond with linewidth `c*Re(t)`, which is negative for negative
  hoppings. It is now `c*|t|`.
- `error_handling.hop_n1` tested `len(mask) == 0` (always the number of
  hoppings) instead of whether any hopping has `n == 1`.
- A four-key hopping dictionary needed only one of `'ang'`/`'tag'` to pass
  validation, then crashed with a bare `KeyError`.

### Changed

- `KSpace.berry_curvature()` / `chern_number()` on a non-Hermitian model now
  raise a ValueError when the chosen bands, ordered by Re E, are not
  separated from the others by a real line gap. That covers an imaginary
  line gap, and exceptional points or overlapping real parts, which the new
  checks `line_gap` and `band_continuity` detect on the mesh. Before, the
  labels jumped between bands and the result was a meaningless number:
  - `i*H` of the Qi-Wu-Zhang model (C = 1) gave -3, -7 or 5 depending on
    `nk`.
  - QWZ plus `2.5i*sigma_z` gave 1, while the bands isolated by its
    imaginary line gap have C = 0.

  `biorthogonal_chern_number(..., gap='imaginary')` handles these.
  Line-gapped non-Hermitian models, such as the Haldane model with gain or
  loss, and every Hermitian model give bit-for-bit the same curvature as
  before; this was checked against the previous implementation.
- `System.set_hopping_manual()` now refuses the inputs that used to build a
  malformed `hop` array and fail later (out-of-range or non-integer indices,
  non-numeric values). Everything that worked before still does: NumPy
  integer indices and NumPy values, `(i, i)` keys, a non-`bool` `upper_part`.
  `error_handling.set_hopping_def` accepts NumPy integers and numbers too.
  `KSpace.get_bands()` checks that `ks` has shape `(nk, dim)`.
- No existing call breaks: the unmodified 0.3.0 test suite passes against this
  version, except the two tests asserting that 3-tuple positions and
  primitive vectors are rejected -- they are now valid 3D input.
- Beyond `System.dense_max` sites, `get_distances` uses a k-d tree instead
  of the dense distance matrix; smaller lattices take the unchanged path.
- `Plot.spectrum_hist()` returns its figure, like the other plotting methods.
- `KSpace` spin blocks accept NumPy scalars (`np.ndim(t) == 0`), not only
  Python numbers.
- Documentation fixes:
  - `set_peierls_phase`'s Landau-gauge example called `2*pi*alpha` "B"
    while claiming the same field as `set_magnetic_field(alpha=B)`.
  - The strain formulas wrote `B_s = beta/2` and `sqrt(beta n)`. The gallery
    uses `beta = -0.05`, so these are now `|beta|`.
  - The tutorial claimed a real-space cross-check of the Kane-Mele edge states
    that the example never performs.
  - The negative-angle range in `print_distances` was mislabelled.
  - `ellipse_in`/`ellipse_out` used radii `a`, `b` for parameters named
    `rx`, `ry`.
  - Assorted wrong defaults and missing parameters, plus typos ("plackets",
    "stength", "conjugaison", "Fist").
  - `Propagation` now states the Crank-Nicolson step it implements.
- The test suite is back to 100% line coverage (`Plot.plt_hopping` without an
  `ax` was untested).

## 0.3.0 -- 2026-09-23

### Fixed

Bugs that produced silently wrong numbers:

- `System.set_hopping_def()` assigned a scalar to `hop['ang']` and
  `hop['tag']` without a mask, so setting one hopping's value flattened
  *every* bond's angle and tag onto a single value. `get_coor_hop()` then
  collapsed a square lattice onto a line. It also read `vec_hop`, which
  `set_hopping_manual()` never fills.
- `System.set_hopping()`'s tag branch relied on `self.hop['n'] == dic['n'] &
  (...)`, but `&` binds tighter than `==`. The mask that clears previously-set
  hoppings therefore misfired for every hopping order except `n == 1`:
  re-setting an `n >= 2` hopping appended a duplicate instead of replacing it,
  and `get_ham()` summed the two (t = 1 then t = 9 gave 10).
- `Lattice.rotation()` converted degrees with `PI/360` instead of `PI/180`,
  halving every rotation, and re-applied the rotation once per unit-cell site,
  each about a different centre -- so a kagome lattice asked for 90 degrees was
  turned by 135 and translated. It now rotates once, about the origin.
- `KSpace` dropped the y-component of a 1D primitive vector, in both
  `get_ham()` and `mesh_grid()`. A chain not aligned with x got a
  k-independent (flat) Hamiltonian, and a honeycomb ribbon cut with
  `direction=0` sampled only 25% of the Brillouin zone. In 1D, `k` is now the
  crystal momentum along the primitive vector (identical to `k_x` for an
  x-aligned chain, so x-aligned models are unaffected).
- `Propagation`'s `norm=True` divided by `sum|psi|` (the L1 norm), leaving
  `sum|psi|^2` far from 1 -- the Crank-Nicolson step is a Cayley transform and
  already unitary, so the flag only did damage. It now uses the L2 norm.
- `System.get_eig(eigenvec=True, left=False)` left the left eigenvectors from
  an earlier `left=True` call in place and applied a second sort permutation to
  them; `get_petermann()` then silently returned `inf`. `ln` is now cleared on
  every call.
- `System.change_hopping_square()` / `change_hopping_ellipse()` matched the
  `'ang'` key with exact float equality. Angles come from `arctan2`
  (29.999999999999996, ...), so on a honeycomb lattice these silently changed
  no hoppings at all. They now use `np.isclose(..., atol=ATOL)`, as the rest of
  the package does.
- `GrapheneSystem.get_beta_lims()` derived the strain limits from one
  sublattice's extreme y coordinate and ignored the x-dependence entirely, so
  the range it returned did not keep the hoppings positive (for an uncentred
  flake the second endpoint was off by more than an order of magnitude). It now
  computes the bound from every bond's actual strain projection and returns
  `[beta_min, beta_max]` ascending.
- `GrapheneSystem.get_butterfly()` accepted a hopping `t` but hard-coded
  `t = 1` in the sweep.
- `System.get_petermann()` returned the wrong Petermann factor for some
  eigenstates. `scipy.linalg.eig` normalizes the left and right
  eigenvectors but does not fix their *relative phase*, so the overlap
  `<L|R>` carries an arbitrary phase; taking its real part instead of
  its modulus made `K_n` gauge-dependent, and it came out as `K_n^2`
  for modes whose overlap happened to pick up a phase. For the
  PT-symmetric dimer, where `K = 1/(1-g^2/t^2)` is known exactly, one
  of the two modes was wrong at every `g > 0`.
- `System.get_eig(eigenvec=True, left=True)` unpacked `scipy.linalg.eig`'s
  `(w, vl, vr)` as `(en, rn, ln)`, so `rn` held the *left* eigenvectors and
  `ln` the right ones. `get_petermann()` was unaffected (`|<L|R>|` is
  symmetric under the swap), but `rn`, `intensity`, `pola` and `ipr`
  described the wrong state. Only non-reciprocal models show it: for a
  complex *symmetric* Hamiltonian (a PT-symmetric gain/loss chain) the left
  eigenvectors are the conjugates of the right ones, so `|rn|^2` is the same
  either way -- but for a Hatano-Nelson chain the skin mode came out
  localized at the wrong end.
- `System.get_ipr()`'s docstring wrote the inverse participation ratio
  as `|sum_i psi_i|^4` instead of `sum_i |psi_i|^4`. The code was
  already correct.

Broken on correct usage:

- `Plot.petermann()` guarded on `sys.ipr` rather than `sys.petermann`, raising
  `AttributeError` even after a correct `get_eig(left=True)` +
  `get_petermann()`. `System.__init__` now also initializes `ipr`, so its guard
  gives a clean `RuntimeError` instead of `AttributeError`.
- `Plot.spectrum()`'s keyword was spelled `peterman`; its docstring documented
  `petermann`. Renamed to `petermann` (**breaking**: pass `petermann=True`).
- `Save` built its path by string concatenation, so
  `Save(dir_name='run', dir_main='out')` created `outrun/` instead of
  `out/run/`. It now uses `os.path.join`, and the default `dir_main` is `figs`
  rather than `figs/`.

### Changed

- `Plot.lattice()` and `Plot.lattice_hop()` accept an `ax` argument, drawing
  onto a caller-supplied axis instead of always creating a figure of their own,
  so several lattices can be placed side by side in one figure. `Plot`'s
  lattice drawing now goes through that axis explicitly rather than through
  pyplot's current-figure state; passing no `ax` behaves exactly as before.
- `KSpace.set_onsite()` now accepts a 2x2 matrix when `spin=True`, so
  spin-off-diagonal onsite terms (an in-plane Zeeman field, an onsite Rashba
  term) can be expressed. Previously `set_hopping` refused `i == j` with
  `R == 0` and pointed at `set_onsite`, which only took a number or an
  `(E_up, E_down)` pair -- leaving no way to build such a term.
- `error_handling.ellipse` removed: it was never called, and named its
  parameters `a`/`b` while the methods it claimed to check use `rx`/`ry`.
- `GrapheneSystem.get_beta_lims()` no longer prints to stdout.
- Clearer error messages: `prim_vec` validation no longer reports the loop
  variable name (`coor`) or splits a sentence across two messages ("...must be
  a list.\nof length 1 ... fro 2D lattices"); the hopping-order message now
  substitutes the actual maximum instead of the literal `nmax"`; assorted typos
  ("emptynumpy", double spaces, missing full stops).
- Documentation fixes: `set_peierls_phase`'s Landau-gauge example integrated
  along the wrong coordinate, making it a pure gauge (zero field); the
  `set_hopping` and `set_onsite_def` examples were not valid Python (`t: 1.`
  instead of `'t': 1.`, missing braces); `System.set_onsite` documented a
  parameter that does not exist; `get_propagation`'s and `spectrum_hist`'s
  documented defaults contradicted their signatures; plus assorted copy-paste
  leftovers (`shift_y` "shift the x coordinates", `Lattice.plot` "in hopping
  space", a `:param list_hop:` on `ellipse_in`/`ellipse_out`, `find_ellipse`'s
  `y0` described as the x centre, `get_intensity_pola_min` returning the "max"
  state).

- `Plot`'s `lims` filters compared the raw (complex) eigenenergies against the
  limits, while plotting `en.real`. NumPy orders complex values
  lexicographically, so the filter disagreed with the plotted axis at ties, and
  `spectrum_hist` handed the complex array straight to `plt.hist`, which cast
  it away with a `ComplexWarning`. All six `lims` comparisons, and the
  histogram data, now use `.real`.

### Added (docs)

- The narrative pages and the gallery now *show* the lattice they are about.
  `tutorial.rst` and `history.rst` grew fourteen figures, rendered at build
  time by matplotlib's `.. plot::` directive from the docs-only helpers in
  `docs/source/lattice_figures.py`: each draws the unit cell (solid, labelled
  by tag), the primitive vectors, and a patch of the lattice they generate, so
  the repeating motif is visible rather than only described. Thirteen gallery
  examples gained a corresponding cell, built with the package's own
  `Plot.lattice(plt_hop=True)` so the scripts stay self-contained and the bond
  widths show the hopping amplitudes (the SSH and Rice-Mele dimerizations, for
  instance, are now visible rather than asserted).
- `examples/topology/plot_ssh_model.py` gained a section on the localized
  state that lives *inside* the chain: with strong bonds terminating both
  edges (so neither end is topological) and a defect where two weak bonds
  meet, the odd site count leaves one unpaired sublattice site and chiral
  symmetry pins a single exact zero mode to the defect, decaying by
  -weak/strong per dimer on either side.
- The 1D-chain figures in the Bloch-oscillation and Anderson-localization
  examples drew all 161 / 200 sites at `set_aspect('equal')`, so the markers
  merged into a featureless solid bar. They now draw a 16-site stretch, with
  the onsite energies (the linear tilt, the disorder realization) plotted
  underneath -- since in both examples the geometry is what stays fixed and
  the onsite term is what the physics lives in.
- `examples/tight_binding/plot_square_lattice_bands.py` -- the square
  lattice as the smallest complete illustration of Bloch's theorem: a
  one-orbital cell whose whole band structure is
  `E(k) = -2t(cos kx a + cos ky a)`, checked against the Bloch sum at 200
  random k-points, plotted along Gamma-X-M-Gamma and over the Brillouin
  zone (the nested E=0 Fermi surface), with the van Hove singularity in its
  density of states. The minigallery under "1928 -- Bloch's Theorem and
  Band Theory" pointed at the graphene example; it now points here, matching
  the square lattice that section already draws.
- Ribbons are drawn as level strips. `ribbon()` stacks its rows along the
  primitive vector that, for a honeycomb lattice, has a component along the
  periodic direction too, so tiling its unit cell as-is draws a slanted
  parallelogram. Sliding each site back by whole multiples of **a**\ :sub:`1`
  -- the same site of the same cell, relabelled by a different **R** -- gives
  the strip with two open zigzag edges that one actually pictures.

### Added (tests)

- `tests/test_regressions.py`, pinning each of the above bugs.
- The test suite is now warning-free, and `filterwarnings = ["error"]` in
  `pyproject.toml` keeps it that way. Two test-side sources were fixed rather
  than silenced: `show()` is now patched out (there is nothing to show under
  the Agg backend), and animations are drawn before being dropped, which also
  runs `get_animation`'s per-frame callback for the first time.

### Added
- `examples/strain/plot_pseudo_magnetic_field.py` -- linear triaxial
  strain as a pseudo-magnetic field, verified against graphene's
  relativistic Landau ladder and against a real field of the same
  strength.
- `examples/non_hermitian/plot_pt_symmetry.py` -- PT symmetry breaking,
  the exceptional point of a gain/loss dimer, the Petermann factor, and
  the selective amplification of an SSH edge mode.
- Two new entries in `docs/source/history.rst` (strain as a gauge
  field, 2010; PT symmetry and exceptional points, 1998/2015).


## 0.2.1

First release published to PyPI (`pip install tbkit`).

### Fixed
- README's logo image used a path relative to the repository
  (`docs/source/_static/image/tbkit_logo.png`), which GitHub resolves
  against the repo automatically but PyPI does not -- PyPI renders the
  README standalone, so the logo was broken on the PyPI project page.
  Switched to an absolute `raw.githubusercontent.com` URL, which
  renders correctly on both.

### Added
- PyPI links: an icon in the docs navbar next to GitHub, and a link
  from the docs home page and the README.
- A test coverage badge/link in the README, pointing at an HTML
  coverage report (100% line coverage) published alongside the docs.

## 0.2.0

**tbkit** now runs on current Python/NumPy/SciPy, and gained a new
reciprocal-space band-structure feature.

### Fixed
- The package could not be imported at all on Python >= 3.12
  (`tbkit/__init__.py` imported the removed `distutils` module and ran
  `distutils.core.setup()` as an import side effect).
- `System.get_eig()` and `System.get_petermann()` crashed on current SciPy
  (`sparse_matrix.H` was removed; replaced with `.conj().T`).
- `numpy.core.defchararray` (deprecated, later removed) replaced with the
  public `numpy.char`.
- `Save`: `dir_main` was assigned the wrong argument, the `dir_name` method
  was shadowed by its own return value, and the `params={}` mutable default
  argument was shared across instances.
- `error_handling.ani()` checked the wrong variable (`fig` instead of `ani`),
  so it never actually validated anything.
- `error_handling.angle()` had inverted boolean logic and the wrong sign
  convention, so it silently accepted invalid angles for `upper_part=False`
  and used the wrong tolerance (machine epsilon instead of the package's
  `ATOL=1e-3`).
- `System.get_intensity_pola_max/min()` crashed on current NumPy (`float()`
  on a 1-element array is no longer implicit).
- Assorted invalid `\x` escape sequences in docstrings (`SyntaxWarning`,
  soon to be `SyntaxError`).
- Inverted "upper part"/"lower part" wording in `System.set_hopping()`'s
  docstring.
- `tests/test_system.py` called `set_hopping(..., low=True)`, a parameter
  that no longer existed (renamed to `upper_part` at some point without
  updating the tests) — these tests were not actually exercising that code
  path.
- `tests/test_system.py::test_get_intensity_pola_min` called
  `get_intensity_pola_max` throughout (copy-paste bug) and so never actually
  exercised `get_intensity_pola_min`.
- `error_handling.py` had two functions (`empty_coor`, `empty_coor_hop`) each
  defined twice; the first definition of each was permanently unreachable
  (silently shadowed by the second). Removed the dead pair.
- `error_handling.prim_vec()` had an unreachable branch
  (`if 1 > len(prim_vec) > 2`, impossible given the preceding length check).
  Removed.
- `error_handling.set_hopping()`'s 3-key-dict branch checked
  `not ('tag' not in dic or 'ang' not in dic)`, which requires both `'tag'`
  and `'ang'` to be present simultaneously — impossible in a 3-key dict, so
  the branch could never fire and a bogus third key was silently accepted.
  Fixed to mirror the (correct) 4-key branch: reject when neither key is
  present.
- `System.get_coor_hop()` crashed (or silently produced wrong coordinates)
  for any lattice needing more than one BFS step: `i_visit = explored[0]`
  returned a 1-element array instead of a scalar index. Fixed to
  `explored[0, 0]`.
- `Plot.polarization/ipr/petermann()` crashed on current Matplotlib
  (`Tick.label` was removed in favor of `Tick.label1`).
- `fig.set_tight_layout(True)` (pending-deprecated) replaced with
  `fig.set_layout_engine('tight')` throughout `plot.py` and `kspace.py`.
- `docs/conf.py` referenced `sphinx.ext.pngmath`, removed from Sphinx years
  ago; replaced with `sphinx.ext.mathjax`. `docs/graphene.rst` was an orphaned
  file duplicating content already generated from `tbkit.rst`'s
  `tbkit.graphene` automodule; removed. Several docstrings
  (`System.set_hopping`, `System.set_onsite_dis`, `error_handling.set_onsite`,
  `error_handling.angle`) had reST formatting bugs (missing blank lines,
  unspaced emphasis markup) that produced docutils parse errors; fixed. The
  docs now build with zero warnings.
- All five notebooks in `examples/` updated for the 0.2 API (`'a'` instead of
  `b'a'`, `'U1'`/`'U2'` instead of `'S1'`/`'S2'` in any hand-built structured
  arrays) and re-executed end to end to confirm they run cleanly on the
  current package.
- `tbkit.dos.density_of_states` cast complex energies to `float64` before
  taking their real part, triggering a spurious `ComplexWarning`; fixed the
  cast order.

### Added
- `KSpace.berry_curvature` and `KSpace.chern_number`: Berry curvature and
  Chern number of a group of bands, by the gauge-invariant
  Fukui-Hatsugai-Suzuki lattice method. Verified against the Haldane model's
  topological phase transition (Chern number 1 -> 0 as the sublattice mass
  crosses the analytic critical value) and against the sum rule that the
  Chern numbers of all bands together must vanish. See
  [`examples/topology/plot_haldane_topology.py`](examples/topology/plot_haldane_topology.py).
- `KSpace(lat, spin=True)`: an optional spin-1/2 degree of freedom on every
  site, with `set_onsite`/`set_hopping` accepting 2x2 (Pauli) matrices in
  addition to plain numbers, for spin-orbit coupling and Zeeman terms. New
  `PAULI` dict of Pauli matrices. Verified that a spinful Kane-Mele model
  matches two decoupled spinless models with opposite next-nearest-neighbor
  chirality exactly, at every k-point tested, and that Rashba coupling
  splits bands away from (but not at) time-reversal-invariant momenta, as
  required by Kramers' theorem.
- `tbkit.kspace.ribbon`: cut a ribbon (periodic in one direction, finite in
  the other) out of any periodic model, to see edge states. Verified
  against a large real-space flake (`System`), and reproduces the zigzag
  graphene ribbon's zero-energy edge flat band and the Kane-Mele ribbon's
  helical edge states crossing the bulk gap. See
  [`examples/topology/plot_edge_states.py`](examples/topology/plot_edge_states.py).
- `tbkit.dos.density_of_states`, `Plot.dos`, `KSpace.mesh_bands`/`.plot_dos`:
  Gaussian/Lorentzian-broadened density of states, from a real-space
  spectrum or a Brillouin-zone mesh. Verified that the broadened DOS
  integrates back to the exact number of input levels.
- `tbkit.lattices`: ready-made `chain`, `square`, `triangular`, `honeycomb`,
  `kagome`, and `lieb` lattices. The kagome and Lieb hopping patterns are
  verified against their famous exactly-flat bands (at E=-2t and E=0
  respectively).
- `System.set_peierls_phase` and `System.set_magnetic_field`: apply an
  orbital magnetic field to the existing hoppings via the Peierls
  substitution (the latter is a symmetric-gauge convenience wrapper around
  the former for a uniform field). See
  [`examples/magnetic_field/plot_magnetic_field.py`](examples/magnetic_field/plot_magnetic_field.py) for an
  Aharonov-Bohm ring example, verified against the analytic zero-field
  spectrum and the flux periodicity of the textbook result.
- `tbkit.kspace`: build the Bloch Hamiltonian `H(k)` of a periodic lattice
  from a small set of intra-unit-cell hoppings (`KSpace.set_hopping`,
  `.set_onsite`), diagonalize it at a single k-point or over a k-path
  through high-symmetry points (`.get_bands`, `.k_path`), and plot the
  resulting band structure (`.plot_bands`). Includes a
  `reciprocal_vectors()` helper.
- `pyproject.toml`, replacing the old `distutils`-based `setup.py`.
- `LICENSE` (BSD-3-Clause, matching the license named in the old README).
- `.gitignore`, and removal of previously committed build artifacts
  (`build/`, `dist/`, `*.egg-info`, `*.pyc`, `docs/_build`,
  `.ipynb_checkpoints`).
- GitHub Actions CI running the test suite on Python 3.10-3.13.
- `examples/tight_binding/plot_graphene_bands.py`, a from-scratch example covering both the
  real-space flake workflow and the new k-space band-structure workflow.
- Full unit test suite (100% line coverage of the `tbkit` package):
  `tests/test_error_handling.py`, `tests/test_kspace.py`,
  `tests/test_graphene.py`, `tests/test_plot.py`, `tests/test_save.py`, and
  a rewritten `tests/test_propagation.py` (previously had no tests at all).
- `docs/source/tutorial.rst`: a narrative walkthrough (lattice -> real-space system
  -> reciprocal space -> disorder/strain/field -> spin-orbit -> topology ->
  edge states -> DOS), linked from the docs home page, complementing the
  auto-generated API reference. Every code snippet in it is exercised
  end-to-end (not just eyeballed) before being included.
- Type hints on every public function/method signature across the package
  (`from __future__ import annotations` + `numpy.typing`), except
  `error_handling.py`'s ~90 small validators, which intentionally accept
  values of any type to check them and so gain little from hinting.
- `docs/source/history.rst`: a chronology of Tight-Binding breakthroughs (Bloch's
  theorem 1928 through the Kane-Mele model 2005-2007), each entry linked to
  the corresponding `tbkit` functionality, real references, and a
  numerically-verified example. Backed by four new example scripts:
  `examples/topology/plot_ssh_model.py` (bulk gap = 2|v-w|, edge states present only for
  w>v and exponentially localized), `examples/disorder/plot_anderson_localization.py`
  (IPR vs. disorder strength), `examples/magnetic_field/plot_hofstadter_butterfly.py` (checked
  against the exact, flux-independent Gershgorin bound, particle-hole
  symmetry, and flux periodicity), and `examples/flat_bands/plot_flat_bands.py` (kagome and
  Lieb bandwidths below 1e-8t).
- Three more `docs/source/history.rst` entries: Wallace's 1947 tight-binding
  prediction of graphene's linear (Dirac) dispersion, decades before its
  isolation (verified in `examples/tight_binding/plot_graphene_bands.py` to within 2% for
  |q|<=0.05 from the Dirac point); Bloch oscillations and the Wannier-Stark
  ladder (`examples/dynamics/plot_bloch_oscillations.py`, new: exact ladder spacing,
  localization strengthening monotonically with tilt, and a wavepacket's
  oscillation amplitude matching the semiclassical 4t/F to within 0.3%);
  and the 1983 Thouless quantum pump / Rice-Mele model
  (`examples/topology/plot_thouless_pump.py`, new: built as a genuine 2D `KSpace` Bloch
  Hamiltonian with the pump parameter as a synthetic second momentum,
  verifying both a quantized Chern number and an independently computed
  polarization (Zak phase) winding of exactly 1 per cycle).
- `sphinx.ext.intersphinx`, configured for python/numpy/scipy/matplotlib, so
  the type hints added above resolve to their official docs instead of
  dangling; caught and fixed a real docstring bug in the process
  (`error_handling.hop_n1` documented a nonexistent `RunTimeError`, when
  the function actually raises `ValueError`).
- Docs now use `pydata_sphinx_theme` (light mode), the same theme as the
  sibling physicskit/mathematicskit/chemistrykit projects, with a navbar
  logo (`docs/source/_static/image/tbkit_logo.png`).
- Every `docs/source/history.rst` breakthrough entry and
  `docs/source/tutorial.rst` example mention is now backed by an actual
  rendered `.. minigallery::` thumbnail, not just a plain-text filename.
- Two new `docs/source/history.rst` entries, each with a new,
  numerically-verified example:
  - 1930/2005, Landau levels: `examples/magnetic_field/plot_landau_levels.py` builds a
    square-lattice flake and a triangular graphene flake at the same weak
    flux, confirming exact particle-hole symmetry in both, the square
    lattice's non-relativistic Landau ladder to within 15% of
    `E_0+omega_c/2`, and graphene's relativistic n=1 Landau level to
    within 1% of `v_F*sqrt(2eB)`.
  - 2000/2011, a topological flat band on the kagome lattice:
    `examples/topology/plot_kagome_chern_band.py` confirms the flat band and
    middle band are exactly degenerate at Gamma at zero field, confirms a
    real gap opens across the whole Brillouin zone once the
    nearest-neighbor hopping is made complex, and confirms the resulting
    three bands' Chern numbers are exactly -1, 0, +1.
- `examples/tight_binding/plot_visualizing_a_model.py`: the first example to actually
  exercise `tbkit.plot.Plot` (lattice, spectrum with sublattice
  polarization, density of states, eigenstate intensity), verifying that
  every state's sublattice weights sum to exactly 1 and that the
  broadened DOS integrates back to the exact site count.

### Changed
- `docs/` restructured into `docs/source/` (Sphinx source) and `docs/build/`
  (output), matching the sibling physicskit/mathematicskit/chemistrykit
  layout; `docs/Makefile`/`docs/make.bat` updated from the old
  hardcoded-source-directory sphinx-quickstart (2016) versions to the
  modern minimal `SOURCEDIR`/`BUILDDIR`-based Makefile.
- `examples/` restructured into a Sphinx-Gallery source tree: each script
  moved into a topic subfolder (`tight_binding/`, `magnetic_field/`,
  `disorder/`, `topology/`, `flat_bands/`, `dynamics/`) with a
  `README.rst` blurb, renamed to the `plot_*.py` convention, and rewritten
  with an RST module docstring plus `# %%`-delimited narrative/code cells.
  `sphinx_gallery.gen_gallery` (new `docs` optional dependency, along with
  `sphinx-gallery`) renders these into an executed, thumbnailed gallery
  under `docs/source/api/gallery/` on every docs build, so the rendered docs and
  the runnable scripts can never drift out of sync -- the script is the
  single source of truth for both. Manual `fig.savefig(...)` calls were
  dropped from every script in favor of Sphinx-Gallery's automatic figure
  capture.
- Sublattice tags are now plain one-character strings (`'a'`) instead of
  byte strings (`b'a'`).
- Classes renamed to `PascalCase` (`Lattice`, `System`, `Plot`,
  `Propagation`, `Save`, `KSpace`, `GrapheneLattice`, `GrapheneSystem`) to
  avoid the previous class name matching its module name (which made
  `import tbkit.lattice as lattice` silently bind the class rather than the
  submodule, once `tbkit/__init__.py` wildcard-imported it). The pre-0.2
  lowercase/camelCase names remain available as aliases for continuity.
