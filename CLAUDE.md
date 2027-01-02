# CLAUDE.md

tbkit builds and solves 1D/2D/3D Tight-Binding models in vectorized NumPy/SciPy: finite real-space lattices (`System`) and periodic Bloch Hamiltonians (`KSpace`), Hermitian and non-Hermitian. It targets teaching as much as research, so keep the mechanics explicit and inspectable.

## Commands

```bash
pip install -e ".[test]"          # tests
pip install -e ".[docs]"          # docs (sphinx, pydata-sphinx-theme, sphinx-gallery)

pytest tests/                                        # full suite, in parallel (pytest-xdist, set in pyproject addopts)
pytest tests/ --cov=tbkit --cov-report=term-missing  # what CI runs nightly and before a release (Python 3.10 and 3.15)
pytest tests/test_kspace.py::test_name -q -n0        # a single test, without worker startup
pytest tests/ --fragile                              # also list test-side near-ties and exact float asserts (tests/fragile_probe.py)

python examples/<section>/plot_<name>.py             # run one gallery example
cd docs && make html                                 # runs the examples that are new or whose code changed (docs/gallery_cache.py); output in docs/build/html
make -C docs html-noplot                             # pages only, no examples run
make -C docs publish                                 # full build + listings, ports, coverage report, pushed to gh-pages (NOPUSH=1 to stop before the push)
```

## Tests and CI

- `filterwarnings = ["error"]`: any warning fails the suite. A warning from tbkit is a defect. Add a targeted `ignore::` only for dependency warnings outside our control.
- Coverage of `tbkit` is 100% of lines. New code needs tests that keep it there.
- CI runs only the tests that a push or PR affects (`docs/affected_tests.py`; locally `python -m pytest tests/ -p docs.affected_tests --affected=.affected/unit.json`). The full suite runs nightly and before a release.
- `test-minimum-versions` runs on the oldest NumPy/SciPy/matplotlib that `pyproject.toml` allows (Python 3.10). No NumPy 2-only APIs: use `scipy.integrate.trapezoid` and `np.char`, not `np.trapezoid` or `import numpy.char`.
- `lint`: `ruff check tbkit` (no formatter). `typecheck`: `mypy tbkit`, must pass. `docs`: runs `paper/listings/*.py`, the migration-guide ports `docs/source/migration/*.py` and `make -C docs html`, which executes every gallery example. On a push to `master` it also adds the coverage report, and `docs.yml` deploys the result to gh-pages once CI passes. `make -C docs publish` does the same from a local checkout.
- `tests/conftest.py` forces the matplotlib `Agg` backend.
- `paper/` is the SciPost manuscript with its Kwant/PythTB cross-checks and benchmarks (`paper/README.md`, `paper/environment.yml`). Not in CI except the listings.
- The default branch is `master`.

## Architecture invariants

Two independent pipelines, both starting from `Lattice(unit_cell, prim_vec)`.

### Real space (`System`)

- `get_lattice(n1, n2, n3)` fills `lat.coor`, a structured array `[('x','f8'), ('y','f8'), ('tag','U8')]` (plus `('z','f8')` for 3D, see `lat.space_dim`). Geometry edits mutate it in place.
- `set_hopping` selects bonds by neighbour order, angle or tag pair, stored in `sys.hop` (`i`, `j`, `t`, `ang`, `tag`, ...). Tag pairs are matched on the two site tags (`System._tag_mask`), never on the concatenated `hop['tag']`, which can collide.
- Modifiers (disorder, dimerization, defects, `set_peierls_phase`, `set_magnetic_field`) must run *after* `set_hopping`/`set_hopping_manual`.
- `get_ham()` builds sparse CSR from one triangle plus its conjugate transpose, unless bond angles mix signs.
- Value functions (`t(site_i, site_j, **params)`, `onsite(site, **params)`, helpers in `values.py`): their `sys.hop` rows hold `t = 1` and `sys._hop_values` keeps `(directed bond keys, function)`, so filtering or concatenating `hop` never desyncs them. `get_ham(**params)` multiplies them in; assigning a number to those bonds (`_assign_hopping`) drops the function.
- `io.py` persists `HOP_DTYPE` (`load_model` casts older archives to it): change it only compatibly.
- Above `System.dense_max` (200) sites, `System.dense_max_periodic` (64) on a torus, distances use a k-d tree.
- Periodic Systems (`periodic=True | (bool, ...)`): every bond displacement goes through `System._min_image`. In new code use `_bond_vectors(i, j)`, never `coords[j] - coords[i]`. `get_bonds` refuses an order reaching half-way around the torus. `set_magnetic_field` and `get_local_chern_marker` need open boundaries; `get_bott_index` needs a 2D torus. `io` writes `periodic` (archive version 2) only for periodic Systems.

### Reciprocal space (`KSpace`)

- Uses only `unit_cell` and `prim_vec`, never `get_lattice`. Hoppings are `{'i', 'j', 'R', 't'}`. With `spin=True` values may be 2x2 (`kspace.PAULI`).
- Every Bloch matrix comes from `KSpace._bloch_sum` (or `_bloch_ham`). Never add another loop over `_hop`. Its two paths (`_bloch_grouped` when the blocks are at least `KSpace.group_fill` full, else one exponential per hopping plus `bincount`) give identical results; keep them in sync (`TestGroupedBlochSum`). The one exception is `KSpace._bloch_sparse`, the same sum as CSR matrices (one per k) for models too large for dense matrices (`moire.sparse_bands`). It reads the same `_hop_arrays` and must match `_bloch_ham` (`test_sparse_agrees`).
- Every diagonalization over many k-points goes through `KSpace._eigs` (`_subspaces` for band projectors), never a loop over k. Its batches and threads come from `KSpace._chunks`, for other sums over a mesh. `tests/benchmark_kspace.py` times it.
- `KSpace._hop` is a property: `_hop_const` plus `_hop_values` evaluated with `ks.params`. Assigning it replaces both, so `bdg`, `moire` and `io` keep reading and writing `_hop` unchanged.
- Bloch convention: periodic gauge (orbital positions ignored). Wilson-loop tools add positions back with `positions=True`.
- `KSpace._position_hop`: position matrix elements `<i,0|r|j,R>` beyond the orbital positions, from a Wannier90 `_tb.dat` file (`io.read_wannier90_tb`). With `positions=True`, `_bloch_derivatives` adds `i[H, A]` to the velocities (`KSpace._connection`, a `_bloch_sum` with positions) and `_kubo` adds the curvature of `A` for the responses `sum_n w_n Omega_n` (`_response_occupations`). A response that does not take them must call `error_handling.no_position_elements` rather than ignore them.
- `set_hopping(..., hermitian=False)` stores no conjugate. `set_overlap` makes every eigenproblem generalized.
- Non-Hermitian: `berry_curvature`/`chern_number` raise ValueError for a band group without a real line gap (`error_handling.line_gap`, `band_continuity`); keep the Hermitian path untouched. `tbkit.exceptional` follows eigenvalues by continuation (`_track`), never by sorting. Sign convention: W = -2 sum nu.
- `magnetic_supercell`, `slater_koster.sk_kspace`, `bdg.bdg_kspace`, `floquet.FloquetKSpace`/`DrivenKSpace` and `kspace.ribbon` all return `KSpace` objects, so every band and topology tool applies to them.
- Berry-curvature responses (`hall_conductivity`, `spin_hall_conductivity`, `orbital_magnetization`, `anomalous_nernst_conductivity`, `thermal_hall_conductivity`) share `_hall`/`_kubo` with pair weights in `kspace._response_weights`: add new ones there. `hall_conductivity` uses the TKNN sign (equals `chern_number` in a gap, the negative of the Ohm's-law `sigma_xy`).

### Transport

- `Transport` stores the device sparse; `ham` is a lazily built dense property. Don't build `self.ham` on the sparse path.
- `Transport._exact(eta)` picks the path. Default (`eta=None`): `Transport._scattering` (exact lead modes from `_lead_modes`, one sparse factorization of device plus lead boundary conditions, Groth et al. 2014). Explicit `eta`, non-Hermitian leads, `lead_in == lead_out`: Caroli formula with Sancho-Rubio leads, on the columns of `G^r` at the lead sites from one sparse factorization (`Transport._green_columns`). Only the full `get_green()` and the default `self_energy` return dense matrices: pass `rows`/`cols` or `sparse=True`.
- Every sparse solve of `Transport` goes through `transport._solve`, never `splu` directly. `Transport.solver` (`'auto'`, `'mumps'`, `'superlu'`) chooses in `_mumps_module`: MUMPS needs the optional python-mumps (conda-forge only, imported lazily, never by `import tbkit`), and `'auto'` takes it for leads of `_MUMPS_WIDTH` orbitals or more outside the threads of `set_workers`. MUMPS is not thread-safe: every call holds `_MUMPS_LOCK`. When only some rows are wanted, `_mumps_schur` solves on the Schur complement and returns None (full factorization) if the interior is near-singular. CI has no python-mumps: `tests/test_smatrix.py::TestSolver` covers the MUMPS branches with a NumPy stand-in (`fake_mumps`) and the library itself where installed (the `tbkit-paper` env).
- A lead's `conservation_law` blocks live in `Transport._laws`, so `self.leads` keeps its 4-tuples; `SMatrix` addresses `(lead, block)`.
- Many energies at once: `transport._lead_modes_many` (falls back to `_lead_modes` where eigenvectors are unsafe), `_each_lead` (one computation for identical leads), and `_LayeredGreen` (the diagonal of `G` or its product with a source by a recursion over layers, in any potential; behind `tbkit.electrostatics`). `Poisson` factorizes with dense layers (`_LayeredCholesky`), or SuperLU when they are wider than `_LAYER`.
- `Transport.bound_states` (`_BoundProblem`) takes candidates from the device with `n_cells` cells of each lead (`system._window_pairs`), then converges them on the exact evanescent modes.
- `transport._green_surface_bulk` is shared by `surface_green` and `KSpace.surface_spectral_function`.
- Local observables (`density`, `current`, `source`) take any operator on the orbitals of a site. `tbkit.transient` follows the scattering states in time (voltages as a phase on the lead coupling), by an integral equation on the driven orbitals (`_Kernel`, `_Drive`, `_by_kernel`) or, with an explicit `dt` or a kernel above `_KERNEL`, by Runge-Kutta steps with absorbing lead ends (`_by_steps`); the two must agree (`test_integral_equation_against_steps`). Its main function has the module's name, so `tbkit/__init__.py` imports the module only.

### Shared helpers to build on

- Weighted nonlinear least squares (covariance, chi2): `fitting._least_squares`, behind `fit_bands` and `localization.scaling_fit`. Matching of bands to references: `fitting._follow` (through crossings), `fitting._closest` (complex energies).
- Mesh integrals and contours: `dos._mesh_simplices`/`_simplex_values` (behind `tetrahedron_dos` and `kspace._level_set`); pieces of a constant-energy surface in 2D or 3D: `kspace._level_pieces`; `KSpace._fold` maps into the first Brillouin zone.
- Eigenvalue counts and windows of a sparse Hermitian matrix: `system._inertia` (Sylvester inertia from SuperLU in symmetric mode) and `system._slice_pairs` (shift-invert with deflation, accepted only when it gives as many independent eigenvectors as the count), behind `System.get_eig_window`. Non-Hermitian counterpart: `system._winding` (winding of the determinant) and `system._RegionSlice`, behind `System.get_eig_region`.
- Velocity-gauge vertices of a finite sample: `KSpace._finite_derivative` (`finite_velocity`, `finite_derivatives`), one term per stored hopping so that bonds wrapping onto the same pair of a small torus keep their own displacements.
- k-paths: `kspace._path` (`high_symmetry_path` for standard ones). Band expectation values: `KSpace._expectations`. A spin axis or any Hermitian operator as a matrix: `KSpace._spin_operator`.
- Sector, spin and mirror Chern numbers: `KSpace._sector_cherns` on the FHS product `KSpace._flux`.
- Named models (SSH, Rice-Mele, Kitaev, Haldane, QWZ, Kane-Mele, BHZ, TMD, 3D TI, Weyl, Kagome, Lieb, 2D SSH, BBH, graphene): `tbkit.models`, each a `KSpace`. Examples and tests call it rather than rebuilding one of these inline, unless building the model is their subject or they need a variant.
- Mean field: the real-space solvers and `meanfield.hartree_fock` (k-mesh, on-site U and bond V) share the iteration `meanfield._self_consistent` (optimal damping, Newton steps, Thouless check). A new solver supplies its `step`, `potential` and `response`, not another loop. In `hartree_fock`, `rho_ij(R) = <c^dag_{jR} c_{i0}>`, a pair of `V` is listed once (`_pairs`), and the check only sees orders with the periodicity of the cell.
- Fixed-point iterations without an energy to lower: `wannier._anderson` (Anderson mixing).
- Pairing on bonds is `bdg.bond_gap` (k-mesh or finite `System`, spinless or spinful), bonds that relax `meanfield.electron_lattice` (on `hartree_fock`), electrostatics `tbkit.electrostatics`, disorder projected onto one band `tbkit.projected`. Units are converted only by `tbkit.units`: the rest of the package stays dimensionless.
- Linear response of site densities, charge or spin: `screening._response`. Surface Green's functions of a `KSpace`: `KSpace._surface_green`. Free paths in `tbkit.boltzmann` (number or function `tau`): `boltzmann._free_path`.
- Aperiodic lattices: `Lattice.from_points` without a box has `prim_vec == []`, which every method that needs periods refuses with `error_handling.has_periods`. Their bonds come from `System.set_hopping_distance`, not from neighbour orders.
- Exact references for interacting results: `tbkit.manybody` (Fock sectors as bit patterns, `_hop`/`_two_body_entries` vectorized over all states; large sectors by Lanczos on threaded products, `_Kron` for the spinful ones). Use it rather than ad-hoc Fock-space code in examples or tests.
- Wannier90-style `KSpace` construction: `io._hr_kspace` (used by `WannierFunctions.kspace`, `read_wannier90`, `read_wannier90_tb` and the importers of `tbkit.interop`; `spin=True` for spinful sites).
- Exchange with other codes: `tbkit.interop` (ASE, PythTB 1.x/2, TBmodels, Z2Pack, qsymm, pybinding, Kwant). Each package is imported inside the function (`interop._import`), never by `import tbkit`; importers only read attributes. A Kwant `Builder` comes in through `interop.from_kwant_builder` (`KSpace`, or `Transport` with leads); its blocks all come from `_builder_blocks`. Exporters take one hopping per conjugate pair from `interop._site_blocks`. CI has none of these packages: `tests/test_interop.py` covers every line with stand-in modules (`fake_*`) and runs the real ones where installed (`TestWith*`).
- Spatial symmetry: every space-group operation acts through `symmetry._Action` (position blocks, their permutation, lattice vectors `L_s`, orbital matrices) and `symmetry._representations` (`U_g(k)` in the periodic gauge, vectorized over k); `symmetry._errors` tests many operations on one k-mesh with one Bloch sum per batch of k-images (behind `find_symmetries` and `KSpace.symmetry_error`, which imports it lazily: `symmetry` imports `kspace`). Characters and rotation eigenvalues depend on the translation's lattice representative: a rotation about `c` must have translation `c - R c` exactly (`Operation.about`), which `find_symmetries` gives for symmorphic structures. Irreps: `symmetry._point_group` recognizes a group and its axes (`_principal`), `_axial_group` and `_double_group` build the tables, `_small_phases` handles the fractional translations.
- `bridges.finite_system` of a spinful model is an `OrbitalSystem(spin=True)`: the spin-independent part of each bond in `sys.hop`, the rest in `sys.blocks['model']` (`sys.directed_blocks['model']`, no conjugate added, for a non-reciprocal model) and `sys.onsite_blocks['model']`.
- `OrbitalSystem` stores blocks stacked (`orbital._BondBlocks`, `_SiteBlocks`: they read as a list of `(i, j, matrix)` and a dict `{site: matrix}`, whose plain versions are still accepted). Read them through `orbital._groups`, never bond by bond. `_assemble` sorts sites, not elements, and `_block_pattern` keeps the pattern while the bonds are unchanged.
- `continuum.py`: sympy is optional (extra `continuum`) and imported inside the functions, so `import tbkit` must never import it. Its parametrized onsite terms go straight into `_hop_values` as an `i -> i`, `R = 0`, `hermitian=False` bond, because `set_hopping` refuses that bond.

### Validation

All argument checks live in `tbkit/error_handling.py`, called by every public method before doing anything else, and are exercised by `tests/test_error_handling.py`. Put new checks there, not inline. Its `ATOL = 1e-3` is the distance/angle tolerance used throughout `system.py`.

## Conventions

- Sublattice tags are `str` of 1 to `error_handling.TAG_LEN` (8) characters (`'a'`, `'Mo'`), not bytes (the pre-0.2 API used `b'a'`). A bond selector `'tag'` is a two-character string (two one-character tags) or a pair of tags; turn it into `(tag_i, tag_j)` with `lattice._tag_pair`. The old lowercase class names (`lattice`, `system`, `plot`, `propagation`, `save`) remain as backward-compatible aliases.
- `tbkit/__init__.py` imports classes explicitly, never with `from tbkit.<module> import *`: a wildcard would rebind the `tbkit.lattice` submodule to the alias class and break `import tbkit.lattice as lattice`.
- A bug fix gets a pinning test (see `tests/test_regressions.py`) and a `CHANGELOG.md` entry saying what numbers were wrong and why.
- Gallery examples (`examples/<topic>/plot_*.py`, one topic per folder, each with a `README.rst`) are self-contained and `assert` their key numeric claims before plotting. The docs claim nothing the code doesn't verify.
- API reference: `docs/source/tbkit.rst` is the hub, `docs/source/reference/<module>.rst` one page per module. A new module needs its page, a row and a toctree entry in the hub, and its tasks in `docs/source/how_to.rst`.
- `tests/test_docs_snippets.py` runs the Python blocks of the pages in its `PAGES`, in order, one session per page; a `print(x)  # value` line is checked. Keep them self-contained.
- `docs/source/history/` is a chronology of Tight-Binding breakthroughs: `index.rst` plus one `<theme>_breakthroughs.rst` per examples subsection of `docs/source/index.rst` (models, fields, topology, response, interactions, driven). Each breakthrough links to its tbkit functionality and gallery examples.
  - Every breakthrough links to one or more gallery examples, and no example is linked from two breakthroughs.
  - An entry has a single `.. minigallery::` directive, with one example path per line when there are several, so the thumbnails sit side by side in one row.
  - Each example's title and content must show that breakthrough's subject.
  - Split an example covering several breakthroughs into focused ones, one per breakthrough, and delete the combined file.
  - When the match is unclear, change the example, not the breakthrough's title or text.
