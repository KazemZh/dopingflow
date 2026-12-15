<p align="center">
  <img src="logo.png" width="500">
</p>

# dopingflow

**High-throughput ML-driven doping workflow for materials screening.**

`dopingflow` is a modular CLI pipeline for automated generation, screening,
relaxation, formation-energy analysis, phase stability, oxygen-vacancy studies,
dopant site-preference / short-range-order analysis, natural-surface screening,
finite-temperature surface-segregation Monte Carlo, electrochemical surface-state / CHE Pourbaix analysis,
dopant leaching, and configurable oxidation-state analysis of doped crystal structures using
machine-learning interatomic potentials, graph neural networks, structural
chemistry, and optional DFT post-processing.

Designed for **reproducible, scalable materials-discovery workflows**.

---

## Documentation

- **Online HTML:** https://kazemzh.github.io/dopingflow/
- **Checked-in PDF user guide:** [dopingflow-user-guide.pdf](dopingflow-user-guide.pdf)
- **Oxidation-state guide:** [`docs/source/methods/oxidation_states.rst`](docs/source/methods/oxidation_states.rst)
- **Vacancy example:** [`examples/vacancies`](examples/vacancies)
- **Dopant site-preference example:** [`examples/site_preference`](examples/site_preference)
- **Surface Pourbaix guide:** [`docs/source/methods/surface_pourbaix.rst`](docs/source/methods/surface_pourbaix.rst)
- **Surface Pourbaix example:** [`examples/surface_pourbaix`](examples/surface_pourbaix)

---

## Installation

Clone the repository and create a Python 3.11 environment:

```bash
git clone https://github.com/KazemZh/dopingflow.git
cd dopingflow
conda create -n dopingflow python=3.11 pip -y
conda activate dopingflow
```

Install only the extras needed for the environment being used:

```bash
# MACE
pip install -e ".[mace]"

# GRACE
pip install -e ".[grace]"

# DPA4
pip install -e ".[dpa4]"
python -m dopingflow.dpa_models --backend dpa4

# DPA4C (newer DeePMD required for paper presets and CPU compression)
pip install -e ".[dpa4c]" --pre --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple
python -m dopingflow.dpa_models --backend dpa4c
python -m dopingflow.dpa_models --prepare cpu  # Optional: freeze + compress all 40

# M3GNet
pip install -e ".[m3gnet]"

# UMA
pip install -e ".[uma]"

# ALIGNN bandgap support
pip install -e ".[alignn]"

# Oxidation-state optional Python dependencies
pip install -e ".[oxidation-toss]"    # TOSS-GNN Python deps
pip install -e ".[oxidation-chgnet]"  # CHGNet magnetic-moment analysis
pip install -e ".[oxidation-bertos]"  # BERTOS composition-token model

# GUI
pip install -e ".[gui]"

# Materials Project integration
pip install -e ".[mp]"

# Experimental energy-correction / oxygen-calibration datasets
pip install -e ".[corrections]"

# Development and tests
pip install -e ".[dev]"
```

### Recommended GPAW + oxidation GUI environment

GPAW is intentionally **not** declared as a pip optional dependency. On Linux,
`pip install gpaw` can fall back to a local source build and then require MPI
and compiler development headers. For the GPAW oxidation backend, use a
dedicated Conda environment and the precompiled conda-forge packages.

From the repository root, the recommended setup is:

```bash
conda create -n dopingflow_gpaw python=3.11 pip -y
conda activate dopingflow_gpaw
conda install -c conda-forge gpaw gpaw-data wannier90
pip install -e ".[gui]"
gpaw info
command -v wannier90.x
python -m streamlit run gui/app.py
```

`gpaw info` should complete successfully before starting a production GPAW
oxidation calculation. `wannier90` is installed in the same environment for the optional Wannier analysis route; `command -v wannier90.x` should resolve its executable. The same `dopingflow_gpaw` environment can then be
reused whenever the GPAW-backed oxidation page is needed.

The TOSS-GNN and BERTOS adapters also require local upstream repositories/model
files as documented in the oxidation-state guide; dopingflow does not silently
download or invent those external assets.

M3GNet and UMA have historically required incompatible dependency stacks; keep
backend environments isolated when their dependency requirements conflict.

### Separate GRACE and MACE environments for staged vacancy Monte Carlo

The staged vacancy workflow is specifically designed so GRACE and MACE **do not
need to coexist in one Python environment**. A typical setup is:

```bash
conda create -n dopingflow-grace python=3.11 pip -y
conda activate dopingflow-grace
pip install -e ".[grace]"

conda create -n dopingflow-mace python=3.11 pip -y
conda activate dopingflow-mace
pip install -e ".[mace]"
```

Both environments may use the same editable repository checkout.

UMA requires access to the pretrained FAIR-Chem models. After access is granted,
authenticate with:

```bash
hf auth login
```

### Optional environment variables

```bash
export ALIGNN_MODEL_DIR=/path/to/alignn/model
export MP_API_KEY=your_materials_project_api_key
```

---

## Workflow commands

Each stage can be run independently:

```bash
dopingflow refs-build -c input.toml
dopingflow corrections-fit -c input.toml
dopingflow generate -c input.toml
dopingflow scan -c input.toml
dopingflow relax -c input.toml
dopingflow filter -c input.toml
dopingflow bandgap -c input.toml
dopingflow formation -c input.toml
dopingflow collect -c input.toml
dopingflow alloy-hull -c input.toml
dopingflow phase-diagram -c input.toml
dopingflow vacancies -c input.toml
dopingflow vacancies-mc-search -c input.toml
dopingflow vacancies-finalize -c input.toml
dopingflow site-preference -c input.toml
dopingflow oxidation -c input.toml
dopingflow surface -c input.toml
dopingflow surface-segregation -c input.toml
dopingflow surface-pourbaix -c input.toml
dopingflow leaching -c input.toml
```

### Coordination-corrected formation enthalpies

In **Input Builder → Energy correction (optional)**, enable correction and select
**Coordination-corrected enthalpies (CCE)** under **Correction method**.
For Sn–Sb oxides, an example configuration is

```toml
[energy_correction]
enabled = true
model_family = "cce"
cce_states = ["Sn4+", "Sb3+", "Sb5+"]
experimental_source = "kingsbury"
calibration_selection = "directory"
calibration_dir = "calibration_structures"
```

Directory mode relaxes phase-matched structures with the active `[relax]` backend
and settings. The directory is separate from formation-energy oxide references.
Use the same backend/model/task in `[references]` for the elemental energies.
Select `manifest` for an explicit calibration table or `phase_resolved` to
discover eligible structures. The same directory selection is available for
the existing composition-based correction. Include states needed by competing phases, such
as Sn²⁺ if SnO enters the hull. Run `refs-build`, `corrections-fit`,
`formation`, `collect`, and `phase-diagram` with the same input file.
The fit report records the additive correction in eV per nearest-neighbor
cation–O bond for the selected backend. Raw and corrected energies are reported
side by side. The dedicated vacancy thermodynamics correction supports M0/M1.
[Method and calibration details](docs/source/methods/energy_corrections.rst)

### Electrochemical surface states and surface Pourbaix

After surface screening/refinement — or after optional surface segregation — run:

```bash
dopingflow surface-pourbaix -c input.toml
```

Surface segregation is **not a prerequisite**. By default, the stage reads the best available surfaces directly from Surface Screening/Refinement; segregated surfaces can be selected explicitly when desired. Surface-state sampling is coverage-based rather than count-based, symmetry-equivalent arrangements are removed using the symmetry of the actual doped/vacancy slab, and an automatic **dopant-nearest** mode can choose the exposed side closest to selected co-dopants independently for each surface. After ML relaxation, a mandatory chemistry-validation step reclassifies the final O/OH/H2O/protonated state and excludes detached or fragmented species (for example a nominal O/OH state that releases O2) from the Pourbaix competition by default. The surviving states are then evaluated with the Computational Hydrogen Electrode. The default
Pourbaix window is **pH -1 to 3** and 0--2 V vs SHE; both ranges and the SHE/RHE
reference scale are configurable. Optional GPAW refinement is restricted to
ML-stable and near-stable states.

For built-in CO and mixed H/CO states, `co_binding_modes` selects vertical `C-down`, vertical `O-down`, or horizontal `side-on` starts. Site symmetry removes equivalent occupations before molecular orientations are generated, so some side-on starts can still be symmetry equivalent.

For **surface adsorbate coverage**, set `bulk_structure`, `miller_list`, and
`inplane_repeat` in the existing `[surface]` section to build facets from a
bulk unit cell. In `[surface_pourbaix]`, select the screened facets and set
the state families and coverages. The [facet example](examples/surface_pourbaix/surface_adsorbate_coverage.toml)
compares H*, CO*, and mixed H*/CO* on Pd. The [molecular example](examples/surface_pourbaix/molecular_adsorbates.toml)
shows how to supply a prepared slab and define additional adsorbates.

The resulting `leaching_surface_states.csv` is the preferred automatic input
to the leaching stage, so dissolution is studied from electrochemically stable
surface terminations instead of an arbitrary clean slab. See the
[Surface Pourbaix guide](docs/source/methods/surface_pourbaix.rst) and
[configuration example](examples/surface_pourbaix/input_snippet.toml).

### Dopant leaching and interrupted-run recovery

The leaching stage can remove selected surface dopants, evaluate the
metal-referenced extraction descriptor, optionally add electrochemical
dissolution thermodynamics, and test post-leaching O-H protonation with
an H2/CHE reference. See
[`docs/source/methods/leaching.rst`](docs/source/methods/leaching.rst) for
the model, configuration, outputs, and limitations.

The GUI also includes an interactive **Thermodynamic explorer**. Temperature,
ion activity, pH, potential range, and SHE/RHE are treated as post-processing
variables, so completed MLFF/protonation calculations can be re-plotted without
rerunning structures. The explorer provides slider-controlled ΔG-vs-potential
and ΔG-vs-pH slices, optional multi-slice comparison, and overlays of multiple
structures/sites, dopants, and explicit H states (0H/1H/2H/3H/...) or the
minimum-free-energy ``Best`` state. A separate focus structure/H state drives
the smooth U-pH ΔG heatmap, discrete preferred-H-count map, 3D thermodynamic
surface, net-electron diagnostics, and CSV grid export. Heatmap/3D ΔG limits can
be shared across all selected structures/dopants, auto-scaled per structure, or
fixed manually for reproducible side-by-side figures. A **Site environment** results tab
reconstructs each dopant site's pre-leaching local geometry, reports coordination,
bond-length/angle distortion and nearby-dopant descriptors, relates them to leaching
metrics, and provides an interactive highlighted 3D structure plus CSV export. The
viewer supports per-element colors and hover labels with the DopingFlow atom/site
index; the selected site keeps its element color and is only modestly enlarged/labeled. The viewer can also display x/y/z axes and the exposed surface/vacuum direction along the slab-normal z axis.
The focus structure/H-state
controls sit directly above the U-pH plots and only use structures already selected
for comparison: the structure choice is automatic for one selected structure and
becomes a dropdown when several are selected.
Completed bare-site and protonation-arrangement checkpoints are restartable.
If a run is interrupted and only the current site should be completed before
stopping, use the Streamlit leaching page's **Recovery / partial-result mode**.
It detects incomplete started sites, reuses completed checkpoints, finishes
the selected site, writes partial CSV/JSON summaries, and does not start later
sites. The equivalent CLI option is:

```bash
dopingflow leaching -c input.toml --stop-after-site "<surface-id>/<dopant>_site_XXXX"
```
The ordinary pipeline can be run with:

```bash
dopingflow run-all -c input.toml
```

### Dopant site preference and cation ordering

After relaxation/filtering (and optionally after oxygen-vacancy generation), run:

```bash
dopingflow site-preference -c input.toml
```

The stage analyses dopant–dopant and dopant–oxygen-vacancy distances by coordination
shell, reports Warren–Cowley short-range-order parameters, and correlates pair
arrangements with same-composition configuration energies. Optional controlled pair
scans compare selected dopant pairs across host-cation shells, while optional
finite-temperature cation-swap Monte Carlo samples composition-preserving ordering.
Both expensive modes require an explicit `execute = true`; analysis of existing
relaxed structures does not launch new MLFF calculations.

See [`examples/site_preference`](examples/site_preference) for a ready-to-copy
configuration snippet and interpretation notes.


`dopingflow vacancies` remains the one-process vacancy command. Use it for
symmetry enumeration or for Monte Carlo when all requested calculators are
available in the same Python environment.

For a GRACE-search/MACE-finalization workflow with incompatible environments,
use the two staged commands described below.

---

## Staged oxygen-vacancy Monte Carlo: GRACE → MACE

The staged workflow separates the expensive occupation search from the final
relaxation/thermodynamic calculator:

```text
source relaxed parent(s)
        ↓
2×2×2 replicated search cell
        ↓
GRACE joint cation + oxygen-vacancy Monte Carlo
        ↓
low-energy GRACE archive
        ↓
GRACE ranking and GRACE top-k selection at fixed vacancy count
        ↓
MACE single point on selected candidates
        ↓
MACE relaxation and relaxed-energy reranking
        ↓
MACE vacancy thermodynamics
```

### Stage 1 — GRACE environment

```bash
conda activate dopingflow-grace
dopingflow vacancies-mc-search -c input.toml --verbose
```

This command checks/builds only the `mc_*` calculator. It does not require MACE
in the GRACE environment.

### Stage 2 — MACE environment

```bash
conda activate dopingflow-mace
dopingflow vacancies-finalize -c input.toml --verbose
```

This command checks/builds only the ordinary final vacancy calculator. It loads
the persisted Stage-1 selection and continues from the same search tree.

**Moved GRACE search to a new machine (for example Kailash → CLAIX)?**

Keep the original relaxed parent structures and the separate GRACE output
archive in their existing relative layout. In `[vacancies]`, set
`parent_directory` to the transferred original parents and
`output_directory` to the transferred GRACE archive, e.g.:

```toml
parent_source = "directory"
parent_directory = "Ti-Mn-Nb-Ta-Ce-Ru-In-Sn-Sb-complete"
output_directory = "vacancy-MC-2x2x2"
parent_pick = "lowest_energy"
backend = "mace"
model = "mh-1"
task = "matpes_r2scan"
device = "cuda"
```

Before requesting a GPU job, run this **read-only, no-model** preflight on
the login node from the directory containing `input.toml`:

```bash
dopingflow vacancies-finalize -c input.toml --check-only --verbose
```

The preflight checks each selected candidate, original parent files,
GRACE model identity, vacancy counts and supercell. When a checkpoint
was moved, DopingFlow first tries to reproduce its original absolute-path
fingerprint from the recorded source-parent path and the bytes of the
transferred structures. It never modifies the saved GRACE fingerprint.

**Legacy historical configuration not recoverable?** An archive generated
with a different `input.toml` may not match the historical fingerprint even
on the original machine. Only after investigating this discrepancy, opt in to
the explicitly **weaker independent archive consistency audit**:

```toml
[vacancies]
allow_legacy_archive_fingerprint_mismatch = true
```

```bash
dopingflow vacancies-finalize -c input.toml --check-only --verbose
```

This opt-in checks the archived parent ID, MC model metadata, vacancy
counts, supercell, selection lists, all selected candidate and GRACE scan
metadata, finite recorded GRACE energies, original source path suffixes,
and first/last selected structure compositions and lattices for each vacancy
count. The check **does not recover the exact historical search parameters**,
nor does it certify every archived POSCAR or reproduce the original Monte
Carlo trajectory. It is intended for independently re-evaluating saved
structures with the final MACE backend when preserving the full old search
configuration is impossible. Keep the original archives backed up and
record the limitation in the resulting analysis.

Once preflight passes, request the appropriate GPU allocation and run
`dopingflow vacancies-finalize -c input.toml --verbose`.


### Parent selection and dedicated output tree

The staged workflow supports composition filtering, one-parent-per-composition
selection, and a dedicated result tree:

```toml
[vacancies]
parent_source = "directory"
parent_directory = "vacancy-selected"

parent_include = [
    "Ti_2.5Sb_2.5",
    "Ti_2.5Sb_5",
    "Ce_2.5Sb_2.5",
]
parent_pick = "lowest_energy"     # or "all"
output_directory = "vacancy-mc-grace-mace"
```

`parent_include` accepts common composition labels independently of element
order and the usual `2.5`/`2p5` notation. Thus `Ti_2.5Sb_5`, `Ti2p5_Sb5`, and
`Sb5_Ti2p5` match the same composition. A selector containing `/`, for example
`Sb5_Ti2p5/candidate_003`, is treated as an exact parent ID.

`parent_pick = "lowest_energy"` keeps the first selected candidate for each
composition. DopingFlow filtering writes `selected_candidates.txt` in ascending
relaxed-energy order, so this is the lowest-energy filtered parent.

`output_directory` keeps the complete staged vacancy study separate from the
source parent tree. GRACE writes its archive there and MACE resolves the same
mirrored parent IDs during finalization.

### Explicit vacancy counts and 2×2×2 search cell

The current large-supercell research profile studies one through four oxygen
vacancies explicitly:

```toml
max_vacancies_cap = 4
vacancy_counts = [1, 2, 3, 4]
supercell = [2, 2, 2]
```

For a 120-atom SnO2-based parent containing 40 cations and 80 oxygen atoms, the
`2×2×2` replication contains 960 atoms before vacancy removal: 320 cations and
640 oxygen sites. Dopant counts are multiplied by eight while their percentages
remain unchanged.

One, two, three, and four vacancies correspond to 0.15625%, 0.3125%, 0.46875%,
and 0.625% of the oxygen sublattice, respectively.

### Coupled cation/vacancy moves

Monte Carlo samples two move classes:

- `vacancy_swap`: move the vacancy marker between oxygen sites;
- `cation_swap`: exchange two different cation species.

For coupled dopant-vacancy ordering keep both weights non-zero:

```toml
mc_cation_move_weight = 0.5
mc_vacancy_move_weight = 0.5
```

The host and any number of dopant species are handled generically. Internal
vacancy markers are removed before ML energy calls.

### GRACE search settings

A production-oriented starting point for the present 960-atom coupled
occupation space is:

```toml
search_method = "monte-carlo"

mc_backend = "grace"
mc_model = "GRACE-1L-OMAT"
mc_task = ""
mc_device = "cuda"
mc_gpu_id = 0

mc_annealing = true
mc_initial_temperature_K = 1500.0
mc_annealing_hold_steps = 5000
mc_annealing_steps = 50000
mc_temperature_K = 600.0
mc_run_mode = "combined"
mc_max_steps = 500000
mc_patience = 105000
mc_improvement_tolerance_eV = 0.001
mc_energy_window_eV = 1.0
mc_cation_move_weight = 0.5
mc_vacancy_move_weight = 0.5
sample_seed = 42
sample_max_saved = 100
```

`mc_max_steps` is the total trajectory ceiling, including the high-temperature
hold, the cooling ramp, and the final-temperature sampling. The current MC
implementation counts `mc_patience` from step 1. With a 5,000-step hold and a
50,000-step ramp, `mc_patience = 105000` ensures that a no-improvement stop
cannot occur before the annealing schedule plus roughly 50,000 additional trial
moves at 600 K. Any qualifying new global minimum resets that counter.

`mc_improvement_tolerance_eV = 0.001` means the best-so-far energy must improve
by at least 1 meV to reset the convergence clock. These values are a practical
starting profile for the current study, not a universal convergence guarantee.
Independent seeds and energy/motif agreement remain important convergence
checks.

### MACE finalization settings

```toml
backend = "mace"
model = "mh-1"
task = "matpes_r2scan"
device = "cuda"
gpu_id = 0

topk_per_vacancy_count = 20
optimizer = "bfgs"
fmax = 0.05
max_steps = 300
relax_mode = "atoms"
```

Stage 1 writes a GRACE low-energy archive and selects `topk_per_vacancy_count`
structures independently for each parent and each vacancy count. Stage 2 applies
MACE single points and relaxations only to those selected structures, then
reranks them by MACE relaxed energy.

**Current selection limitation:** MACE does not yet rescore every archived GRACE
candidate before top-k selection. A structure discarded by the GRACE ranking is
not reconsidered by MACE. Validate GRACE/MACE ranking agreement on a smaller
representative archive before a large production campaign.

### Search/final provenance and handoff

GRACE search energy and MACE final energy are recorded separately. A
cross-backend GRACE→MACE energy difference is not labeled as a same-calculator
relaxation energy. Search fingerprints include the search space, explicit
vacancy counts, MC calculator settings, and parent-structure hashes; final
calculator/relaxation settings are fingerprinted separately.

Typical staged global files are:

```text
<output_directory>/vacancy_mc_search_database.csv
<output_directory>/vacancy_mc_search_database.json
<output_directory>/vacancies_database.csv
<output_directory>/vacancies_database.json
```

Each mirrored parent receives `05_vacancies/` with `V_O_01` through `V_O_04`,
count-specific archives, rankings, `selected_candidates.txt`, MACE finalization
metadata, and thermodynamic outputs. The MACE finalize stage reads the persisted
GRACE selections from this same `output_directory`; it does not restart the
search from the source parent tree.

### Reference-state caveat when cations move

If cation swaps are enabled, defective `n=1,2,3,4` minima can differ from the
replicated source parent in both vacancy location and cation ordering. The
current `n=0` parent reference is not subjected to an independent cation-only
Monte Carlo search. Consequently, a vacancy formation free energy from such a
run can contain both vacancy-formation and cation-reordering contributions.

This is appropriate for a coupled ordering study. A strict vacancy formation
energy referenced to an equilibrated cation arrangement would require a
corresponding `n=0` cation-only equilibrium baseline.

---

## Vacancy thermodynamics

Enable static vacancy thermodynamics with:

```toml
[vacancies]
include_parent_reference = true
static_thermodynamic_analysis = true
```

The parent reference is required for cross-count vacancy thermodynamics. For a
fixed cation composition, DopingFlow compares final relaxed minima through an
oxygen reservoir rather than raw total-energy differences:

```text
ΔG_vac(n,T,pO2)
  = E_min(n) - E_min(0)
  + n μO(T,pO2)
  + ΔF_config(n,T)
```

The direct `delta_mu_O` analysis gives static-lattice grand-potential crossing
intervals. The finite-temperature pressure map can add NIST O2 Shomate
enthalpy/entropy terms and the ideal-gas pressure contribution.

For Monte Carlo:

```toml
solid_configurational_entropy = "none"   # static lattice
# or
solid_configurational_entropy = "ideal"  # ideal occupied/vacant mixing
```

The explicit canonical partition-function option `"configurational"` requires
exact symmetry enumeration and exact orbit degeneracies; it is not available
for Monte Carlo sampling.

### Oxygen reference calibration

Without a fitted solid-energy correction, vacancy thermodynamics may use either
raw/reference oxygen modes or experimentally calibrated modes:

```toml
oxygen_reference_mode = "reference_file"
# or: "same_calculator"
# or: "global"
# or: "chemistry-specific"
```

`global` fits an effective backend/model/task-specific oxygen reference from
eligible calculated binary oxides and experimental 298 K formation enthalpies.
`chemistry-specific` performs the same fit using only oxides relevant to the
actual host/dopant chemistry. The audit trail is written to
`oxygen_calibration_report.json`.

### Optional fitted energy correction in vacancy thermodynamics

If a compatible backend-specific experimental correction model has already been
fitted, the vacancy analysis can opt in:

```toml
apply_fitted_energy_correction = true
allow_legacy_energy_correction_provenance = false
oxygen_reference_mode = "reference_file"
```

The solid reaction correction is applied as
`ΔE_corrected = ΔE_raw + C(defect) - C(parent)`.

When this path is active, use a **raw same-backend oxygen reservoir** such as
`reference_file` or `same_calculator`. Do not combine it with the experimental
`global` or `chemistry-specific` oxygen-reference calibration because both paths
use experimental formation-enthalpy information for oxygen-related calibration.

---

## Oxidation-state analysis

The oxidation stage is independent of the ML potential used for structural
relaxation. The same MACE-, UMA-, GRACE-, M3GNet-, DPA4-, or DPA4C-relaxed structures can be
analyzed with structural, ML, DFT, or explicitly combined strategies.

Available methods are:

- **Structural:** pymatgen bond valence.
- **ML:** pretrained TOSS-GNN, CHGNet magnetic-moment analysis, and BERTOS.
- **DFT:** `dft-auto` for an automated per-atom formal oxidation-state suggestion backed by GPAW, Bader, band-edge localization, and conditional Wannier analysis; the lower-level GPAW electronic, Bader, Wannier, and validated EOS routes remain available separately.
- **Combined:** an explicit set of methods from multiple groups. Every method is
  retained separately; labels are not averaged and no majority vote is used.

A small structural smoke test can start with:

```toml
[oxidation]
enabled = true
strategy = "structural"
methods = ["bond-valence"]
include_vacancy_free = true
include_oxygen_vacancies = true
# Optional: restrict expensive analysis to exact target IDs / safe IDs / glob patterns.
# target_include = ["Sb5_Ti2p5/candidate_014"]
output_dir = "06_oxidation"
mapping_tolerance = 1.2
fail_fast = false
```

Run it with:

```bash
dopingflow oxidation -c input.toml --strategy structural --methods bond-valence
```

For open-source DFT electronic descriptors, use the dedicated GPAW environment
described in the Installation section. In short:

```bash
conda create -n dopingflow_gpaw python=3.11 pip -y
conda activate dopingflow_gpaw
conda install -c conda-forge gpaw gpaw-data wannier90
pip install -e ".[gui]"
gpaw info
command -v wannier90.x
python -m streamlit run gui/app.py
```

For the automated route, the user can select only `dft-auto` and provide the
structure/target. Existing compatible DFT outputs are reused automatically; missing
steps are launched only when the explicit execution gate is enabled:

```toml
[oxidation]
enabled = true
strategy = "dft"
methods = ["dft-auto"]

[oxidation.dft_auto]
output_root = "dft_oxidation"
execute = false              # true runs missing GPAW/Bader/Wannier/reference steps
reuse_existing = true
xc = "PBE"
ecut_eV = 500.0
kpts = [1, 1, 1]
gamma = true
smearing_eV = 0.05
spinpol = "auto"
band_edge_analysis = true
wannier_mode = "auto"        # only when electronic compensation needs clarification

# Automatic same-method Bader calibration
reference_calibration = "auto"   # off | auto | require
reference_roots = [
  "reference_structures/relaxed/refs",
  "reference_structures/oxidation_states",
  "reference_structures/oxides",
]
run_missing_references = true
reference_kpoint_mode = "match-density"
reference_min_states = 2
```

The automated result contains one suggested integer oxidation state per atom,
a confidence value, the Bader descriptor, and any residual electronic
compensation (electrons or holes). It deliberately does not force charge
neutrality by inventing localized mixed-valence atoms when DFT descriptors show
no such site separation.

With `reference_calibration = "auto"`, dopingflow automatically scans the
configured reference roots for simple binary oxides. Existing projects also
include `reference_structures/relaxed/refs` automatically, and missing
element/oxidation-state pairs can be supplemented from existing
`reference_structures/corrections/*/relaxed_calibration` structures, infers the nominal cation
oxidation state from stoichiometry under O2-, rejects short-O--O peroxide-like
references, and runs/reuses the same GPAW+Bader workflow. At least two reference
oxidation states for an element are required before the Bader calibration is
allowed to override the structural prior. The resulting fingerprints are cached
under `dft_oxidation/reference_calibration/` and reused across target
structures. Ambiguous matches remain explicitly marked as ambiguous rather than
being promoted to a calibrated state.

An optional
`reference_structures/oxidation_states/manifest.json` can provide explicit
references, oxidation states, k-point grids, and initial magnetic moments for
difficult/non-binary cases. Manual `bader_reference_file` entries remain
supported and override matching automatically generated fingerprints.

The lower-level GPAW electronic route can still be configured directly:

```toml
[oxidation.dft_electronic]
code = "gpaw"
output_root = "dft_oxidation"
execute = false
mode = "pw"
ecut_eV = 500.0
xc = "PBE"
kpts = [1, 1, 1]
gamma = true
smearing_eV = 0.05
convergence_density = 1e-5
spinpol = "auto"
```

The generated per-target GPAW directory can contain `oxidation.gpw`, `gpaw.txt`, `dos.csv`, `pdos_integrals.json`, `magnetic_moments.csv`, `electronic_summary.json`, `band_edge_analysis.json`, `band_edge_site_weights.csv`, `oxidation_state_suggestions.json`, and `oxidation_state_suggestions.csv`. Cutoff, k-point, spin, smearing, and convergence settings must be converged for the target chemistry.

The stage can analyze both selected vacancy-free parents and relaxed oxygen
vacancy structures. `[oxidation].target_include` can restrict a run to one or more
exact target IDs, safe IDs (`/` represented as `__`), or shell-style glob patterns.
This is especially useful before enabling expensive GPAW, Bader, Wannier, or EOS
execution. When valid same-element parent mapping is available it also reports
parent-relative changes.

Important interpretation rules are enforced in the implementation:

- Bader charges remain continuous descriptors and are never rounded directly into oxidation states. In `dft-auto`, they are used as supporting evidence together with local chemistry, band-edge localization, magnetic information when available, optional same-method reference fingerprints, and conditional Wannier descriptors.
- CHGNet magnetic moments are stored separately from inferred oxidation labels;
  unsupported or ambiguous sites remain unresolved.
- BERTOS is composition-token level and is never fabricated into site-resolved
  assignments.
- Static Wannier centers are descriptors. With ``execute = true``, the native
  GPAW/Wannier90 route can generate them automatically for an isolated,
  non-spin-polarized Gamma-only occupied manifold from an ``oxidation.gpw``
  that contains wavefunctions. It detects the occupied bands, uses Bloch phases
  as the initial gauge (no arbitrary atomic projection choice), writes the GPAW
  eigenvalue/overlap files, runs ``wannier90.x``, and parses ``*_centres.xyz``.
  Metallic, spin-polarized, multi-k, or entangled cases still require an explicit
  projection/disentanglement workflow. Formal DFT labels are accepted only from
  an explicitly validated EOS/charge-pumping result with a documented assignment
  procedure.
- New GPAW single-point calculations are opt-in: `execute = false` is the safe default.
  When enabled, dopingflow runs GPAW directly from the relaxed structure; Bader execution
  separately requires the free `bader` executable.

Outputs are written under `[oxidation].output_dir` and include
`oxidation_results.json`, `oxidation_sites.csv`, `oxidation_comparison.json`,
`dft_followup_candidates.json`, and `meta.json`.

See the complete seven configuration examples and method-specific caveats in
[`docs/source/methods/oxidation_states.rst`](docs/source/methods/oxidation_states.rst).

---

## Recommended smoke test before a production campaign

For the first run on a new machine/backend combination, temporarily reduce the
study to one composition and a tiny MC trajectory:

```toml
parent_include = ["Ti_2.5Sb_2.5"]
vacancy_counts = [1]
mc_max_steps = 20
mc_patience = 20
sample_max_saved = 10
topk_per_vacancy_count = 3
```

Run GRACE search, inspect the generated tree, then run MACE finalization. After
that handoff succeeds, restore the `[1, 2, 3, 4]` production profile and benchmark
roughly 1,000–5,000 GRACE MC steps on one 960-atom composition before estimating
the full campaign cost.

---

## Graphical user interface

Install and launch:

```bash
pip install -e ".[gui]"
streamlit run gui/app.py
```

In addition to the main Input Builder/Run/Results pages, Streamlit discovers
dedicated pages under `gui/pages/`, including:

- **Oxidation States** — configures structural/ML/DFT/combined strategies,
  individual methods, parent and oxygen-vacancy targets, TOSS-GNN/CHGNet/BERTOS
  settings, GPAW/Bader/Wannier/EOS analysis, and optional candidate-limited
  DFT follow-up. It can save `[oxidation]`, run `dopingflow oxidation`, and inspect
  the generated CSV/JSON results. GPAW and Bader execution remain behind explicit
  method-level and follow-up `execute` gates plus a GUI confirmation.
- **Staged Vacancy MC** — edits `parent_include`, `parent_pick`,
  `output_directory`, `vacancy_counts`, `supercell`, GRACE `mc_*` settings,
  production MC controls, and MACE finalization settings. Its defaults reflect
  the current `[1,2,3,4]`, 500k/105k, 1 meV research profile, while existing
  values in `input.toml` are preserved when present. It also builds and can
  execute separate `conda run` commands for the GRACE and MACE environments.
- **Vacancy M0/M1 Energy Correction** — configures application of an already
  fitted correction to vacancy thermodynamics.
- **Phase Diagram** — explores raw/corrected hull results and vacancy-resolved
  energy above hull.
- **Dopant Site Preference** — uses a structure-first results browser. Select one
  composition and one relaxed structure, then inspect dopant-pair geometry, local ordering,
  oxygen-vacancy relations, three-dopant motifs, and same-composition energetic trends in
  separate tabs. Controlled pair scans and ordering-MC results are also shown one pair/target
  at a time with a plain-language conclusion; raw global tables remain available only in an
  audit expander.
- **Oxidation States** — configures structural/ML/DFT oxidation analysis and provides a
  structure browser: select an analyzed parent or vacancy structure, choose a method,
  and inspect atom-by-atom oxidation states/descriptors. Results are also written per
  structure under ``06_oxidation/structures/<target_id>/``.

The staged GUI page explicitly warns that current top-k selection is performed
with GRACE before MACE finalization.

---

## Sequential workflow

For gradual composition-by-composition doping:

```bash
dopingflow sequential-run -c input.toml
```

This reuses the lowest-energy relaxed structure from each composition as the
base for the next composition.

---

## Logging

Logs are written below the project `logs/` directory. Use `--verbose` for more
detailed CLI output.

---

## Repository layout

```text
README.md
CHANGELOG.md
docs/
examples/
  vacancies/
gui/
  app.py
  vacancy_staged.py
  pages/
    Oxidation_States.py
    Vacancy_MC_Staged.py
    Vacancy_Energy_Correction.py
    Phase_Diagram.py
src/dopingflow/
  oxidation.py
  oxidation_structural.py
  oxidation_ml.py
  oxidation_dft.py
  vacancies.py
  vacancy_monte_carlo.py
  vacancy_mc_extensions.py
  vacancy_mc_staged.py
  vacancy_parent_selection_extensions.py
  vacancy_static_thermodynamics.py
tests/
```

---


### Wannier-center descriptor analysis

The GPAW/Wannier90 oxidation route can post-process an already completed
Wannier calculation with `execute = false`; it does not require Wannier90 to be
rerun.  It parses final Wannier spreads, associates centers with atoms using
periodic minimum-image distances, classifies atom-/bond-/multicenter geometry,
and flags configurable spread outliers.  It writes
`wannier_centres_analysis.csv`, `wannier_site_summary.csv`, and
`wannier_analysis.json`.  These outputs are electronic-structure descriptors,
not automatic formal oxidation-state assignments.

A vacancy-free structure is a complete standalone analysis target.  If matched
oxygen-vacancy structures are added later and both parent and vacancy are
analyzed with Wannier, parent-relative per-site descriptor changes are generated
then; vacancy data is not required up front.

## License

Proprietary and confidential.

© 2026 Kazem Zhour, RWTH Aachen University.

Unauthorized use, modification, or distribution is prohibited.

The native GPAW/Wannier90 adapter supports both the GPAW 25.7 `gpaw.wannier90` interface and the newer `gpaw.wannier.wannier90` interface.


### Electronic conductivity (optional)

Use `dopingflow conductivity -c input.toml --dry-run` to preview the same
parent/vacancy targets selected by the oxidation-style `source_root`,
vacancy toggles, and optional `target_include` filters, then run without
`--dry-run`. Enable `[conductivity].enabled = true`; see
[`examples/conductivity/input.toml`](examples/conductivity/input.toml) and the
[conductivity guide](docs/source/methods/conductivity.rst).

The GPAW + BoltzTraP2 backend reports **sigma/tau**, with optional explicitly
assumed-tau conductivity. It shares compatible, provenance-checked GPAW results
with oxidation analysis in either direction. Different structures/settings and
Gamma-only meshes are not silently reused for transport. The Streamlit **Electronic Conductivity** page intentionally mirrors the oxidation
stage wherever the concepts overlap: target/source controls, common GPAW labels and
configuration keys, TOML preview, save/run layout, command/last-run output, and the
per-structure results browser. The conductivity output tree also follows the same
`structures/<target_id>/...` pattern.
For Linux/Conda environments, install BoltzTraP2 from conda-forge **before**
installing the DopingFlow conductivity extra. This avoids pip trying to compile
BoltzTraP2 (and its bundled spglib backend) from source::

    conda activate dopingflow_gpaw
    conda install -c conda-forge boltztrap2=26.3.1
    pip install -e ".[conductivity]"

If the GUI dependencies are also needed in the same environment, use::

    pip install -e ".[gui,conductivity]"

GPAW and its PAW datasets should remain installed from conda-forge rather than
through this pip extra. A common symptom of attempting a source build of
BoltzTraP2 with pip is an error such as `No such file or directory: 'cmake'`.
Installing the conda-forge BoltzTraP2 package first is the recommended route.

Quick checks::

    python -c "import gpaw; print('GPAW:', gpaw.__version__)"
    python -c "import BoltzTraP2; print('BoltzTraP2 OK')"
    python -c "from dopingflow.conductivity import integrate_transport; print('DopingFlow conductivity OK')"

Band-like transport is assumed; polaron hopping and scattering lifetimes are not
calculated by this backend.

For screening, the primary GUI/reporting unit is **S cm⁻¹ fs⁻¹** for
`sigma/tau`; raw SI `S m⁻¹ s⁻¹` values remain in the JSON for reproducibility.
Each conductivity structure also reports a GPAW `band_gap_eV` extracted from
the same electronic structure and transport k mesh, together with the XC/source
metadata. This is separate from the optional ALIGNN-MBJ band-gap stage.

The optional `[conductivity.comparison]` workflow is **material-agnostic**:
users may choose any vacancy-free structure as a persistent conductivity reference.
For the current ATO study, **ATO with 5% Sb** is a project-specific benchmark, but
it is not hard-coded. The reference may live in another structure tree or be
supplied directly by POSCAR/CIF/candidate path. DopingFlow stores a fingerprinted
`references/.../reference.json` and reuses it while the geometry and
DFT/transport settings remain compatible.

Each compatible screened structure gets a `sigma/tau` ratio and percentage
change relative to the selected reference at matching temperature/carrier
conditions. The GUI also shows the reference trace average and its full 3x3
`sigma/tau` tensor. The comparison table accumulates compatible saved
per-structure results across runs; results with different fingerprinted settings
are excluded rather than silently mixed.

The normal Streamlit page keeps the same **Save settings / Run analysis** layout
as oxidation-state and dopant site-preference analysis. A reference-only CLI
utility remains available for advanced recovery/rebuild workflows:
`dopingflow conductivity -c input.toml --reference-only`.


---

## Staged surface screening and refinement

After selecting relaxed source structures, DopingFlow can scan surface orientations and
natural terminations before the later catalyst-interface stages. Dopant-depth labels only
describe where the original dopants lie after each slab cut.
The surface stage uses the same `source_root`, vacancy-free/O-vacancy toggles, and
optional `target_include` selectors as the oxidation/conductivity workflows.

The current SnO2 starting set is (110), (100), (101), and (001), but the Miller
list is fully configurable. The surface scan does not move dopants between sites;
it keeps one natural structure per termination and labels inherited dopant depths as
surface, subsurface, or bulk-like.

A fast calculator and a higher-fidelity calculator are configured independently.
For example, use GRACE for the broad screen and MACE MH-1 with the matpes_r2scan
head for refinement. Any M3GNet, UMA, MACE, GRACE, DPA4, or DPA4C calculator accepted by the
existing ML backend abstraction can be selected.

The surface workflow now generates **one structure per natural termination**.
Dopant atoms are never swapped to create artificial surface variants; labels such
as **In: surface | Sb: subsurface** only describe where the original dopants lie
after that slab cut. Refinement can select the best terminations globally or
independently for each Miller orientation, with exact manual include/exclude
overrides in the GUI. All successfully refined terminations are retained by default.

Run the stages in separate environments when needed:

    conda activate dopingflow-grace
    dopingflow surface-scan -c input.toml

    conda activate dopingflow-mace
    dopingflow surface-refine -c input.toml

Or, if both dependencies are available together:

    dopingflow surface -c input.toml

Each calculator evaluates its own periodic source reference. Screening and refinement
surface energies therefore never mix energies from different models. The simple
surface-energy ranking is applied only when the slab composition is proportional
to the selected source structure. Non-stoichiometric terminations are retained with an explicit
non-computable status rather than ranked using raw total energies.

Relative surface output paths are created inside the selected `source_root`; for example, `source_root = "vacancy-selected/structures-analysis"` with `outdir = "08_surfaces"` writes to `vacancy-selected/structures-analysis/08_surfaces`. Absolute output paths are unchanged.

See examples/surfaces/input.toml and docs/source/methods/surfaces.rst for the
complete configuration and interpretation notes. The Streamlit **Surface Screening**
page provides the same staged controls, separate-environment execution, surface-energy
ranking, orientation/termination-balanced selection, manual shortlist editing, and
per-surface structure browsing. The old Surface
editor in the main Input Builder now links to this dedicated page.

---

## Dopant leaching from selected surfaces

After the staged surface workflow, DopingFlow can remove exposed dopants one
site at a time and relax the resulting cation-vacancy slab:

    dopingflow leaching -c input.toml --dry-run
    dopingflow leaching -c input.toml

The primary structural descriptor is

    E_extract = E(slab-M) + mu_M(metal) - E(slab+M)

using a same-calculator elemental-metal reference. Compatible values from
`reference_structures/reference_energies.json` are reused; otherwise a missing
metal POSCAR can be evaluated and cached by the leaching stage.

An optional electrochemical extension combines `E_extract` with a
**user-supplied** `M^z+/M` standard reduction potential, ion activity, pH, and
SHE/RHE potential. DopingFlow intentionally does not hard-code aqueous species
or oxidation states because oxide dopants may dissolve as different
oxo/hydroxo/charge-state species.

Each result records the dopant's natural-cut zone and its zone in the relaxed surface (`surface`, `subsurface`, or `bulk`), together with its original atom index/coordinates and its depth from the selected surface.

A relative `outdir = "09_leaching"` is created inside the leaching/source parent root (inherited from `[surface].source_root` unless overridden). Outputs include the exact site preview,
`leaching_summary.csv`, a per-surface/per-dopant summary,
`leaching_potential_scan.csv`, and machine-readable JSON. The Streamlit
**Dopant Leaching** page provides the same configuration, dry-run preview,
execution, and result plots.

See `examples/leaching/input_snippet.toml` and
`docs/source/methods/leaching.rst` for the model assumptions and configuration.

### Separate calibration structures

In Input Builder → Energy correction, choose **directory** for either CCE or
the composition-based method. Set `[energy_correction].calibration_dir` to the
folder containing phase-matched POSCAR or CIF files. `corrections-fit` relaxes
them with the doped structures' `[relax]` settings. See the
[calibration guide](docs/source/methods/energy_corrections.rst).
The directory matcher checks the dataset phase against each POSCAR/CIF. It
ignores a curated MP ID when that ID's structure conflicts with the dataset phase
or the supplied geometry, and records a warning.


## DPA4 and DPA4C (DeePMD-kit)

Both are optional ASE energy/force/stress backends alongside M3GNet, UMA, MACE and GRACE. DPA4 prioritizes accuracy; DPA4C prioritizes throughput.

### Installation

Use a dedicated Python 3.11 environment. DPA4's stable runtime can be installed with `pip install -e ".[dpa4,gui]"`. For the complete DPA4C catalog and CPU compression, install a newer DeePMD build:

```bash
conda create -n dopingflow-dpa-dev python=3.11 pip -y
conda activate dopingflow-dpa-dev
python -m pip install -U pip
python -m pip install -e ".[dpa4c,gui]" --pre --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple
dp --version
dp --pt-expt freeze --help
```

Omit `gui` for headless jobs. If upgrading an existing DPA environment, clone it first if you need to keep stable v3.2.0. DeePMD-kit **3.2.1.dev92+ge5a334047** was used successfully to export all 40 CPU-compressed DPA4C archives. v3.2.0 rejects the paper models' fixed Gaussian basis (`gaussian/fix`) and lacks CPU compression and `freeze --compress`. A later compatible release may work; confirm that the freeze help lists `--compress` and test one model before production. Consult the [development installation instructions](https://github.com/deepmodeling/deepmd-kit/blob/master/doc/install/easy-install-dev.md) and hardware-specific upstream requirements.

### Download the pretrained checkpoints

```bash
python -m dopingflow.dpa_models --backend dpa4    # DPA4, HF cache
python -m dopingflow.dpa_models --backend dpa4c   # all 40 DPA4C originals + JSON
# Or download both:
python -m dopingflow.dpa_models --all
```

The DPA4 catalog discovers the published [DPA4-OMat24](https://huggingface.co/deepmodelingcommunity/DPA4-OMat24) weights. DPA4C uses the exact verified names in these two repositories, not the documentation-only DPA4C-OMat repository:

| Source / dataset | Sizes |
|---|---|
| [DPA4C-Paper](https://huggingface.co/OutisLi/DPA4C-Paper): OMat24, MatPES, NLH-OMat24, NLH-SiC, OMol25, Les-OMol25, Sog-OMol25 | Nano, Mini, Neo, Air, Plus (35) |
| [DPA4C-OMol](https://huggingface.co/deepmodelingcommunity/DPA4C-OMol): OMol25-100M-v20260820 | Nano, Mini, Neo, Air, Plus (5) |

The two molecular releases are kept distinct. The LMDB dataset is not needed for inference. Check upstream model licenses and training domains. OMat24 and MatPES are materials starting points; specialized SiC and molecular variants are not universal replacements for them. OMol models may require explicit charge/spin inputs; DopingFlow does not infer a molecule's charge or spin multiplicity automatically. Do not mix model families when subtracting energies.

DPA4 uses the Hugging Face cache (`HF_HOME` may point to shared storage). DPA4C uses this directory layout by default:

```text
~/ML_models/DPA4C/
  Paper/                  # 35 .pt and JSON pairs
  OMol25/                 # five .pt and JSON pairs
  Frozen/CPU/             # optional uncompressed .pt2
  Frozen/GPU/
  Compressed/CPU/         # compressed CPU .pt2
  Compressed/GPU/         # compressed CUDA .pt2
  Logs/CPU/               # export logs
  Logs/GPU/
```

If you already downloaded or exported models using this layout, DopingFlow detects and reuses them without downloading or converting again. Set `DOPINGFLOW_DPA4C_HOME` before launching the GUI or CLI to use a different local/shared directory. Manual download (equivalent for the currently verified catalog):

```bash
hf download OutisLi/DPA4C-Paper --include "*.pt" --include "*.json" --local-dir ~/ML_models/DPA4C/Paper
hf download deepmodelingcommunity/DPA4C-OMol --include "*.pt" --include "*.json" --local-dir ~/ML_models/DPA4C/OMol25
```

Original weights can also download on first use; bulk download fetches the JSON configurations too. Run `python -m dopingflow.dpa_models --list --backend dpa4c` to list the 40 original names.

### Prepare frozen and compressed models

Compression tabulates radial functions and exports an inference archive; it reduces computational work, not disk size, and does not retrain the model. Keep the originals. First prepare one model for the target device, then all:

```bash
# CPU: test one model
python -m dopingflow.dpa_models --prepare cpu --model DPA4C-Neo-OMat24
# CPU: all 40 (existing nonempty archives are skipped)
python -m dopingflow.dpa_models --prepare cpu --threads 4
# Optional: uncompressed frozen CPU versions
python -m dopingflow.dpa_models --prepare cpu --format frozen
# On a compatible CUDA machine, export for GPU instead
python -m dopingflow.dpa_models --prepare cuda --gpu-id 0
```

Preparation uses the current environment's DeePMD in separate subprocesses, `freeze --compress` for compressed exports, or plain freeze for uncompressed exports. It preserves original files, logs each conversion, and reports failures after processing the remaining models. `--force` regenerates existing archives; otherwise nonempty files are reused (presence is not an inference test). CPU and GPU exports are not interchangeable. Inference precision settings are kept at full float32 during export (TF32 and AMP disabled); four CPU threads are a starting point, not a performance optimum. The 40 CPU archives in the initial export occupied about 4.4 GiB; allow sufficient storage, including temporary exports. The latest upstream [freeze](https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/freeze.html), [compression](https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/compress.html), and [DPA4C](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4c.html) guides explain the deployment options.

Equivalent manual CPU preparation for one checkpoint:

```bash
cd ~/ML_models/DPA4C
mkdir -p Compressed/CPU
CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0 \
dp --pt-expt freeze -c Paper/DPA4C-Neo-OMat24.pt \
    -o Compressed/CPU/DPA4C-Neo-OMat24-compressed --compress
```

### Select in the GUI or TOML

Launch Streamlit in the same environment. Use the CLI commands above to download and prepare models. The **MLIP Benchmarking** page and all MLFF selectors list original checkpoints and available local CPU/CUDA frozen/compressed archives. Each MLFF section uses the same checkpoint dropdown. Select `dpa4c`, then an original model or a prepared entry labelled e.g. **DPA4C-Neo-OMat24 | compressed | CPU**. Only existing prepared files are offered, and the calculator's device must match the export. An existing input retains its saved alias even if the corresponding file is absent. There is no silent fallback to a different checkpoint. Custom local .pt or .pt2 files remain supported.

```toml
[scan]
backend = "dpa4c"
model = "dpa4c:compressed:cpu:DPA4C-Neo-OMat24"
task = ""
device = "cpu"
gpu_id = 0
```

For the original use `model = "DPA4C-Neo-OMat24"`; for a frozen archive use `dpa4c:frozen:cpu:DPA4C-Neo-OMat24`, or replace `cpu` with `cuda` for a matching GPU archive. DPA4 continues to use e.g. `backend = "dpa4"`, `model = "DPA4-Neo-OMat24-v20260805"`. Catalogued models are single-task; leave `task` empty. For a trusted custom multi-task checkpoint supply the exact task/head. DopingFlow automatically prepares suffix-preserving paths for Hugging Face symlinks.

For benchmarking, map DPA4C to a compatible development environment (for example `dopingflow-dpa-dev`), choose CPU or CUDA, then add the original and matching prepared variants as separate benchmark entries. Refresh checkpoint list in the mapped environment when needed.

The shared options apply to references, screening, relaxation, sequential doping, vacancies (independent MC search and finalization), site-preference pair scans and ordering MC, surface screening/refinement, segregation, surface-state/Pourbaix screening and leaching. Formation energies, phase diagrams and CCE/composition calibration use the resulting energies. Use identical checkpoints, heads and energy conventions for directly subtracted energies; regenerate references/calibration and affected outputs when switching model or deployment. Mixed search/refinement is allowed, but do not subtract energies across models. Prefer separate processes when changing DeePMD CPU/CUDA settings.

Bandgap, oxidation-state and electronic conductivity predictors remain separate methods. Validate element coverage and bulk, vacancy, slab, adsorbate and molecular energies before production: materials-only training does not guarantee accurate O2, H2, H2O or CO energies. Benchmark original vs compressed energy, forces, stress, relative defect energies and warmed-up runtime; export success alone is not evidence of accuracy or speedup.

See [DPA examples](examples/dpa_backends/README.md) and [documentation](docs/source/dpa_backends.rst) for all calculator sections.

## MLIP benchmarking and model selection

Compare MACE, GRACE, UMA, M3GNet, DPA4/DPA4C against DFT using separate existing Conda or Python virtual environments. See [the benchmark setup and example](examples/mlip_benchmark/README.md). Run `dopingflow mlip-benchmark -c benchmark.toml` or use the MLIP Benchmarking GUI page. Move selected models up/down to set the sequential order; peak worker RAM, sampled NVIDIA VRAM and PyTorch reserved VRAM are reported in summary files and plots. Existing valid DFT caches remain reusable; older ML runs must be evaluated once to populate memory metrics.


## GPAW DFT exchange-correlation functionals

The GUI provides an **XC functional** selector in MLIP Benchmarking,
Oxidation States (DFT automatic/electronic), Electronic Conductivity and
Surface Pourbaix DFT refinement. PBE is the default. Choose PBEsol, RPBE,
revPBE, LDA, BLYP, SCAN, r²SCAN, TPSS, M06-L, hybrid/nonlocal functionals,
or enter a custom GPAW/Libxc name or advanced XC dictionary.

For a new r²SCAN benchmark:

```toml
[mlip_benchmark.dft]
mode = "run"
backend = "gpaw"
environment = "dft"
xc = "r2SCAN" # equivalent to MGGA_X_R2SCAN+MGGA_C_R2SCAN
cutoff = 600
kpts = [4, 4, 4]
smearing = 0.05
```

Converge the cutoff and mesh; the values are examples. Use the same `xc` key
in `[oxidation.dft_auto]`, `[oxidation.dft_electronic]`,
`[conductivity.dft]` and `[surface_pourbaix.dft]`. Different XC functionals
produce distinct DFT cache identities; valid PBE caches remain reusable.
One functional is used per benchmark run. Imported labels are not converted
or verified by the XC selector; in hybrid mode their reference settings must
match the new calculations. Save separate output directories for complete
reports from different functionals.

Check `gpaw info` in the mapped environment. Meta-GGA and hybrid functionals
require compatible Libxc/PAW setups and may have property/mode limitations.
No silent fallback to PBE is performed. See
[the functional guide](docs/source/gpaw_functionals.rst) and
[GPAW XC documentation](https://gpaw.readthedocs.io/documentation/xc/functionals.html).

### Mixed molecular adsorption and surface Pourbaix diagrams

Install `pip install -e ".[molecular]"` for optional SMILES conformers.
The [Pd formic acid example](examples/surface_pourbaix/formic_acid.toml)
samples single and paired anchors, mixed counts and relaxed parent combinations.
Open **Molecule Preparation** to upload XYZ, MOL or SDF, or enter SMILES. Rank isolated conformers with MMFF94 or UFF, inspect numbered atoms in 3D, then save selected geometries and binding modes for **Surface Pourbaix**.
See the [method and reservoir conventions](docs/source/methods/surface_pourbaix.rst)
before interpreting the sampled minimum-energy coverage maps.

### Automatic adsorption search

Start in **Automatic Adsorption** with a molecule and prepared surfaces.
DopingFlow selects conformers, proposes binding atoms and site pairs, relaxes
placements and ranks distinct eligible structures. Optional single-H cleavage
keeps H on the slab. Inspect or download the recommended geometry, then use
**Surface Pourbaix → Coverage and coadsorption** to reuse retained motifs.
Manual Molecule Preparation remains optional.

See the [automatic Pd formic-acid example](examples/surface_pourbaix/automatic_adsorption.toml)
and [search and ranking conventions](docs/source/methods/surface_pourbaix.rst).
The example discovers your existing Pd surface results, then lets you select
the exact surfaces in the Automatic Adsorption page. Run
`dopingflow adsorption-search -c input.toml` before the Pourbaix stage.

Choose **DopingFlow**, **DockOnSurf**, **AdsorbML (FAIR-Chem placement)** or
**Hybrid** in Automatic Adsorption. The optional libraries generate starting
geometries. Your project calculator relaxes and ranks them. Install both with
`python -m dopingflow.placement_worker install` after installing the molecular extra.
Custom and Adaptive searches support larger budgets. For finite native and
DockOnSurf grids, preview Exhaustive mode before running it.
