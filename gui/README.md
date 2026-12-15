# dopingflow GUI (Streamlit)

This folder contains the Streamlit-based graphical user interface for **dopingflow**.
The GUI is optional; the CLI remains the primary interface for scripted and HPC
workflows.

The GUI supports interactive `input.toml` editing, workflow execution, log
inspection, structure viewing, phase-diagram analysis, vacancy thermodynamics,
and the staged GRACE → MACE Monte Carlo vacancy workflow.

---

## Installation

Install the GUI extra from the project root:

```bash
pip install -e ".[gui]"
```

Install other extras only in the environments that need them. In particular,
the staged vacancy workflow is designed for **separate GRACE and MACE
environments**:

```bash
conda create -n dopingflow-grace python=3.11 pip -y
conda activate dopingflow-grace
pip install -e ".[grace,gui]"

conda create -n dopingflow-mace python=3.11 pip -y
conda activate dopingflow-mace
pip install -e ".[mace,gui]"
```

Both environments may point to the same editable checkout. If experimental
formation-energy correction or oxygen-reference calibration uses the curated
dataset, install the `corrections` extra in the environment that performs that
analysis.

---

In the Input Builder, open **Energy correction (optional)** and enable the
correction. Select **CCE (coordination-corrected enthalpies)** and enter
comma-separated oxidation states such as `Sn4+, Sb3+, Sb5+`. Save the input
and run **corrections-fit** after building the reference energies.

## Launching the GUI

From the repository/project root:

```bash
streamlit run gui/app.py
```

Streamlit also discovers the dedicated pages under `gui/pages/`.

The sidebar order follows the scientific workflow rather than alphabetical filename order:

1. Phase Diagram
2. Vacancy MC Staged
3. Vacancy Energy Correction
4. Dopant Site Preference
5. Oxidation States
6. Electronic Conductivity
7. Surface Screening
8. Surface Segregation MC
9. Surface Pourbaix
10. Dopant Leaching

Numeric filename prefixes are used only to control Streamlit ordering; they are not shown in the page labels.

---

## Main app pages

### Input Builder

The main Input Builder edits the normal project-wide `input.toml` sections,
including:

- structure and doping setup;
- references, scan, relax, filter, bandgap, formation, and phase diagram;
- the ordinary one-process `[vacancies]` controls;
- vacancy oxygen-reference and thermodynamic settings;
- optional fitted solid-energy correction controls.

The ordinary vacancy panel remains useful for symmetry enumeration and for
Monte Carlo when every requested backend is available in one Python
environment.

### Run

Runs ordinary workflow stages and monitors logs. Large HPC campaigns are still
better launched from the CLI or scheduler.

### Results Explorer

Loads the main results database, phase-diagram outputs, and vacancy-analysis
files. It distinguishes closed-system energy above hull from oxygen-open vacancy
thermodynamics and can display the compact vacancy free-energy / T-pO2 outputs.

### Structure Viewer

Provides interactive inspection of generated, relaxed, and vacancy-containing
structures.

All atomic-structure views now share the implementation in `gui/view_structure.py`.
Bulk candidates, vacancy structures, surface screening, Surface Pourbaix
before/after comparisons, and dopant-leaching site environments therefore use
the same element palette, white background, sphere/stick styling, atom hover
labels, coordinate axes, and optional simulation-cell display. Surface views
mark the exposed direction using the true slab normal `a × b` rather than
assuming Cartesian `z`.

The default palette lives in `DEFAULT_ELEMENT_COLORS`, and pages use the shared
`structure_viewer_controls(...)` helper so paired structures keep identical
element colors while users can adjust colors, atom size, bond thickness, hover,
axes, and cell display.
---

## Staged Vacancy MC page

`gui/pages/2_Vacancy_MC_Staged.py` is the dedicated interface for the current
large-supercell GRACE-search/MACE-finalization workflow.

It exposes the staged controls that are intentionally not overloaded into the
ordinary Input Builder:

```toml
[vacancies]
parent_source = "directory"
parent_directory = "vacancy-selected"
parent_include = ["Ti_2.5Sb_2.5", "Ti_2.5Sb_5"]
parent_pick = "lowest_energy"
output_directory = "vacancy-mc-grace-mace"

search_method = "monte-carlo"
vacancy_counts = [1, 2]
supercell = [2, 2, 2]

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
mc_max_steps = 200000
mc_patience = 100000
mc_improvement_tolerance_eV = 1.0e-5
mc_energy_window_eV = 1.0
mc_cation_move_weight = 0.5
mc_vacancy_move_weight = 0.5
sample_seed = 42
sample_max_saved = 100

backend = "mace"
model = "mh-1"
task = "matpes_r2scan"
device = "cuda"
gpu_id = 0
topk_per_vacancy_count = 20
optimizer = "bfgs"
fmax = 0.05
max_steps = 300
```

The page also builds separate `conda run` commands for the two environments and
can execute them directly:

```bash
conda run -n dopingflow-grace dopingflow vacancies-mc-search -c input.toml --verbose
conda run -n dopingflow-mace  dopingflow vacancies-finalize  -c input.toml --verbose
```

The same `input.toml` and `output_directory` are used for both stages, so the
MACE finalize process continues from the GRACE archive and
`selected_candidates.txt` files written by Stage 1.

### Parent selection semantics

`parent_include` accepts composition labels independent of common element order
and decimal/`p` notation. For example, `Ti_2.5Sb_5`, `Ti2p5_Sb5`, and
`Sb5_Ti2p5` select the same composition. A selector containing `/`, such as
`Sb5_Ti2p5/candidate_003`, is treated as an exact parent ID.

`parent_pick = "lowest_energy"` keeps the first selected parent for each
composition. DopingFlow filtering writes `selected_candidates.txt` in ascending
relaxed-energy order, so this corresponds to the lowest-energy filtered parent.
Use `parent_pick = "all"` to keep every selected parent.

`output_directory` mirrors selected parent IDs into a dedicated staged result
tree while leaving the source parent calculations untouched.

### Monte Carlo schedule note

`mc_max_steps` is the total trajectory length; the hot hold and cooling ramp are
part of this number. In `combined`/`converged` mode the no-improvement patience
counter is active from step 1. If the full annealing schedule must be reached,
set

```text
mc_patience > mc_annealing_hold_steps + mc_annealing_steps
```

The page uses 200,000 maximum steps and 100,000 patience as a
production-oriented **starting point** for the present 2×2×2 / 960-atom coupled
occupation study. These values are not a universal convergence guarantee.

### Current GRACE → MACE selection limitation

The current staged path is:

```text
GRACE archive
    → GRACE ranking
    → GRACE top-k
    → MACE single point on GRACE-selected candidates
    → MACE relaxation
    → MACE relaxed-energy reranking
```

MACE does not yet rescore every archived GRACE candidate before the relaxation
top-k is chosen. The GUI therefore displays this limitation explicitly. Validate
GRACE/MACE ranking agreement on a smaller representative archive before a very
large production campaign.

---

## Phase Diagram page

`gui/pages/1_Phase_Diagram.py` is the dedicated phase-stability interface. It can
read the ordinary phase-diagram outputs and `vacancy_energy_above_hull.csv`,
switch between raw/corrected hulls when available, and plot vacancy-resolved
closed-system energy above hull.

A lower vacancy-containing energy above hull means the oxygen-deficient
composition is closer to its **closed-system decomposition hull**. This is not
the same quantity as a vacancy formation free energy and is not an oxygen-open
grand-potential hull.

---

## Vacancy energy-correction page

`gui/pages/3_Vacancy_Energy_Correction.py` controls whether an already fitted,
backend-compatible solid-energy correction is reused inside vacancy
thermodynamics. It preserves raw values and validates provenance.

When a fitted solid-energy correction is active, keep the oxygen reservoir on a
raw same-backend mode such as `reference_file` or `same_calculator`. Do not
combine it with the experimental `global` or `chemistry-specific`
oxygen-reference calibration path.

---

## Surface Screening page

Under **Surface orientations and slab construction**, enter a bulk POSCAR or CIF, choose Miller facets and set the two in-plane repeats. Save and screen the facets, then open **Surface Pourbaix** to compare adsorbate coverages.

`gui/pages/7_Surface_Screening.py` is the dedicated interface for the staged
surface workflow. Surface controls are intentionally no longer duplicated in
the main Input Builder; its Surface expander now links to this page and preserves
the existing `[surface]` section unchanged.

The page provides:

- conductivity-style `source_root`, vacancy-free/O-vacancy toggles, and optional target selectors;
- explicit low-index facets or automatic symmetrically distinct Miller indices;
- termination and slab-size/vacuum controls;
- natural surface/subsurface/bulk labels for dopant positions inherited from each slab cut;
- fixed middle/bottom slab regions during relaxation;
- independent fast-screen and higher-fidelity refinement calculators;
- direct execution in the current environment or separate named Conda environments;
- screening/refinement TOML preview and selected-structure preview;
- surface-energy ranking with global or per-orientation termination selection;
- per-surface structure browsing with the 3D structure viewer;
- raw screen, shortlist, refinement, and final-shortlist tables.

A common split-environment setup is:

```bash
conda activate dopingflow-grace
streamlit run gui/app.py
```

Then select **Current environment** on the Surface Screening page to run
`surface-scan`. For refinement, either launch the GUI from the MACE environment
or select **Named Conda environments** and provide the MACE environment name.

The surface stage creates one structure per natural termination. Dopants are not
moved or swapped. Their inherited positions are labeled as surface, subsurface, or
bulk-like. Refinement can use the global best terminations or a different number
of terminations for each Miller orientation, and an editable checkbox table allows
exact terminations to be added or removed manually. All refined terminations are
kept by default.

---

## Surface Segregation MC page

`gui/pages/7_Surface_Segregation.py` is the finite-temperature segregation interface.
It reads the natural surface tables, lets the user check exact terminations, and runs
fixed-composition host↔dopant Metropolis swaps with the selected MLFF.

Results include site-occupancy and depth-zone heat maps, site-normalized enrichment,
effective ΔGseg relative to bulk, site PMFs, energy/zone convergence traces, and
per-dopant swap acceptance statistics. Progress is streamed into the page while the
MC command runs.

The MLFF editor is backend-aware: switching backend also switches the associated
model/task controls. M3GNet uses its default model without a head; GRACE exposes
only GRACE checkpoints; DPA4/DPA4C expose catalogued original checkpoints, available device-specific DPA4C exports, automatic single-task head or custom paths; UMA exposes UMA model + task; and MACE exposes the MACE
model catalogue or a custom checkpoint, with the head field enabled only where
relevant. Backend-specific model/task values are not reused across backends.

---

## Surface Pourbaix page

Under **Adsorbates and mixtures**, select saved species or add common coadsorbates.
Every species in count mode participates in the same search. Enter positive counts per
slab and optional limits on the number of species and molecules present together.
One molecule is included by the GUI for parent generation. Zero is implicit.
Direct placements expose binding atoms, sites, heights and orientations. For ranked
motifs change these upstream and rerun Automatic Adsorption.

For HCOOH on Pd, select HCOOH, H and OH with one of each and leave limits at zero.
This requests three individual states, three pairs and one triple plus clean per slab,
before placement and relaxation. H and OH use water and the computational hydrogen
electrode (CHE). To model formate against the acid, add prepared formate and choose
**Share reservoir with HCOOH**. Use **Dry run** to review requested versus generated
compositions and inspect the completed ML report for missing eligible states.
Existing percentage families and lattice protonation run separately. Disable
duplicated legacy families when moving species into the mixture list.

## Dopant Leaching page

`gui/pages/10_Dopant_Leaching.py` prefers the stable Surface-Pourbaix hand-off
table when `source_mode = "auto"` and exposes:

- exact surface/target filtering and surface/subsurface/bulk site selection;
- a dry-run table of every dopant atom that will be removed;
- reuse of compatible surface parent energies and metal-reference energies;
- relaxation of the dopant-removed slab with the configured MLFF;
- optional user-supplied aqueous oxidation state, species, standard potential,
  activity, pH, and SHE/RHE operating potentials;
- extraction-energy, per-surface summary, and potential-scan result views.

The page deliberately leaves the electrochemical extension incomplete when no
validated redox reference is supplied rather than inventing aqueous speciation.

---


## Development and tests

Relevant files are:

```text
gui/
├── app.py
├── gui_config.py
├── vacancy_staged.py
├── phase_diagram_plots.py
├── vacancy_thermo_plots.py
├── pages/
│   ├── 1_Phase_Diagram.py
│   ├── 2_Vacancy_MC_Staged.py
│   ├── 3_Vacancy_Energy_Correction.py
│   ├── 4_Dopant_Site_Preference.py
│   ├── 5_Oxidation_States.py
│   ├── 6_Electronic_Conductivity.py
│   ├── 7_Surface_Screening.py
│   ├── 7_Surface_Segregation.py
│   ├── 8_Molecule_Preparation.py
│   ├── 9_Automatic_Adsorption.py
│   ├── 9_Surface_Pourbaix.py
│   └── 10_Dopant_Leaching.py
├── io_project.py
└── view_structure.py
```

Focused tests cover the staged vacancy, surface screening, surface-segregation, Surface-Pourbaix, and leaching workflows. The surface CI also
compiles the main app plus the dedicated Surface Screening, Surface Segregation, Surface Pourbaix, and Dopant Leaching pages, while the documentation
workflows keep the Sphinx guides synchronized.

---

## Notes

- The GUI reads/writes the same `input.toml` as the CLI.
- Large workflows should normally be launched from CLI/HPC after validating the
  configuration in the GUI.
- The staged GUI does not require GRACE and MACE to be importable in the same
  Python process; it uses separate environment commands.
- Phase-diagram conclusions are only as complete as the competing phases
  supplied to the calculation.

© 2026 Kazem Zhour


## DPA4 / DPA4C in the GUI

Use a compatible environment (the complete DPA4C CPU export was tested with
DeePMD-kit 3.2.1.dev92+ge5a334047). From the repository root:

```bash
python -m pip install -e ".[dpa4c,gui]" --pre --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple
python -m dopingflow.dpa_models --all
python -m dopingflow.dpa_models --prepare cpu
```

For stable DPA4 only, install `.[dpa4,gui]` and use `--backend dpa4`.
Restart Streamlit after pulling. Use the CLI commands above to download and
prepare DPA4C originals. The MLIP Benchmarking page and all MLFF selectors
show catalog originals and available CPU/CUDA exports.
Existing files under `~/ML_models/DPA4C/Paper`, `OMol25`,
`Frozen/CPU`, `Frozen/GPU`, `Compressed/CPU` and `Compressed/GPU`
are detected; no duplicate download or export is needed. Set
`DOPINGFLOW_DPA4C_HOME` before launching GUI/CLI for a different root.
Use the same root in the GUI and separately launched jobs. CPU and CUDA exports must
match the selected calculator device. Existing nonempty archives are
reused unless regeneration is selected.

Select `dpa4c` and a model entry such as
`DPA4C-Neo-OMat24 | compressed | CPU`. The saved model value is
`dpa4c:compressed:cpu:DPA4C-Neo-OMat24`; originals use their plain name.
This applies to Input Builder references/scan/relax/vacancies, Staged Vacancy
MC search/finalization, Dopant Site Preference pair/ordering MC,
Surface Screening/Refinement, Surface Segregation, Surface Pourbaix screening,
and Dopant Leaching. The same selection automatically applies to workflows
using these settings, including sequential doping and reference/calibration
calculations. No prepared archive is silently replaced with a different model.
Custom checkpoint paths and task/head selection remain available.

Electronic-property predictors remain independent. Check the original training
domain (especially molecular charge/spin and specialized SiC weights),
upstream licenses, and the numerical accuracy and speed of prepared archives.
Use the same checkpoint and deployment for energy differences and corrections.
See the [main README](../README.md#dpa4-and-dpa4c-deepmd-kit) for direct
download, preparation, and TOML commands.

In MLIP Benchmarking, map DPA4C to a compatible development environment (e.g. `dopingflow-dpa-dev`), choose the execution device, refresh the checkpoint list if necessary and add original/compressed models separately. Device-qualified archives are limited to the matching device. The existing multi-environment benchmark workflow is retained.

The MLIP Benchmarking selected-model list includes numbered rows and move-up/down controls; save/run preserves the exact order. Results show peak worker RAM (MiB), sampled NVIDIA VRAM (MiB), and PyTorch peak reserved VRAM when available, with summary and scaling plots. GPU sampling may miss transient peaks; null means unavailable. Existing valid DFT caches are preserved. See [benchmark documentation](../examples/mlip_benchmark/README.md) for measurement definitions.

## GPAW functional selection

Use the shared **XC functional** dropdown in MLIP Benchmarking, DFT oxidation (automatic/electronic), Electronic Conductivity and Surface Pourbaix optional DFT refinement. PBE remains the default. Select r²SCAN, SCAN or another supported preset, or enter a custom GPAW/Libxc string or JSON dictionary. The selection is saved as `xc`. Imported benchmark reference labels are not changed; verify their settings before hybrid calculations. See [the GPAW functional guide](../docs/source/gpaw_functionals.rst) for requirements and cache behavior.

## Molecule Preparation

Install `pip install -e ".[molecular]"` in the GUI environment. Open Molecule Preparation, select the project root, prepare and save each species, then open Automatic Adsorption. Choose a saved species and leave Saved ensemble selected to reuse all selected conformers. Run each species on the same slabs and face before setting counts in Surface Pourbaix → Adsorbates and mixtures. Copy the generated molecular_conformers folder with input.toml when moving projects. See the [method guide](../docs/source/methods/surface_pourbaix.rst).

## Automatic Adsorption

For routine searches start here. Supply a molecule, verify the surfaces and
calculator, then run. Inspect ranked structures and download POSCAR files.
Use Surface Pourbaix for coverage, reservoirs and potential/pH settings.
The separate Molecule Preparation page provides manual overrides.

Choose a generator in Automatic Adsorption. DopingFlow works by default.
For DockOnSurf, AdsorbML placement or Hybrid, run
`python -m dopingflow.placement_worker install` once in the project environment
and refresh the page. Select Saved ensemble to compare generators on the
same conformers. Advanced search settings contains the optional grid and
convergence controls. See Search convergence beneath the ranked results.

### Independent energy correction

Open **Energy Correction** to fit M0/M1/CCE using compatible references, select experimental data, import stored energies or evaluate missing energies via SPC. This page coexists with MLIP Benchmarking, Molecule Preparation and Automatic Adsorption.
