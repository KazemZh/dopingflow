# Multi-environment MLIP benchmarking

Install Dopingflow in a controlling environment with the benchmark and GUI extras:
 
    pip install -e ".[benchmark,gui]"

Keep MACE, GRACE, UMA, M3GNet, DPA4/DPA4C and GPAW in their existing compatible environments. Workers load the source checkout from the controller, so do not need a separate Dopingflow installation, but need their own ASE and calculator dependencies. Use the existing backend installation instructions in the main README. Do not install all ML packages together.

Copy benchmark.toml to your project, adjust environment names and paths, supply benchmark.extxyz (or a directory of structures), then execute:

    dopingflow mlip-benchmark -c benchmark.toml --probe
    dopingflow mlip-benchmark -c benchmark.toml

Alternatively launch the usual Streamlit GUI and open MLIP Benchmarking (the first workflow page, above Phase Diagram). The page saves a separate TOML. Select CPU/GPU per model, add checkpoints and tasks, test environments and run. Conda is launched via conda run; a standard venv can use manager="venv" and python="/path/to/venv/bin/python". manager="current" uses the controller Python. CLI also accepts Conda prefix and conda_executable.

DFT import reads existing ASE-readable results (including labeled EXTXYZ, OUTCAR and vasprun.xml). Use dft.reference_file to match labels from a separate file/directory, using geometry, atom order, cell, PBC and initial magnetic moments/charges. Without reference_file inline labels are assumed to be DFT. Hybrid fills missing labels with GPAW PW; run ignores imported labels. Set XC, cutoff, k-points, smearing, spin and initial magnetic moments appropriately; validate convergence externally. GPAW execution currently requires fully periodic cells and uses one serial Python worker (not an MPI launcher). VASP/QE can be converted to labeled EXTXYZ. Do not mix DFT methods or energy conventions. Imported timing is not inferred.

Results include raw total energy errors (meV/atom), same-composition energy differences relative to the DFT-lowest configuration (excluding anchor from aggregate error), pooled force component MAE/RMSE, optional stress RMSE (GPa), timing, scaling, model coverage, Pareto analysis and interactive HTML plots. Relative energies are undefined for singleton compositions; no cross-composition formation-energy claim is made. DFT cold SCF timing and warm ML timing are clearly distinguished. CPU/GPU rankings are separate. Models with missing reference or prediction coverage are excluded from recommendations. No universal accuracy thresholds are implied.

Set category in EXTXYZ frame metadata to group by e.g. pristine/doped/vacancy. Scaling repeats the first benchmark structure and does not compute new DFT labels. Timings are sequential, use warm-up and repeated uncached evaluations, and include requested energy/force/stress work. Do not compare runs from different machines or thread settings. A backend can have its own numerical precision; MACE currently uses the existing float64 factory. Confirm GPU allocation and actual backend device from logs. Cache keys include job settings, geometry, environment metadata and source hashes; mutable remote checkpoint aliases and GPAW setup data changes are not fully fingerprinted, so disable resume after changing them. Do not run two controllers against the same output directory.

Output contains summary.csv/json, structures.csv, force_parity.csv, scaling.csv, pareto.json, status.json, dataset.json, DFT labels, per-worker logs/cache/metadata and plots. Individual failed workers do not stop other models. A probe loads calculators but does not prove element support or DFT convergence. Inspect status and logs; failed predictions can be retried.

This first release covers single-point benchmarking and scaling, not geometry optimization, vacancy/formation energies, parallel resource scheduling, automatic model application to other stages or full process-tree memory profiling.

The GUI's Auto-detect Conda environments button lists installed environment prefixes; copy the relevant name or prefix to each mapping. The CLI returns a nonzero exit status for incomplete predictions/references while preserving results. GPU timing requires correct device selection; the probe verifies visible CUDA availability for GPU workers, not actual utilization.

For a dataset with only one structure per composition, select `None` for the GUI energy requirement and use force accuracy; raw energy may be selected explicitly, with caution about model energy offsets. The GUI displays a suggested relaxation configuration without changing the existing workflow.

The Models and timing GUI has one reusable selection panel. Choose the model family first, select multiple checkpoints, and choose heads/tasks independently for each multi-head checkpoint. Choose a single CPU or CUDA device, then Add model. Every selected checkpoint/head combination is appended to the compact list. Duplicate configurations are skipped. Move up/down changes the exact execution order (including interleaved CPU/GPU entries); Remove deletes one listed configuration; Clear all models empties the list. Existing TOML entries load into the list, including older multi-device entries (displayed separately and regrouped on save). Refresh checkpoint list reads the catalog in the mapped environment for MACE/DPA; it does not download weights. Initial choices use workflow-known catalogs; checkpoint/head compatibility is validated by the worker. All 40 DPA4C originals are listed offline, with existing device-matched frozen/compressed exports. MACE and DPA support local checkpoints.

## Benchmark DPA4C deployment formats

Map the DPA4C environment to a compatible build such as the tested export environment `dopingflow-dpa-dev`. Use the main README to download and prepare archives; the benchmark does not compile them automatically. Select CPU and add the original `DPA4C-Neo-OMat24` and the prepared `DPA4C-Neo-OMat24 | compressed | CPU` as separate configurations. The latter saves as `dpa4c:compressed:cpu:DPA4C-Neo-OMat24`. For CUDA prepare separately on the target GPU and select CUDA. Refresh the catalog in the mapped environment if needed. The worker fingerprints the actual resolved DPA checkpoint for resume. The sample TOML contains commented example entries.


## Execution order and peak memory

Use the numbered rows and ↑ / ↓ buttons to reorder selected configurations. Save
configuration stores an optional `model_order` list of name/device pairs, so
reloading the TOML and running via CLI retain the order even for grouped legacy
multi-device entries. DFT references are still prepared first. Reordering alone
does not invalidate calculator or structure cache keys.

The summary CSV/JSON, GUI and exported charts report:

* `peak_ram_mib`: operating-system peak resident set size of the ML worker
  process, including initialization, warm-up, timed calls and scaling.
* `peak_gpu_mib`: peak observed NVIDIA compute-process VRAM (MiB), sampled
  with nvidia-smi approximately every 0.5 seconds, plus a final sample.
* `peak_torch_reserved_mib`: PyTorch CUDA allocator peak reserved memory
  when available; this is not total device memory.

These are process-level high-water marks, not model file sizes or incremental
allocations. CPU RSS excludes child processes; GPU polling can miss transient
peaks and may slightly perturb timings. Missing readings are null, not zero.
Per-structure/scaling fields are cumulative through that evaluation, not
independent per-size peaks. A summary takes the maximum of recorded results
(including reused results and scaling) and the current worker high-water mark.
A terminated worker may not write its final measurement. Linux and macOS
provide peak RSS; unsupported platforms may report it unavailable.

This update introduces a separate ML-only worker and cache fingerprint so older
ML predictions are recalculated once to obtain memory metrics. The original DFT
worker and its cache signature are unchanged; valid existing DFT caches can
still be reused. No extra memory-profiling package is required; NVIDIA GPU
sampling requires working nvidia-smi. Use the same hardware, threads, dataset
and execution conditions for comparable measurements.

## Selecting the DFT functional

In MLIP Benchmarking choose **GPAW XC functional** or set `xc` under `[mlip_benchmark.dft]`. PBE remains the default. For r²SCAN use `xc = "r2SCAN"` (equivalent to `MGGA_X_R2SCAN+MGGA_C_R2SCAN`) and `mode = "run"` for new DFT labels. One functional per run; changing the functional separates DFT cache identities. Imported labels are not changed or independently verified; hybrid-mode imported labels must match the new reference settings. Retain separate output directories for complete reports. See [GPAW functionals](../../docs/source/gpaw_functionals.rst) for Libxc/PAW requirements and custom choices.


## Reference-invariant energy benchmarking

In MLIP Benchmarking, select additional energy metrics. Relative energies are
always computed within identical atom-count/composition groups. Raw energy plots
are diagnostic and hidden by default in the GUI.

- **Aligned energy:** fit additive elemental offsets on a separate calibration
  structure dataset and evaluate the unchanged test set; exact geometry overlap
  is rejected. Include diverse independent compositions and more samples than
  elements. Avoid near-duplicate configurations across calibration and test.
- **Formation energy:** supply exactly one reference phase per element
  (e.g. Ce metal, O2). Each calculator evaluates the identical references.
- **Atomization/cohesive energy:** by default detect all elements in the test
  dataset and automatically generate one neutral isolated atom per element in
  a periodic cubic 20 Å box (adjustable). GPAW uses gamma-point sampling,
  spin polarization and Hund-rule initialization for generated atoms. This
  is a starting protocol, not proof of vacuum or electronic ground-state
  convergence. Manual atomic references preserve supplied initial moments.
  Cohesive energy is the negative of atomization energy per atom for periodic
  targets. Some ML models cannot support isolated atoms; no energies are invented.
  In import mode you may explicitly enable calculation of missing atomic DFT
  references only if the imported labels use compatible GPAW energy conventions
  and settings. Hybrid/run mode already evaluates missing references.
- **Vacancy/adsorption energy:** supply a CSV of balanced reactions, using
  filename:frame identifiers (or full dataset IDs). Each reaction has
  reaction_id, kind, structure_id, coefficient, normalize_by.
  E.g. defect + 0.5 O2 - pristine; normalize_by=1 for one vacancy.
  Adsorbed - clean - molecule; normalize_by=1 for one molecule.
  The user specifies physical reaction identity and normalization.
- Per-atom metrics use meV/atom; reaction metrics use meV/vacancy or
  meV/molecule. The summary includes coverage, and incomplete optional metrics
  do not qualify for recommendations. Detailed values are in energy_details.csv;
  reference/fit diagnostics are in energy_diagnostics.json.

In import mode supply DFT energies and forces in the auxiliary files or the
separate DFT reference dataset. In run/hybrid mode GPAW computes missing labels;
the current GPAW runner requires periodic cells (use appropriate vacuum boxes
for atoms and molecules). Use consistent XC and converged numerical settings.
Auxiliary structures are excluded from target timing and force statistics,
though total worker memory still includes them.


### Verify the execution dataset before running

Select energy metrics using the checkboxes near **Run benchmark**. Each choice is
committed immediately; atomization is initially checked for new GUI configurations
without a saved metric selection, and saved choices are respected. **Preview dataset**
submits the exact energy settings and writes benchmark_plan.json without starting
any DFT or ML calculators. It shows the resolved TOML and controller source paths,
selected metrics and target/auxiliary structures. For Pd24CO with automatic
atomization, expect one target and three isolated atomic references (C, O, Pd).
The run submits the same configuration snapshot; a missing required metric or
incomplete automatic atomic reference inventory raises an error before launching.

CLI equivalent (from the directory containing the chosen benchmark TOML):

    dopingflow mlip-benchmark -c benchmark.toml --prepare-only --require-energy-metric atomization

Remove --prepare-only to run. The guard prevents accidental runs with the selected
metric missing. Preview does not overwrite existing calculation results or caches.

To request atomization, check **Atomization energy** and use the standard
**Preview dataset** or **Run benchmark** button. For an explicit command-line
override even if the TOML contains an empty selection, use:

    dopingflow mlip-benchmark -c benchmark.toml --atomization --prepare-only
    dopingflow mlip-benchmark -c benchmark.toml --atomization

The CLI override uses automatic reference generation and does not edit the source TOML.

The GUI displays calculation coverage first, followed by available energy
accuracy plots (each MAE followed by its parity plot), then force and stress
accuracy, computational performance, and memory. Raw energy diagnostics remain optional.
Summary tables, recommendations and worker logs are below the plots.
