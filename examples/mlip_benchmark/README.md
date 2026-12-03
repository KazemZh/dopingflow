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

This first release covers single-point benchmarking and scaling, not geometry optimization, vacancy/formation energies, parallel resource scheduling, automatic model application to other stages or memory profiling.

The GUI's Auto-detect Conda environments button lists installed environment prefixes; copy the relevant name or prefix to each mapping. The CLI returns a nonzero exit status for incomplete predictions/references while preserving results. GPU timing requires correct device selection; the probe verifies visible CUDA availability for GPU workers, not actual utilization.

For a dataset with only one structure per composition, select `None` for the GUI energy requirement and use force accuracy; raw energy may be selected explicitly, with caution about model energy offsets. The GUI displays a suggested relaxation configuration without changing the existing workflow.

The Models and timing GUI has one reusable selection panel. Choose the model family first, select multiple checkpoints, and choose heads/tasks independently for each multi-head checkpoint. Choose a single CPU or CUDA device, then Add model. Every selected checkpoint/head combination is appended to the compact list. Duplicate configurations are skipped. Remove deletes one listed configuration; Clear all models empties the list. Existing TOML entries load into the list, including older multi-device entries (displayed separately and regrouped on save). Refresh checkpoint list reads the catalog in the mapped environment for MACE/DPA; it does not download weights. Initial choices use workflow-known catalogs; checkpoint/head compatibility is validated by the worker. All 40 DPA4C originals are listed offline, with existing device-matched frozen/compressed exports. MACE and DPA support local checkpoints.

## Benchmark DPA4C deployment formats

Map the DPA4C environment to a compatible build such as the tested export environment `dopingflow-dpa-dev`. Use the main README to download and prepare archives; the benchmark does not compile them automatically. Select CPU and add the original `DPA4C-Neo-OMat24` and the prepared `DPA4C-Neo-OMat24 | compressed | CPU` as separate configurations. The latter saves as `dpa4c:compressed:cpu:DPA4C-Neo-OMat24`. For CUDA prepare separately on the target GPU and select CUDA. Refresh the catalog in the mapped environment if needed. The worker fingerprints the actual resolved DPA checkpoint for resume. The sample TOML contains commented example entries.
