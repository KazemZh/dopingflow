# Fixed-geometry GPAW validation

This standalone, reusable static electronic-structure job workflow accepts any
periodic ASE-readable structure, with GPAW as its backend. The default XC is
r2SCAN via Libxc, overridable using `--xc`. This is a screening calculation,
not an ionic relaxation and not an automatically converged DFT protocol.
The existing production DFT and ML workflows are unchanged.

## Prepare a structure

```bash
python -m dopingflow.gpaw_sp_validation prepare-structure \
    --structure POSCAR --out static_test --ecut 400 --kpts 1 1 1
```

The input must have a periodic cell; molecular calculations need an adequate
vacuum box. Initial magnetic moments are inherited from the input if present.
Choose `--triplet` for a molecular O2 triplet. The default 32-atom preparation
limit prevents unintended large jobs. Raise it only after evaluating resources.

## Prepare reference jobs

```bash
python -m dopingflow.gpaw_sp_validation prepare-refs \
    --references reference_structures/reference_energies.json \
    --phase ELEMENT_REFERENCE_NAME --phase COMPOUND_REFERENCE_NAME \
    --out reference_pilot --ecut 400 --kpts 1 1 1
```

Replace the phase names with the exact reference keys of your own project.
Repeat `--phase` as needed, and optionally supply `--magmom ELEMENT=MOMENT`
(repeatable) for atomic magnetic seeds. Elemental reference identities and
structure hashes are validated. Choose exactly one elemental reference per
element for later formation-energy comparison. There are no material-specific
phase defaults or project-specific paths.

Use a GPAW environment with compatible PAW data, Libxc and MPI. Verify actual
XC support rather than assuming it from a package version. For example:

```bash
RUNNER=$(python -c 'from dopingflow import gpaw_sp_validation as m; print(m.__file__)')
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 8 gpaw python "$RUNNER" run --job static_test --max-atoms 32
```

Adapt the launcher to your system. For reference jobs run once per phase
folder. No ionic optimizer, automatic functional fallback, or large wavefunction
file is used. Converged results are reusable with unchanged input hashes. Failed
logs are retained; after inspection use `--retry`. The output gives the static
energy, maximum force, magnetic moments, software versions and available PAW
fingerprints. If all elemental references and compounds have run, collect:

```bash
python -m dopingflow.gpaw_sp_validation collect-refs --out reference_pilot
```

Formation-energy differences are calculated independently for each backend;
absolute total energies are not compared. The reference set should use one
consistent backend and calculation protocol. GPAW comparisons check version,
XC and PAW fingerprint compatibility. Converge cutoff, sampling, spin states,
PAW choice and numerical thresholds for quantitative work. The results are
screening diagnostics and are not automatically used to fit or activate any
energy corrections.
