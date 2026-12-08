# Staged surface screening example

This example takes selected relaxed source structures (vacancy-free parents and, optionally, oxygen-vacancy structures) and performs:

1. low-index slab generation;
2. termination enumeration;
3. natural labeling of where the original dopants lie in each generated termination;
4. fast MLFF screening and relaxation;
5. surface-energy ranking using the periodic source reference evaluated with the **same calculator**;
6. optional refinement of the screening shortlist with a second MLFF.

For the current SnO2/ATO study the default starting facets are (110), (100), (101), and (001). They are configurable and are not hard-coded into the workflow.

## Separate GRACE and MACE environments

The two stages can be run in separate environments:

    conda activate dopingflow-grace
    dopingflow surface-scan -c examples/surfaces/input.toml

    conda activate dopingflow-mace
    dopingflow surface-refine -c examples/surfaces/input.toml

If both calculator dependencies are available in one environment, run both with:

    dopingflow surface -c examples/surfaces/input.toml

## Main outputs

The default output directory is `08_surfaces/`.

- `surface_screen_summary.csv`: every generated natural termination and its dopant-depth label.
- `surface_screen_selected.csv`: top screening candidates per selected source structure.
- `surface_refine_summary.csv`: second-model results for the shortlist.
- `surface_final_selected.csv`: final top-k after refinement.

Only slabs whose composition is proportional to their periodic source structure receive the simple
`(E_slab - n E_bulk)/(2A)` surface-energy ranking. Non-stoichiometric terminations are
kept in the summary with an explicit non-computable status instead of being compared
by raw total energy.

The current co-dopant-depth scan relocates one representative atom of each selected
dopant species while preserving the total composition. It is a controlled screening
of depth preferences, not an exhaustive enumeration of every same-species dopant
permutation.

## Structure selection

Surface screening uses the same target-selection convention as Electronic Conductivity
and Oxidation States:

```toml
[surface]
source_root = "vacancy-selected"
include_vacancy_free = true
include_oxygen_vacancies = false
target_include = []
```

Set `include_oxygen_vacancies = true` to also expose relaxed O-vacancy
structures listed in `vacancies_database.json`. Use `target_include` for exact
IDs or wildcards when only selected parents/vacancy structures should be scanned.

## Refinement shortlist strategy

There is one screened structure per natural termination.

- `selection_mode = "global"`: choose the best N terminations overall.
- `selection_mode = "per_orientation"`: choose the best terminations separately for each Miller orientation.

In per-orientation mode the number of terminations can be different for (100),
(110), (101), (001), etc. The GUI also allows exact terminations to be checked
or unchecked manually after screening.

No dopant atoms are swapped to create additional surface structures. Labels such
as `In: surface | Sb: subsurface` describe positions inherited naturally from
the slab cut.

All successfully refined terminations are kept by default.


For DPA4 or DPA4C calculator settings, see [the DeePMD configuration examples](../dpa_backends/README.md). Choose a catalogued original model (automatic download), a prepared DPA4C deployment alias such as `dpa4c:compressed:cpu:DPA4C-Neo-OMat24` with `device = "cpu"`, or a matching custom checkpoint and preserve consistent energy references.
