Dopant leaching from selected surfaces
======================================

The leaching stage runs after :doc:`surface_pourbaix` when that stage is enabled.
With ``source_mode = "auto"``, electrochemically stable intact-surface states are
preferred; older selected/refined clean-surface tables remain a fallback. Leaching
then removes exposed dopant atoms, relaxes the dopant-vacancy slab, and
reports a thermodynamic leaching descriptor while preserving the full surface
provenance (bulk target, vacancy state, Miller index, termination, variant,
dopant, and atom index).

This is a thermodynamic dissolution-screening stage. It is not a kinetic
dissolution-rate simulation. The upstream Surface-Pourbaix stage determines the
intact-surface O/H termination; the optional protonation model below is a different
post-leaching local compensation search around the newly removed dopant.

Metal-referenced extraction energy
----------------------------------

For one surface dopant atom `M`, DopingFlow evaluates

.. math::

   E_\mathrm{extract}
   = E_{\mathrm{slab-M}} + \mu_M^\mathrm{metal}
   - E_{\mathrm{slab+M}}.

The dopant-removed slab is relaxed unless `relax_removed_surface = false`.
A larger positive `E_extract` means stronger retention of the dopant against
this neutral, elemental-metal-referenced extraction reaction. Lower values mean
a more weakly retained surface dopant.

The metal chemical potential is resolved in this order:

* `manual_metal_chemical_potentials_eV` in `[leaching]`;
* a compatible metal entry in
  `reference_structures/reference_energies.json`;
* an on-demand calculation of
  `reference_structures/metals/<element>.POSCAR` with the same leaching
  calculator when `compute_missing_metal_references = true`.

A cached reference is reused only when backend/model/task provenance matches.

Optional electrochemical dissolution potential
-----------------------------------------------

A surface-alloy dissolution treatment can reference the surface binding
correction to the pure-metal dissolution potential. This idea follows the
first-principles surface-alloy approach of Greeley and Nørskov
(Electrochimica Acta 52, 5829-5836, 2007,
DOI: 10.1016/j.electacta.2007.02.082), and related doped-oxide screening
work expresses the dissolution potential as a bulk standard dissolution
potential corrected by a dopant stabilization energy (J. Mater. Chem. A 14,
3297-3307, 2026, DOI: 10.1039/D5TA08166A).

When a validated reduction reaction

.. math::

   M^{z+} + z e^- \rightleftharpoons M(s)

is supplied by the user, the implemented simple-ion model is

.. math::

   \Delta G_\mathrm{leach}(U_\mathrm{SHE})
   = E_\mathrm{extract}
   + z(E^\circ_{M^{z+}/M} - U_\mathrm{SHE})
   + k_B T \ln a_M.

The zero-crossing potential is therefore

.. math::

   U_\mathrm{diss,SHE}
   = E^\circ_{M^{z+}/M}
   + \frac{E_\mathrm{extract}}{z}
   + \frac{k_B T}{z}\ln a_M.

Above this threshold, `deltaG_leach_eV < 0` for the modeled oxidation
reaction, so dissolution is thermodynamically open in this simplified model.
Lower dissolution potentials therefore indicate greater vulnerability.

For RHE reporting/input,

.. math::

   U_\mathrm{RHE}
   = U_\mathrm{SHE} + k_B T\ln(10)\,\mathrm{pH}

when energy is expressed in eV per electron.

Optional post-leaching protonation (CHE)
--------------------------------------------

The bare dopant-vacancy slab can leave O atoms strongly under-coordinated.
For acidic PEM-water-electrolysis screening, DopingFlow can therefore test
local O-H termination after dopant removal without changing the existing
simple-ion redox model.

When ``[leaching.protonation].enabled = true``, the code identifies O atoms
that were neighbors of the removed dopant, generates selected 1H/2H/3H (or
user-selected) combinations, places each initial O-H bond toward the former
dopant position, and relaxes every generated structure with the same leaching
calculator. The number of tested combinations per H count is capped by
``max_arrangements_per_h_count``.

The zero-potential structural protonation energy is

.. math::

   \Delta E_\mathrm{prot}(n)
   = E_{\mathrm{slab-M+nH}}
   - E_{\mathrm{slab-M}}
   - \frac{n}{2} E_{H_2}.

A negative value means that the protonated defect is lower in energy than the
bare vacancy plus ``n/2`` H2 at the 0-V reference.

The computational hydrogen electrode (CHE) correction used at finite
potential and pH is

.. math::

   \Delta G_\mathrm{prot}(n,U,\mathrm{pH})
   = \Delta E_\mathrm{prot}(n)
   + n\left[
       U_\mathrm{SHE}
       + k_B T\ln(10)\,\mathrm{pH}
     \right].

The protonation-adjusted leaching state uses

.. math::

   E_\mathrm{base}^{(nH)}
   = E_{\mathrm{slab-M+nH}}
   + \mu_M^\mathrm{metal}
   - E_{\mathrm{slab+M}}
   - \frac{n}{2}E_{H_2},

followed by

.. math::

   \Delta G_\mathrm{leach}^{(nH)}
   = E_\mathrm{base}^{(nH)}
   + n\left[
       U_\mathrm{SHE}
       + k_B T\ln(10)\,\mathrm{pH}
     \right]
   + z(E^\circ-U_\mathrm{SHE})
   + k_B T\ln a_M.

For each requested operating potential, DopingFlow compares the bare state
(``n=0``) with all successfully relaxed protonated states and reports the
lowest free energy. This minimum-``Delta G`` result can include states with
``n >= z``.

The conventional anodic dissolution-threshold quantity is a different
diagnostic. DopingFlow reports the lowest zero-crossing only among states with
``n < z``, because only those states have the usual negative potential slope
``d(Delta G)/dU = n_H - z < 0``. States with ``n = z`` are potential-independent
in this model, while states with ``n > z`` have a positive potential slope and
therefore do not have the same conventional high-potential dissolution onset.
The GUI labels the threshold plot explicitly as an ``n_H < z`` comparison and
shows the H count/arrangement that generated the protonation-adjusted threshold.
The H count is *not* inferred from the dopant oxidation state; it is a local
surface-termination search controlled independently by ``h_counts``.

The H2 reference is computed and cached with the same MLFF by default. A
manual ``manual_h2_energy_eV`` can be supplied when a separate consistent
reference is preferred. This protonation treatment is still a screening
approximation: it does not add explicit liquid water or a constant-potential
electrode calculation.
Site-resolved local environment analysis
----------------------------------------

The Results page includes a ``Site environment`` tab for explaining why
different sites of the same dopant can show different extraction/leaching
energies. The analysis is performed on the relaxed parent surface *before*
dopant removal and is therefore post-processing only; no MLFF calculation is
repeated.

For every leaching site, DopingFlow can report:

* anion coordination number using a user-adjustable coordination cutoff;
* nearest-anion distance and mean first-shell metal-anion distance;
* first-shell bond-length standard deviation and range;
* mean and standard deviation of pairwise anion-metal-anion angles;
* total local-neighbor, cation/other-neighbor, and dopant-neighbor counts;
* nearest cation/other and nearest dopant distances;
* a local species-count signature inside a user-adjustable environment radius;
* the original surface zone/depth, facet, vacancy metadata, and the associated
  extraction/dissolution metrics.

The tab provides a comparison table and descriptor-versus-leaching scatter
plot across all sites. A selected site can also be inspected in an interactive
3D structure viewer: the target dopant is highlighted, coordinating anions,
nearby dopants, and other local atoms are marked separately, and optional
labels show atom indices and distances. The viewer exposes one color picker for every chemical element present in the
selected slab. The selected leaching site keeps the same element color and is
only slightly enlarged and labeled for identification. Atom colors persist while
switching between sites.
Hover labels can be enabled so moving the cursor over a base atom displays its
element and the same zero-based atom/site index used throughout the leaching
tables. The viewer can also show an ``x/y/z`` coordinate triad and an explicit
surface/vacuum arrow along the DopingFlow slab-normal direction: ``+z`` for
``placement_side = top``, ``-z`` for ``bottom``, and both directions for
``both``. Periodic-image coordinates are used for the local shell so neighbors
across a cell boundary are represented by their physically nearest image.

Publication/presentation plot styling
-------------------------------------

All Plotly figures on the leaching Results page use a high-contrast style
intended for papers and slide decks: white backgrounds, black axis titles and
tick labels, enlarged typography, thicker lines and markers, dark axis frames,
and restrained light-gray grid lines. Two-column thermodynamic plots use a
wider slide-friendly aspect ratio. Plotly's image-export button is configured
for high-resolution PNG output (3x scale).


The environment table and the selected-site neighbor list can both be exported
as CSV files. These descriptors are structural correlations, not proof of a
causal leaching mechanism; differences can also arise from longer-range
relaxation, surface termination, vacancy arrangement, electrostatics, and the
chosen thermodynamic reference model.
Why redox data are not hard-coded
---------------------------------

DopingFlow deliberately does **not** guess standard potentials, dissolved
species, or oxidation states. Several oxide dopants can dissolve as hydrolyzed,
oxo-containing, or multiple oxidation-state species rather than one bare
`M^z+` ion. A chemically inappropriate redox couple would produce a precise
but misleading number.

Without redox data the extraction-energy calculation still runs normally and
the electrochemical fields are marked `missing-redox-reference`.

The base simple-ion model does not include explicit water, charged slabs,
aqueous complex speciation, kinetic barriers, or multi-atom dissolution
pathways. Optional post-leaching O-H protonation can be included with the CHE
extension described above, but it remains a local surface-termination
approximation rather than a full solvated/constant-potential treatment.

Continuing only selected existing sites
---------------------------------------

For extending an already completed protonation scan, the GUI provides an
exact-site continuation selector. It reads the existing leaching results and
lets the user choose individual atom sites (for example ``Sb site 76`` or
``In site 78``) rather than rerunning every site on the parent surface.

The exact selectors are stored in ``[leaching].site_include``. This filter is
applied after surface/site enumeration, while ``surface_include`` continues to
filter whole surface/target rows.

When extending an existing ``0H-3H`` scan to ``4H`` and ``5H``, keep
``resume_completed = true`` and request the complete set
``h_counts = [0, 1, 2, 3, 4, 5]``. Existing compatible 1H-3H arrangement
checkpoints are reused; only missing 4H/5H arrangements are calculated. Keeping
the old H counts in the request also allows the regenerated summary tables to
contain the full set of old and new protonation states.

If a selected site has fewer protonatable O neighbors than a requested H count,
that H count has no valid arrangement and is skipped for that site.
Configuration
-------------

Minimal extraction-only configuration:

.. code-block:: toml

   [leaching]
   enabled = true
   # Optional: inherits [surface].source_root when omitted.
   source_root = "vacancy-selected/structures-analysis"
   source_mode = "auto"
   zones = ["surface"]
   dopant_species = []        # infer from surface metadata
   outdir = "09_leaching"

   # By default these inherit the enabled [surface.refine] calculator
   # (or [surface.screen] if refinement is disabled).
   backend = "mace"
   model = "mh-1"
   task = "matpes_r2scan"
   device = "cuda"
   gpu_id = 0
   optimizer = "bfgs"
   fmax = 0.03
   max_steps = 500

   reuse_surface_energy = true
   relax_parent_if_recomputed = true
   relax_removed_surface = true
   inherit_surface_fixed_atoms = true
   resume_completed = true

   reference_energies_file = "reference_structures/reference_energies.json"
   metals_dir = "reference_structures/metals"
   compute_missing_metal_references = true
   relax_metal_reference = false

To test local protonation of the dopant-vacancy surface, add:

.. code-block:: toml

   [leaching.protonation]
   enabled = true
   h_counts = [0, 1, 2, 3]
   neighbor_cutoff_A = 2.8
   oh_bond_length_A = 0.98
   max_arrangements_per_h_count = 5
   relax_protonated_surface = true

   compute_h2_reference = true
   relax_h2_reference = true
   h2_bond_length_A = 0.74
   h2_box_A = 15.0
   # manual_h2_energy_eV = <optional compatible H2 energy>

The ``0`` state is always retained as the bare vacancy reference.
For the electrochemical model definition, add only chemically validated redox
data for the chosen aqueous species:

.. code-block:: toml

   [leaching]
   # ...settings above...

   oxidation_states = { Sb = 5, In = 3 }
   # standard_reduction_potentials_V_SHE = { Sb = <validated>, In = <validated> }
   aqueous_species = { Sb = "chosen Sb species", In = "In3+(aq)" }

A JSON file can also be selected with ``redox_reference_file``. Inline TOML
values override matching JSON fields.

Temperature, ion activity, pH, applied-potential range, and SHE/RHE selection
are **post-processing variables** rather than structural-calculation inputs.
They are stored separately as reproducible analysis defaults:

.. code-block:: toml

   [leaching.analysis_defaults]
   temperature_K = 298.15
   default_ion_activity = 1e-6
   ion_activities = {}
   potential_scale = "RHE"
   potential_min_V = 1.0
   potential_max_V = 2.0
   potential_step_V = 0.02
   pH_min = 0.0
   pH_max = 3.0
   pH_step = 0.1
   selected_pH_values = [0.0, 1.0, 2.0]
   selected_potential_values = [1.23, 1.50, 1.70]

Changing ``[leaching.analysis_defaults]`` does not invalidate the bare-site or
protonation structural checkpoints. Legacy top-level ``temperature_K``,
``pH``, ``potential_scale``, ``potentials_V``, and activity fields remain
accepted for backward compatibility and are migrated into analysis defaults.

Surface selection
-----------------

`source_mode = "auto"` uses the most selective available table in this order:
`surface_final_selected.csv`, `surface_screen_selected.csv`,
`surface_refine_summary.csv`, then `surface_screen_summary.csv`.

Other accepted modes are `final-selected`, `screen-selected`,
`refine-summary`, and `screen-summary`.

`surface_include` accepts exact IDs or shell-style wildcards.
`zones` defaults to `["surface"]`; add `subsurface` or `bulk` for
controlled depth comparisons.

Every removal record preserves the dopant's **initial position before leaching**. The output includes ``initial_dopant_zone`` determined from the relaxed surface geometry, ``surface_variant_declared_zone`` inherited from the surface-generation request, the original atom index, Cartesian and fractional coordinates, and ``initial_depth_from_selected_surface_A``. This allows surface, subsurface, and bulk-like extraction energies to be compared without mixing their initial environments.

Commands
--------

Preview the exact atom-removal jobs without running the calculator:

.. code-block:: bash

   dopingflow leaching -c input.toml --dry-run

Run the calculation:

.. code-block:: bash

   dopingflow leaching -c input.toml

With ``resume_completed = true`` (the default), a restarted run checks each
per-site ``leaching_result.json`` checkpoint and, when protonation is enabled,
each per-arrangement ``protonation_result.json`` checkpoint. Compatible
completed work is reused, while incomplete, failed, or incompatible work is
recalculated. A normal restart rebuilds the final CSV/JSON summaries from the
full current site selection. Use the recovery mode below when you want to
finish only one selected site and then intentionally stop.

The stage is also available as step 15 of `run-all`.

Interrupted-run recovery and partial results
--------------------------------------------

Leaching and protonation calculations are restartable when
``resume_completed = true`` (the default). Completed bare-site
``leaching_result.json`` checkpoints and completed per-arrangement
``protonation_result.json`` checkpoints are reused.

For a normal restart, run the leaching stage again and all compatible
completed work is skipped.

For the special case where only the current interrupted site should be
finished and later sites should *not* be started, use recovery mode. The
CLI form is:

.. code-block:: bash

   dopingflow leaching -c input.toml --stop-after-site "<surface-id>/<dopant>_site_XXXX"

DopingFlow reuses compatible checkpoints, finishes all remaining work for
the selected site (including unfinished protonation arrangements), stops
before the next site, and then writes the normal CSV/JSON output files.
``leaching_results.json`` records ``partial_run = true`` and the selected
``stopped_after_site``.

The Streamlit leaching page exposes the same behavior in
**Recovery / partial-result mode**. It scans the existing output tree,
shows the number of completed bare/protonation checkpoints, highlights
already-started incomplete sites, and preselects the first detected
incomplete site. Keep **Resume completed sites** enabled, enable recovery
mode, select the target site, then click **Run recovery to selected site**.
Normal **Run leaching** is disabled while recovery mode is active to avoid
accidentally continuing the full remaining queue.

An interruption *inside* an individual relaxation does not resume the
optimizer from its last ionic step; that one unfinished bare/protonated
calculation restarts from its prepared input structure. Earlier completed
checkpoints are still reused.
Outputs
-------

The default relative directory is ``09_leaching`` inside the selected/inherited ``source_root``. For example, ``source_root = "vacancy-selected/structures-analysis"`` produces ``vacancy-selected/structures-analysis/09_leaching``. Absolute ``outdir`` paths remain absolute.

`leaching_preview.csv`
   Exact dopant atoms selected before calculation, including the explicit initial dopant zone, declared surface-variant zone, original atom index, coordinates, depth from the selected surface, local O coordination, facet, termination, and parent target.

`leaching_summary.csv`
   One row per removed dopant site with parent and defective energies, metal
   reference provenance, extraction energy, optional electrochemical quantities,
   and convergence information.

`leaching_surface_summary.csv`
   Per-surface/per-dopant/**initial-zone** minima and the most vulnerable tested site, so surface and subsurface removals are not silently pooled.

`leaching_potential_scan.csv`
   `Delta G_leach` at every configured potential and a boolean
   thermodynamic-favorability flag.

`leaching_protonation_summary.csv`
   One row per bare/protonated post-leaching state, including H count, selected neighboring O atoms, relaxed energy, H2 reference, and zero-potential protonation stabilization.

`leaching_protonation_potential_scan.csv`
   At each operating potential, compares the bare vacancy with every evaluated protonated state and reports the lowest ``Delta G_leach``, selected H count, and change relative to the bare result.
`leaching_results.json`
   Complete machine-readable results plus the model assumptions.

Each site also has a directory containing `POSCAR_removed_unrelaxed`, the
relaxation output, and `leaching_result.json`.

Interactive thermodynamic explorer
----------------------------------

The Streamlit Results page includes a **Thermodynamic explorer** that rebuilds
electrochemical free energies directly from the stored extraction/protonation
energies. It does not launch MLFF calculations.

The two-dimensional comparison plots can overlay **multiple structures/sites,
different dopants, and multiple H-state definitions** on the same axes. H-state
choices include ``Best`` (the minimum-free-energy state at each point) and any
explicitly calculated fixed state such as ``0H``, ``1H``, ``2H``, or ``3H``.
Unavailable structure/H-state combinations are skipped and reported.

The explorer provides:

* ``Delta G_leach`` versus applied potential with an interactive pH slider;
* ``Delta G_leach`` versus pH with an interactive potential slider;
* optional multi-slice comparison modes for both two-dimensional plots;
* multi-structure / multi-dopant / multi-H-state overlays for the two-dimensional plots;
* structure/site and H-state focus selectors placed directly under the ``U``-pH
  landscape heading and immediately above the heatmap/3D views; the structure
  selector is restricted to the structures/sites already selected for the
  two-dimensional comparison, is automatic when only one structure is selected,
  and becomes a dropdown when multiple comparison structures are selected;
* a smooth two-dimensional ``U``-pH ``Delta G`` heatmap with the ``Delta G = 0`` boundary;
* a shared ``Delta G`` color/z-scale mode that applies identical limits across all
  currently selected structures/dopants for publication-style side-by-side comparison,
  plus per-structure automatic and manual fixed-range modes;
* a discrete map of the thermodynamically preferred post-leaching H count;
* a three-dimensional ``Delta G_leach(U,pH)`` surface using the same selected
  ``Delta G`` limits as the heatmap;
* state diagnostics including oxidation-state electron count ``z``, preferred
  ``n_H``, and net electron count ``z - n_H``;
* dopant-specific ion activities for fair Sb/In (or other dopant) comparisons;
* CSV export of the current focus thermodynamic grid.

The post-leaching-state selector can show the overall minimum or restrict the
analysis to the bare vacancy or a specific H count. For a fixed pH, the
potential slope of one state follows ``n_H - z`` in the implemented model;
therefore ``z = n_H`` produces a potential-independent branch. This diagnostic
is displayed explicitly in the GUI.

The **Save current analysis defaults** control stores only visualization and
post-processing defaults in ``[leaching.analysis_defaults]``. It does not rerun
or invalidate structural calculations.
Interpretation
--------------

Use `extraction_energy_eV` first as the model-consistent structural retention
metric. Use `dissolution_potential_V_SHE/RHE` and `deltaG_leach_eV` only
when the aqueous species, electron count, standard potential, activity, and
potential scale are chemically consistent across the structures being compared.


DPA4 and DPA4C
---------------

The shared ASE calculator supports ``dpa4`` and ``dpa4c`` with a catalogued original model, a prepared DPA4C device-specific alias, or local energy
checkpoint and optional custom head. See :doc:`../dpa_backends`. Validate the model
for the relevant bulk references, surface configurations and molecular species
before computing thermodynamic differences.

DPA4C prepared models use device-qualified aliases, for example
``dpa4c:compressed:cpu:DPA4C-Neo-OMat24`` with ``device = "cpu"``.
See :doc:`../dpa_backends` for downloading all 40 originals, creating
frozen/compressed exports and choosing the matching runtime device.
