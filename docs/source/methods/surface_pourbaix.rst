Surface electrochemistry and Pourbaix diagrams
==============================================

The surface-pourbaix command is Step 16, between surface segregation and
leaching. Its purpose is not to assume that adding protons stabilizes an oxide
surface. Instead, it compares intact-surface chemical states and asks which
state is thermodynamically preferred as a function of electrode potential and
pH.

Input and state search
----------------------

Surface segregation is **not required**. By default, ``source_mode = "surface"``
reads the best available table produced directly by the Surface stage, in this
order: final selected surfaces, all refined surfaces, screened shortlist, then
the full screened/generated surface table.

If a segregation study has been performed and those structures should be used
instead, set ``source_mode = "segregation"``. ``source_mode = "auto"`` also
prefers the direct Surface-stage tables and uses segregation only as a fallback.
An explicit source CSV can still be supplied with ``source_summary``.

The GUI lists the surfaces found in the selected table and allows exact surface
IDs to be picked directly. The generated state families are:

* clean surface;
* protonated surface oxygen sites;
* O* adsorbates;
* OH* adsorbates;
* H2O* adsorbates; and
* mixed O*/OH* states.

Coverage, side selection, and arrangement
----------------------------------------

Coverage is specified as a percentage of **all eligible sites** on the chosen
surface side(s), rather than as an absolute atom count. Separate grids are
available for protonated lattice O, O*, OH*, and H2O*, plus explicit O*:OH*
coverage pairs. A 0% entry is accepted for these single-family coverage lists
but is not generated as a separate state because it is exactly the already
present clean slab. For each surface, DopingFlow converts the requested percentage
to the closest integer occupation allowed by that finite surface cell. When a
requested value lies exactly halfway between two integer occupations, both are
retained. For example, 25% coverage on 12 sites maps to 3 occupied sites,
whereas 25% on 10 sites maps to both 2/10 (20%) and 3/10 (30%). Requested and
actual coverages are both written to the state summary.

The old ``max_surface_oxygen_sites`` and ``max_surface_cation_sites``
settings are accepted only for backward compatibility and are now **ignored**.
They previously changed the physical coverage denominator; for example a saved
cap of 8 could make "100%" protonation add only 8 H even when 10 O atoms were
eligible. The arrangement-count controls, symmetry reduction, and diversity
selection are the correct performance controls and do not redefine coverage.

Surface-site detection defaults to ``surface_site_selection =
"outermost-layer"``. The ``surface_window_A`` value is then only a maximum
normal-depth safety window. Within that window, DopingFlow identifies the
largest normal-direction spacing gap that exceeds
``surface_layer_gap_A`` and treats it as the boundary between the exposed
surface layer/group and deeper crystallographic layers. This prevents a
corrugated oxide surface from accidentally protonating or adsorbing on the next
subsurface layer merely because it lies within 2 Å of the outermost atom.
The legacy ``surface_site_selection = "window"`` mode remains available for
comparison and intentionally reproduces the former height-window behavior.

Adsorbate placement and lattice-O protonation have independent side controls.

Surface Pourbaix groups state settings into ``coverage`` (families and percentages), ``placement`` (faces and exposed atoms), ``metal_adsorption`` (H/CO starting sites and poses), and ``sampling`` (symmetry and arrangement limits). Add one ``[surface_pourbaix.adsorbates.NAME]`` table per custom species for its geometry, coverage, binding sites, and reservoir. Existing flat inputs are accepted by both the GUI and CLI. Saving in the GUI writes the grouped format using the original parameter names; when a mixed input contains both flat and grouped copies of a parameter, the explicit flat value takes precedence.

``placement_side`` selects the slab face for built-in O*, OH*, H2O*, and
mixed O*/OH* states, H/CO states, and configured adsorbate molecules.
``protonation_side`` applies only to H added to existing lattice O and accepts
``both`` (default), ``same-as-adsorbates``, ``dopant-nearest``,
``top``, or ``bottom``. With ``protonation_side = "both"``, the
coverage denominator includes eligible exposed O atoms from both slab faces, so
100% protonation adds one H to every eligible O on both faces.

``placement_side = "dopant-nearest"`` (and independently
``protonation_side = "dopant-nearest"``) provides a surface-independent
automatic choice for asymmetric doped slabs. DopingFlow determines the slab
normal from the first two lattice vectors, computes the nearest depth of each
requested dopant species from the top and bottom sides, and averages those
nearest depths *per species*. The side with the lower species-balanced depth is
selected. This prevents a species with more atoms from dominating the decision
simply by multiplicity. ``side_target_species`` can explicitly name
co-dopants such as ``["Sb", "In"]``; when it is empty, non-host cations are
inferred from each actual slab. If the two sides are tied within
``dopant_side_tie_tolerance_A``, both sides are retained. Manual top, bottom,
and both modes remain available.

Before any ML relaxation, adsorbate/proton arrangements are symmetry-reduced.
The symmetry operations are determined from the **actual doped/vacancy slab**,
not from the pristine parent crystal. Therefore a dopant or vacancy that breaks
a parent symmetry also prevents that symmetry from being used to discard
chemically distinct configurations. Only operations that map the complete
eligible surface-site set onto itself are accepted.

After symmetry reduction, if more inequivalent configurations remain than
``max_arrangements_per_stoichiometry``, DopingFlow selects a diverse subset
using surface-site geometry, adsorbate separation, underlying cation identity,
and proximity to the target dopants. This replaces the former "first N
combinations" behavior. ``max_raw_configurations_per_stoichiometry`` is a
safety cap for exceptionally large combinatorial spaces.

ML relaxations are checkpointed with a structure and calculator fingerprint,
and the output records raw arrangement count, examined count, number of
symmetry-unique arrangements, symmetry operations used, resolved surface side,
eligible-site counts, and actual coverage.

Parallel surface execution
--------------------------

Independent selected surfaces can be evaluated concurrently with
``parallel_surfaces = true`` and ``surface_workers = N``. Parallelism is
deliberately applied at the **surface level**, not by launching multiple states
of the same surface into a shared calculator. Each worker process owns one
surface at a time, initializes its own ML calculator, generates/screens/relaxes
that surface's states, performs post-relaxation validation, writes only to that
surface directory, and returns its summary to the parent process. The parent
then aggregates the combined CSV and Pourbaix outputs in the original target
order.

H2 and H2O ML reference energies are evaluated once before workers start.
Existing compatible state checkpoints remain reusable inside each worker, so
enabling parallelism does not disable restart/recovery behavior.

For CPU execution, the effective worker count is the smaller of
``surface_workers`` and the number of selected surfaces. Users should avoid
CPU oversubscription: approximately
``surface_workers x per-worker threads`` should fit within the available
physical cores. For a single CUDA device, DopingFlow intentionally uses one
effective surface worker because loading several independent foundation-model
copies onto the same GPU can exhaust VRAM or reduce throughput. Local
surface-process parallelism is also disabled while missing GPAW calculations
are being executed, avoiding nested multiprocessing/MPI oversubscription.
Cached/non-executing DFT lookups do not impose that restriction.

The requested/effective worker counts and the reason for any safety fallback are
written to ``surface_pourbaix_summary.json`` and printed in the run log.

Post-relaxation chemistry validation
------------------------------------

The generated state name is a starting hypothesis, not the final phase label.
After each ML relaxation, DopingFlow inspects the relaxed connectivity before
the energy is allowed into the Pourbaix competition.

The validator tracks newly added H/O atoms relative to the parent slab and
classifies:

* protonated original lattice oxygen;
* surface-bound O*, OH*, and H2O*;
* short added-O--added-O motifs (O2/peroxo-like structurally);
* added-O--lattice-O reconstructions;
* detached O, OH, H2O, O2-like, and larger oxygen fragments;
* unbound H / H2-like fragments; and
* adsorption/protonation-site changes at otherwise unchanged coverage.

Distance thresholds are configurable. A short O--O distance is deliberately
reported as an ``O-O-like`` structural motif; the workflow does **not** infer
the electronic identity O2 vs superoxo vs peroxo from bond length alone.

Each state receives a ``state_status``:

* ``retained`` -- intended chemistry and site pattern survived;
* ``reconstructed_same_coverage`` -- same chemistry/coverage, different sites;
* ``reclassified`` -- chemistry changed but the products remain surface-bound;
* ``desorbed`` -- one or more fragments detached from the slab;
* ``fragmented`` -- unbound/abnormal fragments formed;
* ``invalid`` / ``calculation_failed`` -- unusable relaxation.

By default, desorbed and fragmented states are excluded from the Pourbaix
competition. Surface-bound reclassified states remain eligible and use their
**final relaxed chemistry** in the plot label. Thus an intended O*/OH* state
that forms detached O2 is not mislabeled as a stable high-O coverage phase,
whereas a bound reconstruction such as 2OH* -> O* + H2O* can be retained under
a reconstructed final-state label.

The state summary records requested and final labels, final coverages, counts
of surface-bound/desorbed species, the validation reason, and the exact relaxed
structure path for inspection.

CHE thermodynamics
------------------

A surface state is represented relative to the clean slab by delta_n_H and
delta_n_O. Dopingflow uses the reaction convention

.. math::

   * + \Delta N_O H_2O + x(H^+ + e^-) \rightarrow *_{state},

where

.. math::

   x = \Delta N_H - 2\Delta N_O.

With the Computational Hydrogen Electrode,

.. math::

   \mu_{H^+ + e^-} = \frac{1}{2}G_{H_2} - eU_{SHE}
                     - k_B T \ln(10)\,pH,

so one expression covers protonated, O*, OH*, H2O*, and mixed O/OH states.
The default grid is pH -1 to 3 and 0--2 V vs SHE. Both limits and steps are
configurable. RHE is also supported; at fixed RHE potential the ideal CHE
proton/electron contribution is pH-independent, as expected from the
reference-scale conversion.

Reference and accuracy levels
-----------------------------

H2 and H2O reference energies can be supplied manually or calculated with the
same ML backend used for state screening. Optional free-energy corrections can
be added explicitly. No ZPE, vibrational entropy, configurational entropy,
explicit-solvent, or solvation correction is silently added.

If the surface_pourbaix.dft table is enabled, states that are stable or within
candidate_window_eV of stability anywhere on the ML grid are refined with the
shared provenance-checked GPAW infrastructure. The clean surface is always
included. This limits DFT work while retaining near-boundary states.

Interactive structure comparison
--------------------------------

The Results section includes a ``Structure comparison`` tab. For the selected
surface, its default state list is synchronized with the chemistry/coverage
groups currently allowed to compete in the interactive U-pH map. This includes
the clean reference plus every postprocessing-eligible calculated arrangement
belonging to the selected groups, even if a particular arrangement does not
become the minimum-energy state anywhere on the grid. An optional control
exposes all calculated states, including groups excluded from the current map
competition. The selected state is shown in two interactive 3D viewers:

* ``Before relaxation`` -- the generated protonated/adsorbate configuration
  saved as ``POSCAR_initial``;
* ``After ML relaxation`` -- the relaxed geometry saved as ``POSCAR_relaxed``.

The exact paths are printed above each viewer. The tab also exposes the parent
surface path, the state calculation directory, requested/final chemistry, and
post-relaxation validation status. Older runs remain viewable because the GUI
can infer ``POSCAR_initial`` from the existing state directory even when the
older summary CSV did not yet contain ``ml_initial_structure_path``.

Interactive state competition
-----------------------------

The GUI can rebuild a Surface Pourbaix map from a subset of the states that
have already been calculated. Selection is made by generated chemistry/coverage
group, such as ``Protonated lattice O — 50%`` or ``Protonated lattice O —
100%``. Choosing a group includes every postprocessing-eligible calculated
arrangement belonging to that group; no ML or DFT relaxation is rerun. This
allows users to test how the predicted phase map changes when particular
coverages or adsorbate families are allowed or excluded from the thermodynamic
competition.

The clean slab is always retained as the CHE reference and as a competing
physical state. States excluded by the post-relaxation chemistry validator are
not offered for re-entry into the interactive competition. ML replots use the
stored ML H2/H2O reference energies. DFT replots are available when the run
contains finite DFT energies and the corresponding DFT H2/H2O references.

Surface-Pourbaix visualization
-----------------------------

The Streamlit results view renders the U-pH grid as a **filled discrete phase
map**, rather than as individual square scatter markers. The plotted category is
the stable chemistry/coverage state. Phase boundaries are drawn between adjacent
grid cells with different stable categories.

Legend labels intentionally omit internal arrangement identifiers such as
``arr006``. New runs use the actual finite-cell coverage recorded during state
generation, for example ``Protonated lattice O — 33.3%``, ``O* — 20%``, or
``Mixed O*/OH* — 20% O* + 30% OH*``. The exact ``state_id``, arrangement,
resolved slab side, symmetry statistics, and CHE free energy remain available
in hover text and the provenance table.

Legacy result files generated before coverage metadata was added are still
viewable, but the GUI warns that a rerun is required before percentage-based
phase labels can be shown reliably.

Outputs and leaching hand-off
-----------------------------

The stage writes:

* surface_state_summary.csv -- all sampled states and ML/DFT energies;
* pourbaix_grid.csv -- the preferred state at every pH/potential point;
* stable_surface_states.csv -- compact stability domains; and
* leaching_surface_states.csv -- one row for each electrochemically stable
  state, with pourbaix_structure_path for Step 17.

When leaching uses source_mode = "auto", this hand-off table is preferred over
the older clean-surface tables. Thus dissolution is evaluated from the surface
states that are actually stable in the chosen electrochemical window.

Surface adsorbate coverage
--------------------------

Start with the complete input in
``examples/surface_pourbaix/surface_adsorbate_coverage.toml`` and a periodic
bulk structure. This example samples H, CO, and mixed H/CO coverage on metal
facets. The surface stage accepts POSCAR or CIF via
``bulk_structure``, relative to the TOML file. Set ``conventional_millers``
to interpret the facets in the conventional crystallographic setting even
when supplying a primitive FCC cell. The two integers in ``inplane_repeat``
multiply the generated slab vectors before screening and fixing layers.

Run ``dopingflow surface -c input.toml``, then
``dopingflow surface-pourbaix -c input.toml --dry-run`` to inspect the
number of exposed atoms and configurations per facet. Remove ``--dry-run``
to calculate the energies. Open the Surface Pourbaix GUI to plot the
facet-resolved grids. One monolayer means one adsorbate per eligible exposed
metal atom. A CO molecule counts once. The search samples atop sites,
bridges between Voronoi neighbors, and hollows at Voronoi vertices of the
projected outer layer. Set ``co_binding_modes = ["C-down", "O-down", "side-on"]`` under
``[surface_pourbaix]`` to sample both vertical end-on geometries and horizontal
CO centered above each site in four directed azimuths. The default is C-down.
``co_orientation_limit`` (default 9) bounds the number of joint orientation
assignments per retained site arrangement. Relaxation can change the binding
mode. ``co_starting_poses`` records the initial orientations. With ``symmetry_reduce = true``, site occupations are
reduced under the slab symmetry before these orientations are generated. Horizontal
starts related by a surface rotation or reflection can therefore both be relaxed. Mixed coverage pairs specify
[H%, CO%]. The raw and retained configuration caps control sampling cost.
Increasing them and the lateral cell size tests configurational convergence.

For this ensemble the reaction adds neutral CO from a specified reservoir
and one proton/electron pair per adsorbed H. With energies in eV,

.. math::

   \Delta G = E_{slab+ads}-E_{slab}
   -n_{CO}\mu_{CO}-\tfrac12 n_H G_{H_2}
   + n_H(U_{SHE}+k_BT\ln(10)\,\mathrm{pH}).

The CO chemical potential equals the isolated molecule energy plus
``co_free_energy_correction_eV`` and :math:`k_BT\ln a_{CO}`.
For an ideal gas, activity is the partial pressure divided by the standard
pressure. Set the standard-state corrections consistently with temperature
and the energy model. The example uses unit activity and zero corrections
for electronic-energy screening. Adsorbate vibrational and solvation free
energies, double-layer fields, subsurface hydrogen, and bulk Pd hydride
phases are outside this surface-state model.

User-defined molecular adsorbates
----------------------------------

Use one ``[surface_pourbaix.adsorbates.NAME]`` table for each adsorbate.
The complete example in ``examples/surface_pourbaix/molecular_adsorbates.toml``
compares clean, H*, CO* and NH3* states. Supply slab files directly with
``slab_files`` or use the existing surface-stage tables. Slabs must have
the surface in the a,b plane, with vacuum separating periodic replicas.
Both the slab and molecular XYZ paths are relative to the TOML file.

Choose ``molecule = "NH3"`` for an ASE database geometry or
``xyz = "molecules/my_species.xyz"`` for a single Cartesian geometry in
angstroms. Set a zero-based ``anchor_index`` and ``height_A``.
The local +z points out of the chosen facet. Optional ``rotation_deg``
sets successive extrinsic x, y, z rotations in degrees. For distinct
binding modes, define additional named tables with the same molecular
reservoir. Set ``binding_species`` to select elements within the exposed layer
and ``site_types`` to select atop, bridge or hollow geometries. Coverage
is molecules per eligible exposed atom. Check the dry-run state counts
per molecule and facet. A missing binding element gives zero states there.

Without counts, each state in a custom family contains one species at the requested coverage.
All families compete together. The dedicated mixed H/CO family also samples
simultaneous H and CO adsorption. Coverage and arrangement sampling alone do
not enumerate molecular conformers, orientations or arbitrary mixed adlayers.

For an adsorbate X the supported formation reaction per copy is
R + m(H+ + e-) -> X*, with one neutral reservoir molecule R. By default
R has the geometry and composition of X, and m is zero. For example,
supplying ``reference = {molecule = "NH3"}`` for NH2* gives m = -1.
The parser checks elemental balance. At fixed activity a neutral intact
molecule has no independent pH or potential slope in this approximation,
but competes with potential-dependent states. The reservoir potential is
the isolated reference energy plus ``free_energy_correction_eV`` and
kBT ln(activity). Optional ``reference_energy_eV_ml`` and
``reference_energy_eV_dft`` replace the corresponding isolated reference
energy before these shifts. Charged solution reservoirs, independent
electron transfers and reactions requiring several molecular reservoirs
need a different reaction model. Check the calculator's element coverage
and accuracy for each slab and reference molecule.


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

GPAW XC selection
-----------------

The shared GUI selector and TOML ``xc`` field support PBE (default), r²SCAN,
SCAN and other compatible functionals or custom GPAW/Libxc values. The effective
functional is included in the DFT cache identity. See :doc:`../gpaw_functionals`
for exact names, limitations and installation requirements.

Mixed molecular search on Pd
----------------------------

Install the optional SMILES reader with pip install -e ".[molecular]".
Copy examples/surface_pourbaix/formic_acid.toml beside a prepared slab.vasp.
Check frozen layers, vacuum, facet and calculator. In Surface Pourbaix open
Advanced molecular settings and raw TOML to edit the example tables. Select only clean
among built-in families to avoid duplicating H or CO. Alternatively run::

    dopingflow surface-pourbaix -c formic_acid.toml --dry-run
    dopingflow surface-pourbaix -c formic_acid.toml

Search controls
~~~~~~~~~~~~~~~

* counts = [1, 2] opts a species into mixed search. Counts are molecules
  per periodic slab. Zero is implicit. The example attempts 23 nonempty
  compositions. Legacy percentage tables and built-in families compete
  separately.
* Use ASE, XYZ or SMILES. RDKit embeds up to 20 conformers by default
  (setting conformers), using ETKDGv3, RMS pruning and MMFF when available.
  SMILES indices follow input order with added hydrogens appended. Formal
  charge describes geometry only. No automatic slab charging is performed.
* anchors = [[0], [2], [0, 2]] samples either oxygen or both in the example.
  Single anchors use outward alignment, tilts_deg, rotations_deg and a
  random_fraction of arbitrary rotations. Pairs match periodic distances
  within pair_tolerance_A (default 0.85), then tilt around the pair axis.
  heights_A samples distances above the site or pair midpoint. Enable
  relaxation. Legacy rotation_deg applies only to fixed placement.
* The raw trial cap limits attempts per composition. The arrangement cap
  limits distinct accepted starting coordinates. Check missing compositions.
  There is no symmetry or relaxed-minimum deduplication in mixed search.
* Each count list is augmented with zero. The GUI also includes one.
  Set max_mixture_species or max_molecules_per_slab to restrict the count
  product (zero means no extra limit). The list is sampled separately per slab.
  The mixture_seed overrides the first species' coverage_seed. For each
  composition, sample up to mixture_attempts within the global raw cap,
  stopping at mixture_pool_factor times the arrangement budget (default 3).
  Selection prioritizes conformer diversity and cycles across site, anchor,
  face and half-angstrom separation classes. This does not exhaust poses.
  The first count table sets parent_trials (default 4). After ML screening,
  try each species as the final addition to an eligible smaller composition,
  translating by slab symmetries where possible. Retain intermediate counts.
  The parent budget applies per composition across all addition orders.
  Even compositions without independent starts can be recovered this way.
  Check mixture_preview.csv for placement counts and reaction coefficients
  and mixture_results.csv for evaluated, parent-derived and eligible ML counts.
  An absent eligible state is a sampling or validation gap, not evidence of
  instability. Check convergence with independent seeds and larger budgets.
* Set reservoir_species to the name of another included species with an
  independent neutral reference to reuse its chemical potential at each level.
  Water and CHE balance residual O and H. Other elements must balance exactly.
  The model does not determine aqueous speciation or enforce equilibrium among
  separately defined reservoirs. Existing percentage families and protonation
  of lattice atoms are separate competitors outside the count product.
* In surface_state_summary.csv inspect poses_json, inherited parent poses,
  parents_json and relaxed_contacts_json. Contacts are approximate molecular
  and slab atom index pairs based on covalent radii. Detached or connectivity
  changing states are excluded. Specify fragments explicitly as for formate
  and H. coverage_json and GUI maps report molecules per exposed atom on
  selected faces for the sampled minimum.

Reservoir accounting
~~~~~~~~~~~~~~~~~~~~

Subtract reference_copies times each neutral reference (default one).
Balance residual oxygen with water and residual hydrogen with CHE pairs.
Negative coefficients release species. CO from formic acid releases one
water. Formate releases one CHE pair. Formate plus H has zero net pairs.
Set reference_copies = 0 for H, OH, O or water referenced solely to water
and CHE. The CSV molecular potential is averaged per adsorbate and multiplied
by total count in the grid. Water and CHE terms are applied separately.

Use identical activities, corrections and level-specific energies wherever
the same reservoir appears. The example uses isolated molecular references.
Supply calibrated aqueous corrections before interpreting boundaries.
Mutual reservoir equilibrium and solution speciation are not enforced.

Compare larger cells, independent seeds, water arrangements and DFT
refinements. The example does not establish model accuracy for Pd.
Automatic reaction discovery, constant potential charging, configurational
ensembles, hydride and oxide phase competition and kinetics are outside
this example. Related methods include DockOnSurf (10.1021/acs.jcim.1c00256)
and AdsorbML (10.1038/s41524-023-01121-5).

Prepare conformers before choosing a slab
------------------------------------------

Open **Molecule Preparation** in the sidebar. Use the same project root
as Surface Pourbaix. Install the molecular extra for RDKit. Each save
updates one species in input.toml and rewrites its TOML formatting.
Keep a copy if comments matter.

1. Enter SMILES such as O=CO, upload XYZ/MOL/SDF, or enter a file path.
   Keep coordinates preserves all XYZ frames or the first 3D MOL/SDF
   record. Include explicit hydrogens. Use this route for externally
   optimized geometries. No energy ranking is inferred from file order.
2. For a new search, choose MMFF94 or UFF. RDKit generates ETKDGv3
   geometries, including extra acidic O-H torsion seeds. Regeneration
   takes connectivity from the first record. XYZ bond inference needs
   the molecular charge. Prefer MOL or SMILES for ambiguous bonding.
3. Adjust attempts, seed, energy window, maximum retained and RMSD.
   Only converged force-field minima enter the ranking. RMSD includes
   hydrogen by default so acid orientations remain distinguishable.
   Energies are relative to the best sampled isolated geometry in eV.
   Keep several plausible structures and compare independent seeds.
4. Inspect numbered atoms in 3D and select conformers. For O=CO try
   O0 and O2 individually and together. Set molecule counts, sites,
   heights and angles. For formate choose neutral formic acid as the
   reference. For atomic H choose water and CHE only.
5. Save each species. Open **Automatic Adsorption** to rank placements or go directly to **Surface Pourbaix** for manual sampling. Review built-in
   families, slab, sampling budgets, calculator and reservoirs. Run a
   dry run before relaxation. The advanced editor remains available.

The project stores a multi-frame XYZ and a preparation JSON under
molecular_conformers. Copy these directories with input.toml to a cluster.
The CLI reads all frames when ensemble is true. Keep atom ordering identical.
The first selected frame supplies the default reference geometry. Its
energy is evaluated by the workflow calculator. Force-field screening
energies never enter CHE. Single-molecule sampling prioritizes unseen
frames and warns about missed ones. Mixed arrangements remain sampled.
Check poses_json and increase the arrangement cap when needed.

The manual page prepares molecular geometries. Use Automatic Adsorption
to select an external placement generator.

Automatic adsorption search
---------------------------

Select a species under **Prepared species** in **Automatic Adsorption**.
**Saved ensemble** reuses the selected XYZ frames and binding settings from
**Molecule Preparation**. Preview or run each species on the same slabs and
face. Complete the searches before opening **Surface Pourbaix** to combine
species. To start directly from SMILES or a file, choose **Enter another
species** if prepared species are listed. Install the molecular
extra in the environment running the GUI. Open the project that contains your
previously generated Pd surfaces. Leave the optional slab-path box blank to
discover the saved surface results, then select the Pd surface IDs to search.
Check the exposed face. In **ML calculator for relaxation**, select the
backend, model, task or head, device and relaxation settings. Previewing
or running saves these settings for **Surface Pourbaix**. Both pages edit
the same calculator. Until one is saved, the initial values come from
enabled surface refinement, otherwise surface screening, with MACE MH-1
as the fallback. Changing the placement generator does not select a model.

Enter a species name and SMILES, upload XYZ/MOL/SDF, or provide a file path.
For formic acid use O=CO. Choose a generator and effort and optionally try H dissociation.
Click **Run automatic adsorption search**. This saves the project and screens
the chosen species on each selected slab. Repeat for additional species.
Preview saves the inputs for a later cluster run. Transfer input.toml, slabs
and molecular_conformers together. Saving rewrites TOML formatting.

For the Pd formic-acid workflow, merge the
``[surface_pourbaix]`` section from
``examples/surface_pourbaix/automatic_adsorption.toml`` into the existing
project ``input.toml``. Keep its ``[surface]`` section so the workflow can
resolve the surface output directory and saved slab table. Set
``surface_include`` to exact Pd surface IDs, or leave it empty and choose the
surfaces on the GUI page. The example uses SMILES ``O=CO``, searches native
placements, and enables single-H dissociation as a candidate reaction. The
``counts = [1, 2]`` setting requests one- and two-molecule coverages after the
single-molecule motif search. Run::

    dopingflow adsorption-search -c input.toml --dry-run
    dopingflow adsorption-search -c input.toml
    dopingflow surface-pourbaix -c input.toml

The CLI searches every automatic species. Dry runs generate placements without
loading a calculator. The GUI stores prepared ensembles. In a hand-written
table automatic = true also accepts SMILES (MMFF94 by default), an ASE
molecule or XYZ. For a precomputed multi-frame XYZ set ensemble = true and
counts = [1]. Use the GUI file option Keep coordinates to preserve supplied
structures. Automatic regeneration uses the first record and can change
coordinates. GUI preparation tries MMFF94, UFF and finally supplied coordinates
when available. Inspect inferred connectivity, especially for ions and radicals.

Choosing a placement generator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DopingFlow remains the default. To enable the two optional generators
run these commands in the same environment and account as the GUI or CLI::

    python -m pip install -e ".[molecular]"
    python -m dopingflow.placement_worker install

Append dockonsurf or adsorbml to the second command to install only one.
Repeat on a separate compute host unless the home directory is shared.
The installer downloads pinned upstream wheels into separate directories
under ~/.local/share/dopingflow/placement. It skips unrelated dependencies
such as the old pymatgen version pinned by the full DockOnSurf workflow.
The placement workers use DopingFlow's existing scientific dependencies.
The GUI shows missing packages. A requested generator error stops the
search. There is no silent substitution.

Set generator in each automatic adsorbate table or use the GUI selector.

* **native** samples single anchors and explicitly matches pairs to
  compatible site pairs. This is useful for bidentate formate.
* **dockonsurf** calls DockOnSurf 0.0.1 screening.ads_euler for molecules
  and add_adsorbate for single atoms. It rotates about an atom or the
  midpoint of a group on DopingFlow sites. A midpoint does not constrain
  both atoms to separate sites. The default euler_points = 3 sets the
  number of samples per Euler angle. DopingFlow handles overlap filtering,
  optional H cleavage and relaxation. DockOnSurf job submission is unused.
* **adsorbml** calls the Open Catalyst AdsorbateSlabConfig implementation
  in fairchem-data-oc 1.0.2 with heuristic and random placements. It tags
  the selected face, aligns heuristic starting anchors, samples continuous
  random positions and uses oc_gap_A = 0.1 as the initial interstitial gap.
  Open Catalyst chooses its own sites. A site index of -1 indicates an
  external coordinate recorded in the pose. This option implements the
  placement part of AdsorbML. It uses the project calculator and the
  optional downstream DFT stage. It does not download pretrained models
  or reproduce the complete published benchmark protocol.
* **hybrid** interleaves all three streams under one shared budget. Both
  optional libraries must be installed. Filtering and dissociation can
  change the number accepted from each generator.

All choices share conformer preparation, validation, ranking and coverage
handoff. External libraries operate in short-lived processes. Only adsorbate
coordinates are transferred back to the original slab. The selected generator
applies to the single-molecule search. Subsequent coverage sampling still
uses DopingFlow's parent combinations and independent placements.

Use Saved ensemble to compare the same conformers. External generator results
are separated by generator beneath motif_dir. Native paths remain unchanged.
Re-run after changing settings. The current generator selects which retained
motifs feed the Pourbaix calculation. Inspect ranking.csv for each trial's
generator, package version, pose and best eligible energy so far.

Search effort and convergence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Custom accepts max_candidates instead of a preset.
* Adaptive uses that cap and checks the best eligible energy after batches
  of batch_size = 24 trials. After the first eligible batch, patience = 5
  eligible batches without a cumulative improvement exceeding
  improvement_eV = 0.01 stop the search. Empty batches do not count.
  Dry runs report the candidate count before energy-based stopping.
  Inspect Search convergence and compare independent seeds. A plateau
  cannot establish a global minimum.
* Exhaustive removes the cap for finite grids. Preview the count and check
  available compute time and disk space. Native iterates prepared frames,
  requested anchor groups, representative primary sites, heights_A and
  tilts_deg. For one anchor it loops over rotations_deg. For two it tries
  each compatible second site in the nearest periodic image and rotates
  about the pair axis using tilts_deg. DockOnSurf traverses its Euler grid
  for every prepared frame, center, representative site and height. When
  single-H cleavage is enabled all admissible same-face H sites are tried.
  Overlaps and repeated coordinates are filtered. The grid excludes
  continuous random offsets and unlisted conformations. FAIR-Chem and
  Hybrid include continuous random sampling and offer no Exhaustive mode.

See the `DockOnSurf paper <https://doi.org/10.1021/acs.jcim.1c00256>`_,
`AdsorbML paper <https://doi.org/10.1038/s41524-023-01121-5>`_ and
`Open Catalyst placement code <https://github.com/facebookresearch/fairchem/tree/main/src/fairchem/data/oc>`_.

Sampling and ranking
~~~~~~~~~~~~~~~~~~~~

* The native generator uses DopingFlow and RDKit. Each atom is a possible anchor. Non-H pairs
  separated by 1.4 to 4.5 angstrom in the first conformer are candidates
  for paired binding. Top, bridge and hollow sites come from the exposed
  layer. Symmetry permutations reduce equivalent primary sites. Compatible
  second sites, heights, tilts, twists, lateral offsets and random orientations are sampled.
* Quick, Standard and Thorough cap the number of initial slab relaxations
  at 24, 128 and 512 per species and slab. Clean and isolated references
  are additional. Periodic overlap checks reject implausible starts.
  Optional dissociation moves a single H from C, N, O or S to the same
  slab. This conserves composition. A lone detached H can also be recognized
  after relaxation when enabled. Other connectivity changes are excluded.
  This is a limited cleavage search. It does not calculate barriers.
* Only converged, eligible structures are ranked. The relative energy is
  the relaxed total energy minus the lowest eligible energy for this slab
  and composition. The electronic adsorption estimate subtracts the relaxed
  clean slab and lowest converged isolated molecule of the same composition.
  Missing reference convergence leaves that estimate blank. Verify isolation,
  charge, spin and model accuracy. These energies omit solution corrections.
* Duplicate filtering compares energies within 0.02 eV and sorted periodic
  distances grouped by element and slab membership, clipped at 6 angstrom,
  within 0.12 angstrom. This approximate test can merge distinct motifs or
  retain equivalent ones. Binding labels estimate coordination from distances.
  Inspect the structures and repeat with larger budgets and different seeds.
* By default up to five distinct structures within 0.5 eV are kept.
  The species and slab output directory contains ranking.csv, settings.json,
  selected.json, retained VASP files and screening checkpoints. Rank one is
  the lowest sampled eligible structure. Raw totals across different slabs
  or compositions are not comparable. Re-run after changing surfaces,
  constraints, calculator or search settings.

Coverage handoff
~~~~~~~~~~~~~~~~

Open **Surface Pourbaix** and use **Adsorbates and mixtures**. Select counts
per species and review reservoirs. Keep only clean among built-in families
when all species are supplied by the automatic search. Include intermediate
counts for sequential parents. Single-molecule geometries are loaded from
selected.json for the matching slab and face and screened with the current
calculator. Higher counts combine independent placements with eligible
relaxed parents, including slab-preserving translations where available.
The parent budget and steric clashes limit combinations. Check actual
coverage rows for omissions. Re-screening allows changed geometries and
energies. Optional downstream DFT refinement uses the usual Pourbaix settings.

A split H remains part of the original molecular inventory. Its coverage
counts one parent molecule. To compete deprotonated species without that H,
add a separate species and balance its reference. For atomic H, O, OH or
water derived from water and CHE choose water and CHE only. The minimum
diagram describes the sampled states under the chosen reservoirs.
