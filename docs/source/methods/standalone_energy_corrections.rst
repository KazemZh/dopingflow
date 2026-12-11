Independent energy correction
=============================

The standalone postprocessor applies fitted M0, M1 and CCE corrections to
previously evaluated periodic bulk structures, including undoped oxygen-deficient
oxides. It does not generate, relax, or recalculate target structures.

Calibration
-----------

Run refs-build with the same energy Hamiltonian, including elemental Ce and
O2 for ceria. Fit each requested family using corrections-fit and the normal
[energy_correction] options. Separate TOML files in the same project directory
are convenient: one M0/M1 calibration configuration and one CCE configuration.
Successful fits (including admissible M0/M1 candidates from the same selection
run) are archived by backend signature and family under batch_models.
The existing active model remains available for the original workflow.
The latest successful archived fit for each family is selected by default.
A failed fit does not erase older successful models; inspect fit IDs and
calibration coverage before comparing. Archived fits require the same reference
fingerprint. Explicit historical parameter JSON files may also be selected,
with their missing reference fingerprint recorded in the output.

CeO2 and Ce2O3 can cover Ce4+ and Ce3+ for CCE, subject to phase and
experimental-data validation. M0/M1 still require the existing independent
calibration and cross-validation thresholds. Missing models are reported, not
fabricated. Run corrections-fit with model_family="cce", cce_states=["Ce3+",
"Ce4+"], and calibration_selection="references" to reuse compatible Ce oxides.

Input
-----

The simplest input is a directory of final structures and matching energy
files, for example::

    external_structures/
        Ce32O64.vasp
        Ce32O64.energy
        Ce32O63.vasp
        Ce32O63.energy

Each .energy (or .txt) file contains exactly one number: the total energy
of that entire structure in eV, not per atom. The full filename
(e.g. Ce32O64.vasp.energy) is also accepted. Ambiguous matches and missing
energies are reported per structure. XYZ/TRAJ can use stored energies.
Optional .energy.json files can carry energy_total_eV and original model
provenance, and matching .oxidation_states.json files can supply CCE valences.
The GUI previews the directory and lets the user choose the backend, model,
head and pristine parent from dropdowns. The user must confirm the external
energy provenance; the reference cache is not proof of historical provenance.
For CLI usage set structures_dir = "external_structures" in place of manifest
in [energy_correction_batch]. The directory is scanned non-recursively.

Alternatively, make a manifest CSV with one row per final geometry and total energy::

    structure_id,structure_path,energy_total_eV,parent_id,structure_sha256,oxidation_states_path,frame
    pristine,pristine.POSCAR,-100,pristine,,,
    defect,defect.POSCAR,-90,pristine,,,

The energies above are illustrative only. Paths in the CSV are relative to
the manifest. POSCAR/CIF require a supplied total energy in eV. ASE XYZ,
extended XYZ and trajectory files may use a stored energy from the chosen
frame (zero-based index required for multi-frame files). A supplied energy
must agree with any stored energy. Never supply eV/atom in the total-energy
column. No target calculator is invoked.

Set the following in a TOML file in the project root::

    [energy_correction_batch]
    manifest = "external_structures/energies.csv"
    methods = ["m0", "m1", "cce"]
    output_dir = "energy_correction_batch"
    parent_id = "pristine"
    delta_mu_O_eV = 0.0
    allow_unverified_energy_binding = false

    [energy_correction_batch.provenance]
    backend = "mace"
    model = "small"
    backend_package = "mace-torch"
    backend_package_version = "REPLACE_WITH_ACTUAL_VERSION"

Copy the real model, task, package and checkpoint SHA256 from the original
external calculation (when applicable). These fields can also be supplied per
manifest row and override the shared defaults. The optimizer need not match
because the geometry and its evaluated energy are imported. A matching original
structure SHA256 binds the energy to the geometry file (and the frame index).
If no original hash was stored, explicitly set allow_unverified_energy_binding
to true only if you can attest that the energy belongs to the supplied geometry.
A known mismatch is never accepted. This is not a proof of historical provenance.

CCE can read explicit formal oxidation states from a JSON array with one
number per atomic site in file order, e.g. [4, -2, -2] for CeO2.
Without it, the existing bond-valence/charge-balance assignment is used.
Assignments must be charge-neutral; failure is reported per structure/method.
Mixed-valence defective oxides require careful independent validation of local
formal oxidation states. The code does not infer a localized electron from
the vacancy position alone.

Run::

    dopingflow corrections-apply -c input.toml

Alternatively use the Energy Correction page in the Streamlit GUI. The
calibration and application TOMLs must be in the same project directory.

Output
------

The output contains corrected_energies.csv and corrected_energies.json.
Each row retains raw total energy, composition and provenance; each method
reports its correction, fit ID, feature vector, corrected total and formation
energies, and parameter uncertainty. Formation energies subtract raw elemental
references and are reported per supercell and atom. They are empirical estimates
of standard formation enthalpies, not finite-temperature Gibbs energies.

If parent_id is specified, the parent must be an imported row with the same
non-oxygen atom counts and at least as many oxygen atoms. The vacancy energy
is E(defect)-E(parent)+n*mu_O, with mu_O equal to the raw elemental O reference
plus the explicit physical shift. Corrected vacancy energies add
C(defect)-C(parent), with correlated parameter covariance propagated using
the reaction feature vector. The shift must not include another empirical
oxygen correction. No configurational entropy or pressure conversion is done
in the fixed-chemical-potential vacancy energy table; the separate optional
pressure-isotherm postprocessor is described below. Missing or invalid methods and structures have explicit
status/error fields; other rows continue. The GUI displays comparison plots
and exports the same CSV and JSON.


Automatic calibration and application
-------------------------------------

The GUI enables automatic calibration by default. Select the input directory,
calculator, correction families and experimental source, confirm the imported
energy provenance and press RUN. For existing CLI configurations, explicitly
opt in::

    [energy_correction_batch]
    structures_dir = "external_structures"
    auto_calibrate = true
    methods = ["m0", "m1", "cce"]
    experimental_source = "kingsbury"
    composition_calibration_selection = "references"
    cce_calibration_selection = "references"

For custom measurements use experimental_source = "custom" or
"kingsbury+custom" and experimental_data = "experimental_enthalpies.csv".
The CSV requires formula, formation_enthalpy, uncertainty, units, phase,
temperature and source. Experimental phases must match the reference crystal;
generic phase names do not prove phase identity.

The default mode reuses phase-matched Reference Build energies for ordinary
binary oxides. The default ``composition_calibration_strategy = "general"``
retains the eight-formula minimum and additional validated cation coverage for
M1. For a narrow chemistry such as CeO2-x, explicitly select **System-specific
(limited references)** in the Energy Correction GUI or set::

    [energy_correction_batch]
    auto_calibrate = true
    methods = ["m0", "m1", "cce"]
    composition_calibration_strategy = "system_specific"
    composition_calibration_selection = "references"
    cce_calibration_selection = "references"

This is an opt-in standalone batch policy. M0 and M1 are fitted separately
for each exact target cation set, using only phase-matched ordinary oxide
references within that chemistry. Directory and manifest selections are also
supported; automatic phase-resolved expansion remains a general-mode option.
M0 uses one coefficient per oxygen; M1 adds one coefficient per target cation
element. One independent formula per unknown is the mathematical minimum,
subject to full weighted-design rank, conditioning and coverage of all target
cations. For CeO2 and Ce2O3, M0 has one residual degree of freedom and M1 has
zero. M1 can reproduce both references but cannot be independently validated
by leaving either one out. No automatic M0/M1 superiority claim is made.
Incomplete leave-one-out scores are omitted, and the fit warning and strategy
are recorded in model provenance, fit reports, CSV/JSON and the GUI. Parameter
covariance reflects the experimental input uncertainty, not predictive model
error. System-specific M0/M1 models cannot be applied to a different cation
set. Unrelated references are not used; a failed M1 does not block M0 or CCE.
Phase, stability, uncertainty and backend-provenance checks remain in force.
CCE is unchanged by this option. CCE identifies formal site oxidation states from
explicit site labels or the existing charge-balance/bond-valence logic,
then groups targets by their cation chemistry and fits all required states.
If a combined CCE fit fails, individually supported state sets are tried.
If site assignment is ambiguous or unsuccessful, supply the matching
.oxidation_states.json file; no localization of vacancy electrons is assumed.
In vacancy reactions the parent and defect must use exactly the same fit.

The fit engine keeps automatic fits and calibration reports in separate
automatic_batch cache directories. The original active model is untouched.
Existing fitting cache checks determine reuse; changed experimental inputs
trigger revalidation. By default no new target or reference relaxation is
requested. Advanced calibration selections (directory, manifest,
phase_resolved) can evaluate new calibration structures, with the original
validation rules. These require the corresponding existing calibration
configuration and may access online structure providers. Explicit parameter
files override automatic calibration for the corresponding family.

Missing calibration coverage or unresolved site labels is reported in the
CSV/JSON and GUI instead of generating an unsupported correction. M1 results
are unavailable for targets whose cations lack the required fitted terms.


Optional missing-energy single points
-------------------------------------

The Energy Correction page has an always-visible experimental source radio
selector (Kingsbury, Kingsbury plus user experimental data, or user data only).
Enable "Calculate missing energies (single-point calculation / SPC)" when
some structures have no energy file. Existing supplied energies, including
embedded ASE energies, are not recalculated. Invalid or contradictory supplied
energies remain errors rather than silently triggering SPC.

SPC uses the reference cache backend, model and head, and requires the current
backend package version and any recorded local checkpoint hash to match.
The atomic positions and lattice are unchanged. CPU/GPU and CPU thread count
can be selected in Advanced settings. Results are saved in the output
spc_cache directory, keyed by input file hash, frame, reference identity and
execution settings; unchanged SPCs are reused. The output table records the
energy origin and cache information. No input structure or energy file is
overwritten. For named pretrained aliases without a recorded checkpoint
hash, compatibility is limited to the recorded alias, head and package version.

CLI settings in [energy_correction_batch]::

    calculate_missing_energies = true
    spc_device = "cpu"
    spc_omp_threads = 1

A single point is not a relaxation; corrected enthalpies of unrelaxed
geometries are not equilibrium formation enthalpies.


Corrected oxygen partial-pressure isotherms
------------------------------------------

The Energy Correction GUI enables a pressure isotherm by default; CLI users
can opt in using the following subsection::

    [energy_correction_batch.isotherm]
    enabled = true
    temperature_K = 1500.0
    log10_p_min = -20.0
    log10_p_max = 1.0
    pressure_points = 211
    population_mode = "boltzmann"
    include_o2 = true
    experiment_csv = ""

Select a pristine parent in the GUI or set parent_id in energy_correction_batch
(or its isotherm subsection). The analysis compares only structures with the
same exact cation counts and parent series. Without a parent, a unique cation
inventory is required and the oxygen-rich sampled structure is the reference
for vacancy counts, not necessarily a pristine phase. The lowest energy per
oxygen count is chosen separately for each method. Missing corrected energies
or inconsistent fit IDs prevent that method's curve instead of silently
dropping candidate configurations. Invalid imports and other series are listed
as exclusions.

At each pressure, the grand energy relative to the oxygen-rich minimum is
E(N_O)-E(N_parent)+(N_parent-N_O)*mu_O(T,p). The oxygen chemical potential
uses the existing NIST Shomate gas correction and ideal-gas pressure term
with standard pressure 1 bar. Raw energies use the 0 K electronic gas
reference; empirical 298 K calibrated energies use the 298 K enthalpy gas
origin. The separate O2 curve uses the existing chemistry-specific arithmetic
mean oxygen-reference calibration (minimum two references; its own phase
matching limitations apply); M0/M1/CCE instead use corrected solid energies
with the raw elemental oxygen reference, never adding that empirical O2
shift again. The fixed batch physical delta_mu_O_eV is not added to a sweep.

The default Boltzmann model assigns unit weight to each sampled minimum
using total supercell grand energies, not per-atom energies. It is a finite
sampled-cell approximation and does not include physical configurational
degeneracies or solid thermal free energies. The ground_state alternative
shows the sampled minimum grand-energy composition. Neither is a converged
bulk thermodynamic prediction. Results include O/cation ratio x, missing
oxygen count relative to the selected parent and fraction of missing sites.
The optional experimental CSV requires temperature_K, log10_pO2_over_p0
and x (O per cation), with points only from the selected temperature.

Outputs are corrected_x_vs_pO2.csv, corrected_x_vs_pO2.json and PNG (when
matplotlib is available). The GUI can regenerate the isotherm from existing
corrected_energies.json without relaxation, target SPC or M0/M1/CCE refitting.
The JSON records the source fingerprint, selected candidates, calibration
diagnostics and approximations; experimental data remain on their own grid
and are exported separately as corrected_x_vs_pO2_experiment.csv.


Continuous end-member and explicit sampled models
-------------------------------------------------

For a directory containing multiple sizes/morphologies, enable
`auto_match_parents = true` in the batch section. A manifest can include
`series_id` and explicit `parent_id` columns. Recognized single-cation
names such as CeO2_bulk_10_10_10 and CeO1.5_bulk_10_10_10 are grouped by
the matching suffix AND actual fixed cation inventory. Name-based matches
are suggestions: verify that the structures share the intended lattice and
morphology. Explicit manifest parents are retained. The isotherm series
selector can ignore stale global parent assignments from old reports.
If several groups exist, select one explicitly; no arbitrary nanoparticle
is chosen. Generate all series to separate folders with an index, not
a partition function across different systems.

For two end members of one common oxygen lattice, the optional continuous
model uses a linear enthalpy slope A=(E_reduced-E_rich)/(N_rich-N_reduced)
and minimizes G(v)+v*mu_O, with G(v)=A*v-kBT*S(v)/kB. Ideal oxygen mixing
uses N_rich sites and vacancy fraction v/N_rich. Optional cation-valence
mixing uses N_redox sites, fraction 2v/(z*N_redox), and positive integer
valence decrease z. It assumes all selected sites initially have the
higher valence; this is a physical assumption, not an oxidation-state
prediction. Example for ceria::

    [energy_correction_batch.isotherm]
    enabled = true
    population_mode = "end_member"
    entropy_model = "oxygen_cation"
    redox_cation = "Ce"
    cation_charge_change = 1
    temperature_K = 1500.15
    series_id = "Ce: bulk_10_10_10 | Ce=1000"
    parent_id = ""
    experiment_csv = "experimental.csv"
    experiment_temperature_tolerance_K = 0.5

The model clips the equilibrium to the endpoint composition interval and
rejects insufficient redox capacity. It does not infer actual intermediate
energies or distinguish a different crystalline phase from the common-lattice
approximation. With more than two sampled oxygen counts, use the existing
boltzmann or ground_state option. Ideal entropy in these discrete models
uses independent-site binomial multiplicities of the sampled minimum, not
exact orbit degeneracies. Exact configurational sampling, interactions,
solid phonons and electronic free energies are not provided here.
No correction coefficient or model is fitted to the pressure experiment.

The JSON includes the geometry/size label, sampled oxygen-count count,
endpoint removal enthalpy, sampled free-energy hull vertices, static/free
energy excess relative to the endpoint line, and the pressure MAE at
interior experimental compositions for the continuous entropy model.
The experimental temperature may be chosen exactly or matched to the
nearest within a configurable tolerance (default 0.5 K, actual temperature
recorded). The MAE excludes endpoint/clipped compositions and is a
comparison, not calibration. Bulk experiments are not necessarily suitable
for comparison to surfaces or nanoparticles. The existing gas convention,
raw/O2/solid correction separation and provenance checks are unchanged.

Use **Update isotherm from saved energies** to analyze old results without
rerunning target calculations. **Generate separate isotherms for all
recognized series** writes each to its own subfolder in isotherm_series.

The assumed continuous free-energy curve and solid oxygen chemical potential
are recorded separately from sampled-energy diagnostics and can be exported
from the GUI. Endpoint divergences are stored as null, not finite estimates.


End-member entropy reference convention
---------------------------------------

The continuous model supports two entropy reference conventions via
`entropy_reference` in the isotherm configuration:

* `absolute_ideal` (default, backward compatible): use the full ideal
  oxygen-site and/or redox-site mixing entropy.
* `end_member_normalized`: subtract the linear interpolation of endpoint
  ideal entropies. For vacancy count v and maximum sampled count V,
  S_eff(v) = S_ideal(v) - (v/V) S_ideal(V); the oxygen-rich reference has
  zero ideal entropy by construction. The supplied endpoint energies
  approximate the endpoint Gibbs energies. This preserves both input
  endpoint energies at finite T and changes dG/dv by +T S_ideal(V)/V.

For undoped ceria with oxygen_cation mixing, Ce as redox cation, valence
change 1 and x from 1.5 to 2, this is the ideal portion of Eq. (23) of
Sai Gautam, Stechel and Carter, Advanced Theory and Simulations (2020),
DOI 10.1002/adts.202000112 (L0=L1=0). The paper also includes excess
interactions and competing phases, which this option does not implement.
At fixed x and identical input energies/gas convention, the normalized
pressure shifts by -2 S_ideal(V)/(V k_B ln(10)), about -1.954 decades for
ceria, regardless of T. No empirical fitting to experimental isotherms
is performed. The option is generalized to the selected ideal sublattices
and is restricted to continuous end-member mode. Discrete sampled models
retain their original multiplicity convention. All diagnostics, inverse
pressure errors and exported curves use the same selected convention.

Example (other settings as above)::

    [energy_correction_batch.isotherm]
    population_mode = "end_member"
    entropy_model = "oxygen_cation"
    entropy_reference = "end_member_normalized"
    redox_cation = "Ce"
    cation_charge_change = 1

Use the saved-energies update button to compare conventions without
recomputing or refitting solid energies.
