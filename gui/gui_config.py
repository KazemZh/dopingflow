# gui/gui_config.py

SUPER_CELL_PRESETS = {
    "Smoke test (3,1,1)": (3, 1, 1),
    "Medium (4,1,1)": (4, 1, 1),
    "Larger (5,1,1)": (5, 1, 1),
}

DOPING_MODE_CHOICES = ["explicit", "enumerate"]

# Keep these as *allowed dopants* for dropdowns
ALLOWED_DOPANTS = ["Sb", "Ti", "Zr", "Nb", "Zn", "Ni", "Mn", "Ba", "W"]

# Typical run presets
RUN_PRESETS = {
    "Smoke test (refs → filter)": {"from": "refs", "until": "filter"},
    "Full workflow (refs → phase-diagram)": {"from": "refs", "until": "phase-diagram"},
    "Full workflow + vacancies": {"from": "refs", "until": "vacancies"},
    "Vacancies only": {"from": "vacancies", "until": "vacancies"},
    "Scan → Relax": {"from": "scan", "until": "relax"},
    "Filter only (recompute)": {"from": "filter", "until": "filter"},
}

STEP_KEYS = [
    "refs",
    "corrections",
    "generate",
    "scan",
    "relax",
    "filter",
    "bandgap",
    "formation",
    "collect",
    "alloy-hull",
    "phase-diagram",
    "vacancies",
]

# -----------------------------
# Shared backend / execution choices
# -----------------------------
BACKEND_CHOICES = ["m3gnet", "uma", "mace", "grace", "dpa4", "dpa4c"]
DEVICE_CHOICES = ["cpu", "cuda"]
OPTIMIZER_CHOICES = ["bfgs", "lbfgs", "fire", "mdmin", "quasinewton"]

UMA_MODEL_CHOICES = ["uma-s-1p2", "uma-s-1p1", "uma-m-1p1"]
UMA_TASK_CHOICES = ["omat", "oc20", "oc22", "oc25", "omol", "odac", "omc"]

MACE_MODEL_CHOICES = [
    "small",
    "medium",
    "large",
    "small-0b",
    "medium-0b",
    "small-0b2",
    "medium-0b2",
    "large-0b2",
    "medium-0b3",
    "medium-mpa-0",
    "small-omat-0",
    "medium-omat-0",
    "mace-matpes-pbe-0",
    "mace-matpes-r2scan-0",
    "mh-0",
    "mh-1",
]

GRACE_MODEL_CHOICES = [
    "GRACE-1L-OMAT",
    "GRACE-1L-OMAT-M-base",
    "GRACE-1L-OMAT-M",
    "GRACE-1L-OMAT-L-base",
    "GRACE-1L-OMAT-L",
    "GRACE-2L-OMAT",
    "GRACE-2L-OMAT-M-base",
    "GRACE-2L-OMAT-M",
    "GRACE-2L-OMAT-L-base",
    "GRACE-2L-OMAT-L",
    "GRACE-1L-OAM",
    "GRACE-1L-OAM-M",
    "GRACE-1L-OAM-L",
    "GRACE-2L-OAM",
    "GRACE-2L-OAM-M",
    "GRACE-2L-OAM-L",
    "GRACE-1L-SMAX-L",
    "GRACE-1L-SMAX-OMAT-L",
    "GRACE-2L-SMAX-M",
    "GRACE-2L-SMAX-L",
    "GRACE-2L-SMAX-OMAT-M",
    "GRACE-2L-SMAX-OMAT-L",
]

CHOICES = {
    "doping.mode": ["explicit", "enumerate"],

    "references.reference_mode": ["metal", "oxide"],
    "references.device": DEVICE_CHOICES,
    "references.backend": BACKEND_CHOICES,
    "references.optimizer": OPTIMIZER_CHOICES,
    "references.oxygen_mode": ["O-rich", "O-poor"],

    "sequential.mode": ["full", "recompute_energies"],

    "scan.mode": ["auto", "exact", "sample"],
    "scan.device": DEVICE_CHOICES,
    "scan.backend": BACKEND_CHOICES,

    "relax.device": DEVICE_CHOICES,
    "relax.backend": BACKEND_CHOICES,
    "relax.optimizer": OPTIMIZER_CHOICES,

    "relax.relax_mode": ["atoms", "full", "isotropic", "volume", "shape", "xy", "cell_only"],
    "relax.cell_filter": ["frechet", "unit", "exp"],


    "filter.mode": ["window", "topn"],
    "formation.normalize": ["total", "per_dopant", "per_host"],
    "energy_correction.experimental_source": [
        "kingsbury",
        "kingsbury+custom",
        "custom",
    ],
    "energy_correction.model_family": ["manual", "m0", "m1", "auto", "cce"],
    "energy_correction.calibration_selection": ["directory", "manifest", "phase_resolved"],
    "vacancies.parent_source": ["selected_candidates", "directory"],
    "vacancies.search_method": ["enumeration", "monte-carlo"],
    "vacancies.count_mode": ["all_reachable", "nominal"],
    "vacancies.enumeration_mode": ["auto", "exact", "sample"],
    "vacancies.mc_run_mode": ["fixed", "converged", "combined"],
    "vacancies.backend": BACKEND_CHOICES,
    "vacancies.device": DEVICE_CHOICES,
    "vacancies.energy_normalization": ["total", "per_atom", "per_vacancy"],
    "vacancies.oxygen_reference_mode": [
        "global",
        "chemistry-specific",
        "reference_file",
        "same_calculator",
        "explicit",
        "none",
    ],
    "vacancies.oxygen_calibration_experimental_source": [
        "kingsbury",
        "kingsbury+custom",
        "custom",
    ],
    "vacancies.solid_configurational_entropy": ["none", "ideal", "configurational"],
    "vacancies.static_energy_source": ["relaxed_only", "relaxed_or_single_point"],
    "vacancies.oxygen_standard_state_mode": ["none", "nist_shomate", "user_table"],
    "vacancies.optimizer": OPTIMIZER_CHOICES,
    "vacancies.relax_mode": ["atoms", "full", "isotropic", "volume", "shape", "xy", "cell_only"],
    "vacancies.cell_filter": ["frechet", "unit", "exp"],
}

DEFAULTS = {
    "structure": {
        "outdir": "random_structures",
    },
    "references": {
        "reference_mode": "metal",
        "skip_if_done": True,

        "fmax": 0.02,
        "max_steps": 300,
        "tf_threads": 1,
        "omp_threads": 1,

        "device": "cpu",
        "gpu_id": 0,
        "backend": "m3gnet",
        "model": "default",
        "task": "",
        "optimizer": "bfgs",

        "host": "SnO2",
        "host_dir": "reference_structures/oxides",
        "supercell": [5, 2, 1],

        "metal_ref": ["Sn", "Sb", "Ti", "Zr", "Nb"],
        "metals_dir": "reference_structures/metals",

        "oxides_ref": ["Sb2O5", "TiO2", "ZrO2", "Nb2O5"],
        "oxides_dir": "reference_structures/oxides",

        "gas_ref": "O2",
        "gas_dir": "reference_structures/gas",
        "oxygen_mode": "O-rich",
        "oxygen_reference_correction_ev": 0.0,
        "delta_mu_O_ev": 0.0,
    },
    "generate": {
        "poscar_order": ["Zr", "Ti", "Sb", "Sn", "O"],
        "seed_base": 0,
    },
    "doping": {
        "mode": "explicit",
        "host_species": "Sn",
        "compositions": [{"Sb": 5.0, "Ti": 5.0}],
        # enumerate-mode defaults:
        "must_include": ["Sb"],
        "dopants": ["Ti", "Zr", "Sb"],
        "max_dopants_total": 2,
        "allowed_totals": [5, 10, 15],
        "levels": [5, 10],
    },
    "sequential": {
        "outdir": "sequential_structures",
        "mode": "full",
    },    
    "scan": {
        "backend": "m3gnet",
        "model": "default",
        "task": "",
        "poscar_in": "POSCAR",
        "topk": 15,
        "symprec": 1e-3,
        "n_workers": 12,
        "chunksize": 50,
        "max_enum": 300_000,
        "max_unique": 100_000,
        "anion_species": ["O"],
        "skip_if_done": True,
        "mode": "auto",
        "sample_budget": 20000,
        "sample_batch_size": 256,
        "sample_patience": 4000,
        "sample_seed": 42,
        "sample_max_saved": 50000,
        "device": "cpu",
        "gpu_id": 0,
    },
    "relax": {
        "backend": "m3gnet",
        "model": "default",
        "task": "",
        "optimizer": "bfgs",
        "fmax": 0.05,
        "max_steps": 300,
        "n_workers": 6,
        "tf_threads": 1,
        "omp_threads": 1,
        "skip_if_done": True,
        "skip_candidate_if_done": True,
        "device": "cpu",
        "gpu_id": 0,
        "relax_mode": "atoms",
        "cell_filter": "frechet",
    },
    "filter": {
        "mode": "window",
        "window_meV": 50.0,
        "max_candidates": 12,
        "skip_if_done": True,
    },
    "bandgap": {
        "enabled": True,
        "skip_if_done": True,
        "cutoff": 8.0,
        "max_neighbors": 12,
        "n_workers": 1,
        "device": "cpu",
        "gpu_id": 0,
        "batch_size": 32,
    },
    "formation": {
        "skip_if_done": True,
        "normalize": "per_dopant",
        "relative_enabled": False,
        "endpoint_x": "auto",
    },
    "energy_correction": {
        "enabled": False,
        "experimental_source": "kingsbury",
        "experimental_data": "",
        "dataset_cache_dir": "",
        "calibration_manifest": "reference_structures/corrections/calibration_manifest.csv",
        "correction_terms": ["oxide"],
        "allow_element_terms": False,
        "model_family": "manual",
        "cce_states": [],
        "m1_elements": "workflow",
        "calibration_selection": "manifest",
        "calibration_dir": "calibration_structures",
        "auto_fetch_phase_structures": False,
        "optimade_base_url": "https://optimade.materialsproject.org/v1",
        "min_element_compounds": 3,
        "min_element_stoichiometries": 3,
        "min_cv_improvement_eV_per_atom": 0.01,
        "require_cv_one_standard_error": True,
        "exclude_polyanions": [
            "SO4",
            "SO3",
            "CO3",
            "NO3",
            "NO2",
            "OCl3",
            "ClO3",
            "ClO4",
            "HO",
            "ClO",
            "SeO3",
            "TiO3",
            "TiO4",
            "WO4",
            "SiO3",
            "SiO4",
            "Si2O5",
            "PO3",
            "PO4",
            "P2O7",
        ],
        "max_relative_experimental_uncertainty": 0.10,
        "max_calculated_e_above_hull_eV_per_atom": 0.10,
        "allow_phase_mismatch": False,
        "allow_legacy_candidate_provenance": False,
        "reuse_fitted": True,
        "min_degrees_of_freedom": 1,
        "min_term_support": 2,
        "max_condition_number": 1.0e8,
        "poor_fit_rmse_warning_eV_per_atom": 0.20,
    },
    "phase_diagram": {
        "skip_if_done": True,
        "stable_threshold_eV_per_atom": 1.0e-8,
        "include_vacancy_minima": False,
        "vacancy_results_directory": "",
    },
    "vacancies": {
        "enabled": True,
        "parent_source": "selected_candidates",
        "parent_directory": "",
        "include_parent_reference": True,
        "skip_if_done": True,
        "resume": True,
        "count_mode": "all_reachable",
        "host_species": "Sn",
        "host_oxidation_state": 4,
        "vacancy_species": "O",
        "vacancy_compensation_charge": 2,
        "oxidation_state_elements": ["Sb", "Nb", "In", "Ta", "Ce", "Ru", "Mn"],
        "oxidation_state_values": [[3, 5], [5], [3], [5], [3, 4], [3, 4, 5], [2, 3, 4]],
        "extra_vacancies": 0,
        "max_vacancies_cap": 8,
        "symprec": 1.0e-3,
        "angle_tolerance": 5.0,
        "mapping_tolerance": 1.0,
        "search_method": "enumeration",
        "supercell": [1, 1, 1],
        "enumeration_mode": "auto",
        "max_exact_raw_configs": 300000,
        "max_exact_unique_configs": 100000,
        "sample_budget": 20000,
        "sample_batch_size": 256,
        "sample_patience": 4000,
        "sample_seed": 42,
        "sample_max_saved": 50000,
        "minimum_vacancy_distance": 0.0,
        "mc_temperature_K": 300.0,
        "mc_annealing": False,
        "mc_initial_temperature_K": 1200.0,
        "mc_annealing_hold_steps": 500,
        "mc_annealing_steps": 2000,
        "mc_run_mode": "combined",
        "mc_max_steps": 10000,
        "mc_patience": 2000,
        "mc_improvement_tolerance_eV": 1.0e-5,
        "mc_energy_window_eV": 0.5,
        "mc_cation_move_weight": 0.5,
        "mc_vacancy_move_weight": 0.5,
        "backend": "m3gnet",
        "model": "default",
        "task": "",
        "device": "cpu",
        "gpu_id": 0,
        "n_workers": 1,
        "tf_threads": 1,
        "omp_threads": 1,
        "chunksize": 25,
        "topk_per_vacancy_count": 15,
        "energy_normalization": "per_vacancy",
        "optimizer": "bfgs",
        "fmax": 0.05,
        "max_steps": 300,
        "relax_mode": "atoms",
        "cell_filter": "frechet",
        "static_thermodynamic_analysis": False,
        "apply_fitted_energy_correction": False,
        "allow_legacy_energy_correction_provenance": False,
        "oxygen_reference_mode": "reference_file",
        "oxygen_reference_file": "reference_structures/reference_energies.json",
        "oxygen_reference_structure": "reference_structures/gas/O2.POSCAR",
        "oxygen_reference_relax": False,
        "allow_unverified_oxygen_reference": False,
        "oxygen_calibration_experimental_source": "kingsbury",
        "oxygen_calibration_experimental_data": "",
        "oxygen_calibration_dataset_cache_dir": "",
        "oxygen_calibration_min_references": 2,
        "oxygen_calibration_include_host_oxide": True,
        "solid_configurational_entropy": "none",
        "delta_mu_O_min_eV": -3.0,
        "delta_mu_O_max_eV": 0.0,
        "delta_mu_O_points_eV": [0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0],
        "thermodynamic_tolerance_eV": 1.0e-8,
        "static_energy_source": "relaxed_only",
        "exclude_unconverged": True,
        "pressure_mapping": True,
        "temperatures_K": [300.0, 600.0, 900.0, 1200.0, 1500.0],
        "standard_oxygen_pressure_bar": 1.0,
        "log10_pO2_min_bar": -30.0,
        "log10_pO2_max_bar": 1.0,
        "log10_pO2_step": 0.5,
        "oxygen_standard_state_mode": "nist_shomate",
        "oxygen_standard_state_temperatures_K": [],
        "oxygen_standard_state_delta_mu_eV_per_O": [],
    },
}


def dpa_model_value(value):
    """Preserve official model names and custom checkpoint paths."""
    from dopingflow.dpa_models import is_dpa_model_name
    value = str(value or "").strip()
    return value if is_dpa_model_name(value) or value.lower().endswith((".pt", ".pt2")) else ""


def dpa_model_input(column, backend, value, key_prefix):
    from dopingflow.dpa_models import (default_dpa_model, get_dpa_model_choices, is_dpa_model_name,
                                      available_dpa_deployments, deployment_spec)
    current = dpa_model_value(value)
    if is_dpa_model_name(current) and not is_dpa_model_name(current, backend):
        current = ""
    originals = get_dpa_model_choices(backend)
    choices = (*originals, *available_dpa_deployments(backend))
    if is_dpa_model_name(current, backend) and current not in choices:
        choices = (*choices, current)
    custom = "Custom checkpoint path…"
    options = [*choices, custom]
    selected = current if current in choices else (custom if current or not choices else default_dpa_model(backend, originals))
    if not choices:
        column.info("No automatic checkpoints currently listed. Use a custom local checkpoint or refresh the checkpoint catalog in MLIP Benchmarking.")
    selected = column.selectbox(
        f"{backend.upper()} checkpoint", options, index=options.index(selected),
        key=f"{key_prefix}_{backend}_catalog",
        format_func=lambda name: (f"{deployment_spec(name)[2]} | {deployment_spec(name)[0]} | {deployment_spec(name)[1].upper()}" if deployment_spec(name) else name),
        help="Original checkpoints download on first use. Local frozen/compressed DPA4C exports appear with their device label. Choose a matching calculator device; prepare exports with python -m dopingflow.dpa_models --prepare cpu (or cuda).",
    )
    if selected != custom:
        spec = deployment_spec(selected)
        if spec:
            column.caption(f"Prepared {spec[0]} archive for {spec[1].upper()}; select the same device below.")
        elif backend == "dpa4c" and "OMol25" in selected:
            column.caption("Molecular model: validate charge/spin inputs and training domain before use.")
        elif backend == "dpa4c" and "NLH-SiC" in selected:
            column.caption("Specialized SiC model; check species and training domain.")
        return selected
    return column.text_input(
        "Custom checkpoint (.pt / .pt2)", value=current if current not in choices else "",
        key=f"{key_prefix}_{backend}_custom",
        help="Use a trusted local energy checkpoint. A .pt2 export must match the runtime device.",
    ).strip()


def dpa_head_input(column, backend, model, value, key_prefix):
    from dopingflow.dpa_models import is_dpa_model_name
    if is_dpa_model_name(model, backend):
        column.selectbox("DeePMD head", ["Single task (automatic)"],
                         key=f"{key_prefix}_{backend}_single_head", disabled=True)
        return ""
    return column.text_input(
        "DeePMD head (optional)", value=str(value or ""),
        key=f"{key_prefix}_{backend}_custom_head",
        help="Leave blank for a single-task model; otherwise enter its exact custom head.",
    ).strip()


def dpa_inputs(model_column, task_column, backend, saved, key_prefix):
    same_backend = str(saved.get("backend", "")).lower() == backend
    model = dpa_model_input(model_column, backend, saved.get("model") if same_backend else "", key_prefix)
    task = dpa_head_input(task_column, backend, model, saved.get("task") if same_backend else "", key_prefix)
    return model, task
