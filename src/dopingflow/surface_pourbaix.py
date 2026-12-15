"""Surface electrochemistry stage: state sampling + CHE surface Pourbaix diagrams."""

from __future__ import annotations

from collections import Counter
import gc
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from pymatgen.core import Structure

from dopingflow.surface import _select_fixed_atom_indices
from dopingflow.surface_pourbaix_config import (
    SurfacePourbaixTarget,
    discover_surface_pourbaix_targets,
    parse_surface_pourbaix_config,
    preview_surface_pourbaix_targets,
    resolve_surface_pourbaix_output_dir,
    resolve_surface_pourbaix_source_summary,
)
from dopingflow.surface_pourbaix_states import (
    enumerate_surface_states,
    ml_reference_energy,
    screen_state,
)
from dopingflow.surface_pourbaix_postprocess import (
    analyze_relaxed_surface_state_path,
)
from dopingflow.surface_pourbaix_thermo import (
    KB_EV_K, build_surface_pourbaix_grid,
    summarize_stable_domains,
    surface_state_delta_g_eV,
    value_grid,
)
from dopingflow.surface_staged import _prepare_calculator, parse_surface_config

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


def _scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, sort_keys=True, default=str)


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _coverage_text(value: Any) -> str:
    number = _finite_float(value)
    if number is None:
        return ""
    if abs(number - round(number)) <= 1e-8:
        return f"{int(round(number))}%"
    return f"{number:.1f}%"


def surface_state_display_label(state: Mapping[str, Any]) -> str:
    """Human-readable thermodynamic phase label for plots/tables.

    Arrangement IDs remain available separately for provenance. When
    post-relaxation validation is available, the relaxed final chemistry takes
    precedence over the originally generated state label.
    """
    value = state.get("final_state_label")
    final_label = str(value).strip() if value is not None and pd.notna(value) else ""
    if final_label:
        return final_label
    family = str(
        state.get("final_family", state.get("family", state.get("stable_family", "")))
    ).strip()
    if family == "clean":
        return "Clean"

    if family.startswith("ads:"):
        return f"{family[4:]}* — {_coverage_text(state.get('actual_coverage_pct'))}"
    if family == "mixed-H-CO":
        return f"H* {_coverage_text(state['actual_h_coverage_pct'])} + CO* {_coverage_text(state['actual_co_coverage_pct'])}"
    if family == "mixed-O-OH":
        o_cov = _coverage_text(state.get("actual_o_coverage_pct"))
        oh_cov = _coverage_text(state.get("actual_oh_coverage_pct"))
        if o_cov and oh_cov:
            return f"Mixed O*/OH* — {o_cov} O* + {oh_cov} OH*"
        return "Mixed O*/OH*"

    family_names = {
        "protonated": "Protonated lattice O",
        "H": "H*", "CO": "CO*",
        "O": "O*",
        "OH": "OH*",
        "H2O": "H₂O*",
    }
    name = family_names.get(family, family or "Surface state")
    coverage = _coverage_text(state.get("actual_coverage_pct"))
    return f"{name} — {coverage}" if coverage else name


def _annotate_grid_with_state_metadata(
    grid: pd.DataFrame,
    states: list[dict[str, Any]],
) -> pd.DataFrame:
    """Attach coverage/side metadata for the stable state at each U-pH point."""
    if grid.empty:
        return grid
    by_id = {str(row["state_id"]): row for row in states}
    output = grid.copy()
    metadata_keys = (
        "requested_coverage_pct",
        "actual_coverage_pct",
        "adsorbate_name", "molecule_count", "eligible_binding_sites", "coverage_json", "poses_json", "parents_json", "water_count",
        "actual_h_coverage_pct", "actual_co_coverage_pct",
        "requested_o_coverage_pct",
        "requested_oh_coverage_pct",
        "actual_o_coverage_pct",
        "actual_oh_coverage_pct",
        "resolved_placement_side",
        "requested_placement_side",
        "resolved_protonation_side",
        "requested_protonation_side",
        "protonation_side_selection_reason",
        "side_target_species",
        "eligible_surface_oxygen_sites",
        "eligible_protonation_oxygen_sites",
        "eligible_surface_cation_sites",
        "eligible_adsorbate_cation_sites",
        "surface_site_selection",
        "surface_layer_gap_A",
        "surface_window_A",
        "arrangement_id",
        "symmetry_unique_arrangements",
        "symmetry_operations",
        "state_status",
        "pourbaix_eligible",
        "final_family",
        "final_state_label",
        "postprocess_reason",
        "n_protonated_lattice_O",
        "n_surface_O",
        "n_surface_OH",
        "n_surface_H2O",
        "n_surface_O2",
        "n_surface_OOH_like",
        "n_desorbed_O",
        "n_desorbed_OH",
        "n_desorbed_H2O",
        "n_desorbed_O2",
        "n_unbound_H",
        "n_H2_like",
        "final_protonated_coverage_pct",
        "final_o_coverage_pct",
        "final_oh_coverage_pct",
        "final_h2o_coverage_pct",
        "final_o2_oxygen_coverage_pct",
        "final_total_bound_added_O_coverage_pct",
    )
    for key in metadata_keys:
        output[key] = [
            _scalar(by_id.get(str(state_id), {}).get(key))
            for state_id in output["stable_state_id"]
        ]
    output["stable_state_label"] = [
        surface_state_display_label(by_id.get(str(state_id), {}))
        for state_id in output["stable_state_id"]
    ]
    return output


def _record_from_state(
    target: SurfacePourbaixTarget,
    state: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    record = dict(
        surface_id=target.surface_id,
        target_id=target.target_id,
        parent_id=target.parent_id,
        source_stage=target.source_stage,
        source_structure_path=str(target.structure_path),
        state_id=state["state_id"],
        family=state["family"],
        delta_n_H=int(state["delta_n_H"]),
        delta_n_O=int(state["delta_n_O"]), n_CO=int(state.get("n_CO", 0)),
        proton_electron_pairs=int(state["proton_electron_pairs"]),
        arrangement_id=int(state["arrangement_id"]),
        site_indices_json=json.dumps(state["site_indices"]),
        site_sides_json=json.dumps(state["site_sides"]),
        ml_status=result.get("status"),
        ml_energy_eV=result.get("energy_eV"),
        ml_converged=result.get("converged"),
        ml_final_fmax_eV_per_A=result.get("final_fmax_eV_per_A"),
        ml_optimizer_steps=result.get("optimizer_steps"),
        ml_checkpoint_reused=result.get("checkpoint_reused"),
        ml_initial_structure_path=result.get("initial_structure_path", ""),
        ml_structure_path=result.get("structure_path", ""),
        dft_energy_eV=None,
        dft_reused=None,
        dft_artifact="",
        requested_state_label=surface_state_display_label(state),
    )
    # Sampling provenance is kept explicitly so coverage rounding, automatic side
    # selection, and symmetry reduction are visible in the final CSV rather than
    # being hidden implementation details.
    for key in (
        "requested_coverage_pct",
        "actual_coverage_pct",
        "adsorbate_name", "molecule_count", "eligible_binding_sites", "coverage_json", "poses_json", "parents_json", "water_count",
        "actual_h_coverage_pct", "actual_co_coverage_pct",
        "requested_o_coverage_pct",
        "requested_oh_coverage_pct",
        "actual_o_coverage_pct",
        "actual_oh_coverage_pct",
        "requested_placement_side",
        "resolved_placement_side",
        "requested_protonation_side",
        "resolved_protonation_side",
        "protonation_side_selection_reason",
        "side_target_species",
        "top_dopant_depth_A",
        "bottom_dopant_depth_A",
        "side_selection_reason",
        "eligible_surface_oxygen_sites",
        "eligible_protonation_oxygen_sites",
        "eligible_surface_cation_sites",
        "eligible_adsorbate_cation_sites",
        "surface_site_selection",
        "surface_layer_gap_A",
        "surface_window_A",
        "eligible_protonation_site_indices",
        "eligible_protonation_site_sides",
        "eligible_adsorbate_site_indices",
        "eligible_adsorbate_site_sides",
        "raw_arrangements_total",
        "raw_arrangements_examined",
        "symmetry_unique_arrangements",
        "symmetry_operations",
        "adsorption_site_types", "co_seed_angles_deg", "co_starting_poses",
        "o_site_indices",
        "oh_site_indices",
    ):
        if key in state:
            record[key] = _scalar(state[key])
    for key in (
        "miller_h", "miller_k", "miller_l", "termination_id", "termination_label",
        "host_species", "dopant_species_json", "structure_kind", "n_oxygen_vacancies",
        "composition_tag", "candidate",
    ):
        if key in target.metadata:
            record[key] = _scalar(target.metadata[key])
    return record


def _select_dft_candidates(records: list[dict[str, Any]], cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    window = float(cfg["dft"]["candidate_window_eV"])

    def gap(row: Mapping[str, Any]) -> float:
        try:
            value = float(row.get("minimum_deltaG_above_stable_ml_eV", math.inf))
            return value if math.isfinite(value) else math.inf
        except (TypeError, ValueError):
            return math.inf

    candidates = [
        row
        for row in records
        if bool(row.get("pourbaix_eligible", True))
        and (row["family"] == "clean" or gap(row) <= window)
    ]
    candidates.sort(key=lambda row: (
        0 if row["family"] == "clean" else 1,
        gap(row),
        str(row["state_id"]),
    ))
    return candidates[: int(cfg["dft"]["max_states_per_surface"])]


def _leaching_rows(
    target: SurfacePourbaixTarget,
    domains: pd.DataFrame,
    records: list[dict[str, Any]],
    energy_level: str,
) -> list[dict[str, Any]]:
    by_id = {row["state_id"]: row for row in records}
    output = []
    for _, domain in domains.iterrows():
        row = by_id[str(domain["state_id"])]
        metadata = {
            key: _scalar(value)
            for key, value in target.metadata.items()
            if key != "surface_id"
        }
        output.append({
            **metadata,
            "surface_id": f"{target.surface_id}/electrochem_{row['state_id']}",
            "parent_surface_id": target.surface_id,
            "target_id": target.target_id,
            "parent_id": target.parent_id,
            "pourbaix_state_id": row["state_id"],
            "pourbaix_family": row.get("final_family", row["family"]),
            "pourbaix_state_label": row.get(
                "final_state_label", row.get("requested_state_label", "")
            ),
            "pourbaix_state_status": row.get("state_status", ""),
            "pourbaix_energy_level": energy_level,
            "pourbaix_delta_n_H": row["delta_n_H"],
            "pourbaix_delta_n_O": row["delta_n_O"],
            "pourbaix_grid_fraction": float(domain["grid_fraction"]),
            "pourbaix_pH_min_stable": float(domain["pH_min_stable"]),
            "pourbaix_pH_max_stable": float(domain["pH_max_stable"]),
            "pourbaix_potential_min_V_stable": float(domain["potential_min_V_stable"]),
            "pourbaix_potential_max_V_stable": float(domain["potential_max_V_stable"]),
            "pourbaix_structure_path": row["ml_structure_path"],
        })
    return output



def _effective_surface_workers(
    cfg: Mapping[str, Any],
    n_targets: int,
) -> tuple[int, str]:
    """Resolve safe surface-level concurrency for the current backend."""
    requested = max(1, int(cfg.get("surface_workers", 1)))
    if not bool(cfg.get("parallel_surfaces", False)):
        return 1, "parallel surface execution disabled"
    if int(n_targets) <= 1:
        return 1, "only one surface selected"

    device = str(cfg.get("screen", {}).get("device", "cpu")).strip().lower()
    if device == "cuda":
        return 1, (
            "single-GPU safety: multiple independent ML model copies on one CUDA "
            "device are not launched concurrently"
        )

    dft = dict(cfg.get("dft", {}) or {})
    if bool(dft.get("enabled", False)) and bool(dft.get("execute", False)):
        return 1, (
            "DFT execution enabled: local process-level surface parallelism is "
            "disabled to avoid nested GPAW/MPI oversubscription"
        )

    workers = min(requested, int(n_targets))
    return workers, f"CPU surface-level process parallelism ({workers} workers)"


def _surface_result_payload(
    target: SurfacePourbaixTarget,
    records: list[dict[str, Any]],
    chosen_grid: pd.DataFrame,
    domains: pd.DataFrame,
    leaching_rows: list[dict[str, Any]],
    energy_level: str,
) -> dict[str, Any]:
    return {
        "surface_id": target.surface_id,
        "safe_id": target.safe_id,
        "records": records,
        "grid_records": chosen_grid.to_dict(orient="records"),
        "grid_columns": list(chosen_grid.columns),
        "domain_records": domains.to_dict(orient="records"),
        "domain_columns": list(domains.columns),
        "leaching_rows": leaching_rows,
        "energy_level": energy_level,
    }


def _run_one_surface(
    target: SurfacePourbaixTarget,
    cfg: Mapping[str, Any],
    surface_cfg: Mapping[str, Any],
    h2_ml: float,
    h2o_ml: float,
    potentials: list[float],
    ph_values: list[float],
    dft_references: tuple[float | None, float | None],
    calculator: Any,
) -> dict[str, Any]:
    """Evaluate one surface completely.

    The function writes only inside this surface's own directory, which makes it
    safe to execute different surfaces in independent worker processes.
    """
    outdir = Path(cfg["output_dir"])
    structure = Structure.from_file(target.structure_path)
    fixed = (
        _select_fixed_atom_indices(structure, dict(surface_cfg))
        if bool(cfg["inherit_surface_fixed_atoms"])
        else []
    )
    target_dir = outdir / "surfaces" / target.safe_id
    records: list[dict[str, Any]] = []

    from itertools import chain
    from dopingflow.molecular_search import extend_parents
    planned = enumerate_surface_states(structure, cfg)
    for state in chain(planned, extend_parents(structure, planned, records, cfg)):
        result = screen_state(
            state,
            cfg,
            calculator,
            fixed,
            target_dir / "states_ml",
        )
        record = _record_from_state(target, state, result)
        if state.get("adsorbate_name"):
            for level, values in cfg["adsorbate_mu"].items():
                names = state.get("components") or [state["adsorbate_name"]]
                record[f"adsorbate_mu_eV_{level}"] = (
                    sum(values[k]*cfg["adsorbates"][k]["reference_copies"] for k in names)/len(names)
                    if all(values.get(k) is not None for k in names) else None
                )
        if result.get("status") == "ok":
            validation = analyze_relaxed_surface_state_path(
                structure,
                state["structure"],
                result.get("structure_path", ""),
                state,
                cfg,
            )
        else:
            validation = {
                "state_status": "calculation_failed",
                "pourbaix_eligible": False,
                "final_family": "invalid",
                "final_state_label": "Failed relaxation",
                "postprocess_reason": str(
                    result.get("error", "ML relaxation failed")
                ),
            }
        if state.get("adsorbate_name") and result.get("status") == "ok" and cfg["screen"]["relax"] and not result.get("converged"):
            validation.update(pourbaix_eligible=False,state_status="unconverged",postprocess_reason="Molecular adsorption relaxation did not converge")
        record.setdefault("water_count", 0)
        record.update(validation)
        records.append(record)

    ml_grid, gaps = build_surface_pourbaix_grid(
        records,
        h2_energy_eV=h2_ml,
        h2o_energy_eV=h2o_ml, co_energy_eV=cfg.get("co_mu_ml"),
        potential_values=potentials,
        pH_values=ph_values,
        potential_scale=cfg["potential_scale"],
        temperature_K=cfg["temperature_K"],
        energy_key="ml_energy_eV",
        energy_level="ML",
    )
    ml_grid = _annotate_grid_with_state_metadata(ml_grid, records)
    ml_grid.insert(0, "surface_id", target.surface_id)
    gap_map = dict(
        zip(gaps["state_id"], gaps["minimum_deltaG_above_stable_eV"])
    )
    for record in records:
        record["minimum_deltaG_above_stable_ml_eV"] = gap_map.get(
            record["state_id"]
        )

    chosen_grid, energy_level = ml_grid, "ML"
    if bool(cfg["dft"].get("enabled", False)):
        from dopingflow.surface_pourbaix_dft import dft_energy

        candidates = _select_dft_candidates(records, cfg)
        for record in candidates:
            energy, reused, artifact = dft_energy(
                Path(record["ml_structure_path"]),
                f"{target.safe_id}/{record['state_id']}",
                cfg,
            )
            record["dft_energy_eV"] = energy
            record["dft_reused"] = reused
            record["dft_artifact"] = artifact

        h2_dft, h2o_dft = dft_references
        complete_refs = all(v is not None for v in cfg.get("adsorbate_mu", {}).get("dft", {}).values())
        if complete_refs and h2_dft is not None and h2o_dft is not None and (not cfg.get("needs_co") or cfg.get("co_mu_dft") is not None):
            try:
                dft_grid, _ = build_surface_pourbaix_grid(
                    candidates,
                    h2_energy_eV=h2_dft,
                    h2o_energy_eV=h2o_dft, co_energy_eV=cfg.get("co_mu_dft"),
                    potential_values=potentials,
                    pH_values=ph_values,
                    potential_scale=cfg["potential_scale"],
                    temperature_K=cfg["temperature_K"],
                    energy_key="dft_energy_eV",
                    energy_level="DFT",
                )
                dft_grid = _annotate_grid_with_state_metadata(
                    dft_grid,
                    candidates,
                )
                dft_grid.insert(0, "surface_id", target.surface_id)
                chosen_grid, energy_level = dft_grid, "DFT"
                target_dir.mkdir(parents=True, exist_ok=True)
                dft_grid.to_csv(
                    target_dir / "pourbaix_grid_dft.csv",
                    index=False,
                )
            except ValueError:
                pass

    domains = summarize_stable_domains(chosen_grid)
    if not domains.empty:
        domains.insert(0, "surface_id", target.surface_id)
        domains.insert(1, "target_id", target.target_id)
    leaching_rows = _leaching_rows(
        target,
        domains,
        records,
        energy_level,
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(
        target_dir / "surface_state_summary.csv",
        index=False,
    )
    ml_grid.to_csv(target_dir / "pourbaix_grid_ml.csv", index=False)
    chosen_grid.to_csv(target_dir / "pourbaix_grid.csv", index=False)
    domains.to_csv(target_dir / "stable_surface_states.csv", index=False)

    return _surface_result_payload(
        target,
        records,
        chosen_grid,
        domains,
        leaching_rows,
        energy_level,
    )


def _surface_worker_entry(
    target: SurfacePourbaixTarget,
    cfg: Mapping[str, Any],
    surface_cfg: Mapping[str, Any],
    h2_ml: float,
    h2o_ml: float,
    potentials: list[float],
    ph_values: list[float],
    dft_references: tuple[float | None, float | None],
) -> dict[str, Any]:
    """Spawn-safe entry point: each worker creates and owns its ML calculator."""
    calculator = _prepare_calculator(
        cfg["screen"],
        f"Surface Pourbaix worker: {target.surface_id}",
    )
    try:
        return _run_one_surface(
            target,
            cfg,
            surface_cfg,
            h2_ml,
            h2o_ml,
            potentials,
            ph_values,
            dft_references,
            calculator,
        )
    finally:
        del calculator
        gc.collect()


def _payload_frame(
    payload: Mapping[str, Any],
    records_key: str,
    columns_key: str,
) -> pd.DataFrame:
    records = list(payload.get(records_key, []) or [])
    columns = list(payload.get(columns_key, []) or [])
    return pd.DataFrame(records, columns=columns or None)


def run_surface_pourbaix(
    raw: Mapping[str, Any], root: Path | str = Path("."), *, dry_run: bool = False
) -> Path | None:
    from dopingflow.molecular_search import compositions, composition_label
    # Retain inactive entries in the project for future adsorption searches.
    section = dict(raw.get("surface_pourbaix", {}))
    excluded = set(section.get("excluded_adsorbates", []))
    section["adsorbates"] = {k: v for k, v in section.get("adsorbates", {}).items()
                             if k not in excluded}
    cfg = parse_surface_pourbaix_config(dict(raw, surface_pourbaix=section), root)
    if not bool(cfg["enabled"]):
        return None
    targets = discover_surface_pourbaix_targets(cfg)
    if not targets:
        raise RuntimeError("Surface-Pourbaix stage selected no usable surfaces")

    outdir = Path(cfg["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    preview_rows = []
    mixtures = []
    specs = {k: v for k, v in cfg["adsorbates"].items() if "counts" in v}
    if not 1 <= int(cfg.get("mixture_pool_factor", 3)) <= 50:
        raise ValueError("mixture_pool_factor must be between 1 and 50")
    for target in targets:
        planned_states = enumerate_surface_states(
            Structure.from_file(target.structure_path), cfg
        )
        clean = planned_states[0] if planned_states else {}
        planned_counts = Counter(state["family"] for state in planned_states)
        for group in compositions(specs, cfg):
            family = "ads:" + composition_label(group)
            mixtures.append(dict(surface_id=target.surface_id, family=family,
                counts=json.dumps(dict(Counter(group))), planned=planned_counts[family],
                water=sum(specs[k]["water"] for k in group),
                proton_electron_pairs=sum(specs[k]["pairs"] for k in group)))
        preview_rows.append(dict(
            surface_id=target.surface_id,
            target_id=target.target_id,
            source_stage=target.source_stage,
            structure_path=str(target.structure_path),
            resolved_placement_side=clean.get("resolved_placement_side", ""),
            resolved_protonation_side=clean.get("resolved_protonation_side", ""),
            side_target_species=_scalar(clean.get("side_target_species", [])),
            top_dopant_depth_A=clean.get("top_dopant_depth_A"),
            bottom_dopant_depth_A=clean.get("bottom_dopant_depth_A"),
            eligible_protonation_oxygen_sites=clean.get(
                "eligible_protonation_oxygen_sites", 0
            ),
            eligible_adsorbate_cation_sites=clean.get(
                "eligible_adsorbate_cation_sites", 0
            ),
            surface_site_selection=clean.get("surface_site_selection", ""),
            surface_layer_gap_A=clean.get("surface_layer_gap_A"),
            eligible_protonation_site_indices=_scalar(
                clean.get("eligible_protonation_site_indices", [])
            ),
            eligible_adsorbate_site_indices=_scalar(
                clean.get("eligible_adsorbate_site_indices", [])
            ),
            n_states=len(planned_states),
            configured_adsorbate_state_counts=json.dumps({
                name: sum(name in (s.get("components") or [s.get("adsorbate_name")]) for s in planned_states)
                for name in cfg["adsorbates"]
            }),
        ))
    preview_path = outdir / "surface_pourbaix_preview.csv"
    pd.DataFrame(preview_rows).to_csv(preview_path, index=False)
    pd.DataFrame(mixtures, columns=["surface_id", "family", "counts", "planned",
        "water", "proton_electron_pairs"]).to_csv(outdir / "mixture_preview.csv", index=False)
    if dry_run:
        return preview_path

    # H2/H2O references are evaluated once in the parent process. Individual
    # surface workers never race over the shared reference directories.
    reference_calculator = _prepare_calculator(
        cfg["screen"],
        "Surface Pourbaix references",
    )
    families = set(cfg["state_families"])
    cfg["needs_h2"] = bool(families - {"clean", "CO", "H2O"}) or any(
        spec["pairs"] for spec in cfg["adsorbates"].values()
    )
    h2_ml, h2_source = (0.0, "unused")
    if cfg["needs_h2"]:
        h2_ml, h2_source = ml_reference_energy("H2", cfg, reference_calculator)
    cfg["needs_water"] = any(s["water"] for s in cfg["adsorbates"].values()) or bool(families & {"O", "OH", "H2O", "mixed-O-OH"})
    h2o_ml, h2o_source = (0.0, "unused")
    if cfg["needs_water"]:
        h2o_ml, h2o_source = ml_reference_energy("H2O", cfg, reference_calculator)
    if h2_ml is None or h2o_ml is None:
        raise RuntimeError("Missing required CHE reference energy")
    cfg["needs_co"] = bool(families & {"CO", "mixed-H-CO"})
    co_source = "unused"
    if cfg["needs_co"]:
        co_energy, co_source = ml_reference_energy("CO", cfg, reference_calculator)
        if co_energy is None:
            raise RuntimeError("Missing CO reference energy")
        cfg["co_activity_shift"] = KB_EV_K * cfg["temperature_K"] * math.log(cfg["co_activity"])
        cfg["co_mu_ml"] = co_energy + cfg["co_activity_shift"]

    from dopingflow.surface_pourbaix_adsorbates import reference_mu
    cfg["adsorbate_mu"] = {}
    for level in (["ml", "dft"] if cfg["dft"]["enabled"] else ["ml"]):
        cfg["adsorbate_mu"][level] = {
            name: reference_mu(name, spec, cfg, reference_calculator, level)
            for name, spec in cfg["adsorbates"].items() if not spec.get("reservoir_species")
        }
        for name, spec in cfg["adsorbates"].items():
            if spec.get("reservoir_species"):
                cfg["adsorbate_mu"][level][name] = cfg["adsorbate_mu"][level][spec["reservoir_species"]]

    potentials = value_grid(
        cfg["potential_min_V"],
        cfg["potential_max_V"],
        cfg["potential_step_V"],
    )
    ph_values = value_grid(
        cfg["pH_min"],
        cfg["pH_max"],
        cfg["pH_step"],
    )
    surface_cfg = parse_surface_config(raw)

    dft_references: tuple[float | None, float | None] = (None, None)
    if bool(cfg["dft"].get("enabled", False)):
        from dopingflow.surface_pourbaix_dft import dft_reference_energies

        refs = dft_reference_energies(cfg)
        dft_references = refs[:2]
        if cfg["needs_co"] and refs[2] is not None:
            cfg["co_mu_dft"] = refs[2] + cfg["co_activity_shift"]

    effective_workers, parallel_reason = _effective_surface_workers(
        cfg,
        len(targets),
    )
    requested_workers = int(cfg.get("surface_workers", 1))
    print(
        "[surface-pourbaix] "
        f"surfaces={len(targets)} "
        f"parallel_requested={bool(cfg.get('parallel_surfaces', False))} "
        f"workers_requested={requested_workers} "
        f"workers_effective={effective_workers} "
        f"reason={parallel_reason}",
        flush=True,
    )

    payloads: list[dict[str, Any]] = []
    if effective_workers <= 1:
        # Preserve the efficient serial behavior: one model instance is reused
        # across every surface.
        for index, target in enumerate(targets, 1):
            print(
                f"[surface-pourbaix] surface {index}/{len(targets)}: "
                f"{target.surface_id}",
                flush=True,
            )
            payloads.append(
                _run_one_surface(
                    target,
                    cfg,
                    surface_cfg,
                    float(h2_ml),
                    float(h2o_ml),
                    list(potentials),
                    list(ph_values),
                    dft_references,
                    reference_calculator,
                )
            )
    else:
        # Do not keep an unnecessary parent model resident while workers each
        # own their independent model instance.
        del reference_calculator
        gc.collect()

        ordered: list[dict[str, Any] | None] = [None] * len(targets)
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            mp_context=context,
        ) as executor:
            futures = {
                executor.submit(
                    _surface_worker_entry,
                    target,
                    cfg,
                    surface_cfg,
                    float(h2_ml),
                    float(h2o_ml),
                    list(potentials),
                    list(ph_values),
                    dft_references,
                ): index
                for index, target in enumerate(targets)
            }
            completed = 0
            for future in as_completed(futures):
                index = futures[future]
                target = targets[index]
                try:
                    ordered[index] = future.result()
                except Exception as exc:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        "Parallel Surface-Pourbaix worker failed for "
                        f"{target.surface_id}: {type(exc).__name__}: {exc}"
                    ) from exc
                completed += 1
                print(
                    f"[surface-pourbaix] completed {completed}/{len(targets)}: "
                    f"{target.surface_id}",
                    flush=True,
                )
        payloads = [payload for payload in ordered if payload is not None]

    all_states: list[dict[str, Any]] = []
    all_grids: list[pd.DataFrame] = []
    all_domains: list[pd.DataFrame] = []
    leaching: list[dict[str, Any]] = []
    for payload in payloads:
        all_states.extend(list(payload["records"]))
        all_grids.append(
            _payload_frame(payload, "grid_records", "grid_columns")
        )
        all_domains.append(
            _payload_frame(payload, "domain_records", "domain_columns")
        )
        leaching.extend(list(payload["leaching_rows"]))

    evaluated, eligible, combined = Counter(), Counter(), Counter()
    for row in all_states:
        key = (row["surface_id"], row["family"])
        evaluated[key] += 1
        eligible[key] += int(bool(row.get("pourbaix_eligible")))
        combined[key] += int(bool(row.get("parents_json")))
    for item in mixtures:
        key = (item["surface_id"], item["family"])
        item.update(evaluated=evaluated[key], from_parents=combined[key], eligible=eligible[key])
    pd.DataFrame(mixtures, columns=["surface_id", "family", "counts", "planned",
        "water", "proton_electron_pairs", "evaluated", "from_parents", "eligible"]
        ).to_csv(outdir / "mixture_results.csv", index=False)
    states_path = outdir / "surface_state_summary.csv"
    grid_path = outdir / "pourbaix_grid.csv"
    domains_path = outdir / "stable_surface_states.csv"
    leaching_path = outdir / "leaching_surface_states.csv"
    pd.DataFrame(all_states).to_csv(states_path, index=False)
    pd.concat(all_grids, ignore_index=True).to_csv(grid_path, index=False)
    pd.concat(all_domains, ignore_index=True).to_csv(domains_path, index=False)
    pd.DataFrame(leaching).to_csv(leaching_path, index=False)

    summary = dict(
        source_summary=str(cfg["resolved_source_summary"]),
        source_mode=cfg["resolved_source_mode"],
        pH_range=[cfg["pH_min"], cfg["pH_max"], cfg["pH_step"]],
        potential_range_V=[cfg["potential_min_V"], cfg["potential_max_V"], cfg["potential_step_V"]],
        potential_scale=cfg["potential_scale"], temperature_K=cfg["temperature_K"],
        adsorbate_mu_eV=cfg["adsorbate_mu"],
        co_reference_eV_ml=cfg.get("co_mu_ml"), co_reference_source=co_source,
        co_reference_eV_dft=cfg.get("co_mu_dft"), co_activity=cfg["co_activity"],
        h2_reference_eV_ml=h2_ml, h2_reference_source=h2_source,
        h2o_reference_eV_ml=h2o_ml, h2o_reference_source=h2o_source,
        h2_reference_eV_dft=dft_references[0],
        h2o_reference_eV_dft=dft_references[1],
        parallel_surfaces_requested=bool(cfg.get("parallel_surfaces", False)),
        surface_workers_requested=int(cfg.get("surface_workers", 1)),
        surface_workers_effective=int(effective_workers),
        parallel_execution_reason=parallel_reason,
        states_csv=str(states_path), pourbaix_grid_csv=str(grid_path),
        stable_states_csv=str(domains_path), leaching_surface_states_csv=str(leaching_path),
        postprocess_validation_enabled=bool(cfg["postprocess_validate_relaxed_states"]),
        postprocess_exclude_desorbed=bool(cfg["postprocess_exclude_desorbed"]),
        postprocess_exclude_fragmented=bool(cfg["postprocess_exclude_fragmented"]),
        postprocess_allow_reclassified=bool(cfg["postprocess_allow_reclassified"]),
        postprocess_oh_bond_cutoff_A=float(cfg["postprocess_oh_bond_cutoff_A"]),
        postprocess_oo_bond_cutoff_A=float(cfg["postprocess_oo_bond_cutoff_A"]),
        postprocess_surface_attachment_cutoff_A=float(
            cfg["postprocess_surface_attachment_cutoff_A"]
        ),
        thermodynamic_model=(
            "Computational Hydrogen Electrode using electronic/reference energies; "
            "no implicit ZPE, vibrational entropy, configurational entropy, or solvation correction"
        ),
    )
    (outdir / "surface_pourbaix_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return grid_path


def run_surface_pourbaix_from_toml(config_path: Path, *, dry_run: bool = False) -> Path | None:
    config_path = Path(config_path).expanduser().resolve()
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return run_surface_pourbaix(raw, config_path.parent, dry_run=dry_run)


__all__ = [
    "SurfacePourbaixTarget", "build_surface_pourbaix_grid",
    "discover_surface_pourbaix_targets", "enumerate_surface_states",
    "parse_surface_pourbaix_config", "preview_surface_pourbaix_targets",
    "resolve_surface_pourbaix_output_dir", "resolve_surface_pourbaix_source_summary",
    "run_surface_pourbaix", "run_surface_pourbaix_from_toml",
    "summarize_stable_domains", "surface_state_delta_g_eV",
    "surface_state_display_label",
]
