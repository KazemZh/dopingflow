"""Configure, run, and inspect electrochemical surface-state / Pourbaix analysis."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import toml

from dopingflow.surface_pourbaix_config import pack_state_settings, unpack_state_settings
from dopingflow.surface_pourbaix import (
    preview_surface_pourbaix_targets,
    resolve_surface_pourbaix_output_dir,
    surface_state_display_label,
)
from dopingflow.surface_pourbaix_thermo import (
    build_surface_pourbaix_grid,
    summarize_stable_domains,
)
from dopingflow.gpaw_xc import xc_input
from gui_config import (
    BACKEND_CHOICES,
    dpa_inputs,
    DEVICE_CHOICES,
    GRACE_MODEL_CHOICES,
    MACE_MODEL_CHOICES,
    OPTIMIZER_CHOICES,
    UMA_MODEL_CHOICES,
    UMA_TASK_CHOICES,
)
from view_structure import show_structure, structure_viewer_controls

st.set_page_config(page_title="Surface Pourbaix", layout="wide")
st.title("Electrochemical surface states / Pourbaix")
st.caption(
    "Choose intact surfaces directly from Surface Screening/Refinement or, optionally, "
    "from Surface Segregation, or supply prepared slabs. Compare adsorbate coverages "
    "and find the stable surface state at each potential and pH."
)

project_root = Path(
    st.sidebar.text_input("Project root", value=st.session_state.get("molecular_root",str(Path.cwd())), key="surface_pourbaix_project_root")
).expanduser().resolve()
st.session_state.molecular_root = str(project_root)
st.page_link("pages/9_Automatic_Adsorption.py",label="Run automatic adsorption search")
st.page_link("pages/9_Molecule_Preparation.py",label="Manual molecule preparation and binding overrides")
config_path = project_root / "input.toml"
if not config_path.exists():
    st.error(f"No input.toml found at {config_path}")
    st.stop()

cfg = toml.load(str(config_path))
saved = unpack_state_settings(cfg.get("surface_pourbaix", {}) or {})
saved_screen = dict(saved.get("screen", {}) or {})
saved_dft = dict(saved.get("dft", {}) or {})
surface_cfg = dict(cfg.get("surface", {}) or {})


def _csv(value: Any) -> str:
    if isinstance(value, str):
        return value
    return ", ".join(str(x) for x in (value or []))


def _items(text: str) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))


def _ints(text: str) -> list[int]:
    return sorted(set(int(x.strip()) for x in text.split(",") if x.strip()))


def _floats(text: str) -> list[float]:
    return list(dict.fromkeys(float(x.strip()) for x in text.split(",") if x.strip()))


def _mixed_coverage_text(value: Any) -> str:
    pairs = value or [[25, 25], [25, 75], [50, 50], [75, 25]]
    return ", ".join(f"{float(pair[0]):g}:{float(pair[1]):g}" for pair in pairs)


def _mixed_coverages(text: str) -> list[list[float]]:
    pairs: list[list[float]] = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        left, right = item.split(":", 1)
        pairs.append([float(left.strip()), float(right.strip())])
    return pairs


@st.cache_data(show_spinner=False)
def _available_mace_models() -> tuple[str, ...]:
    """Use the installed MACE catalogue when available."""
    try:
        from dopingflow.ml_backends import get_mace_model_choices

        models = tuple(get_mace_model_choices())
        if models:
            return models
    except Exception:
        pass
    return tuple(MACE_MODEL_CHOICES)


def _backend_model_defaults(backend: str) -> tuple[str, str]:
    """Return valid defaults for the selected ML backend."""
    backend = str(backend).strip().lower()
    if backend == "m3gnet":
        return "default", ""
    if backend == "grace":
        return "GRACE-1L-OMAT", ""
    if backend == "uma":
        return "uma-s-1p2", "omat"
    if backend == "mace":
        return "mh-1", "matpes_r2scan"
    return "", ""


def _saved_screen_value(
    backend: str,
    key: str,
    fallback: str,
) -> str:
    """Never carry a model/task saved for another backend into this backend."""
    saved_backend = str(saved_screen.get("backend", "")).strip().lower()
    if saved_backend != str(backend).strip().lower():
        return fallback
    value = str(saved_screen.get(key, fallback)).strip()
    return value if value else fallback


def _valid_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


def _coverage_hover(row: pd.Series) -> str:
    family = str(row.get("stable_family", "")).strip()
    if family == "mixed-O-OH":
        o_cov = _valid_text(row.get("actual_o_coverage_pct"))
        oh_cov = _valid_text(row.get("actual_oh_coverage_pct"))
        if o_cov and oh_cov:
            return f"O*: {float(o_cov):.1f}% | OH*: {float(oh_cov):.1f}%"
    coverage = _valid_text(row.get("actual_coverage_pct"))
    return f"{float(coverage):.1f}%" if coverage else ""


def _enrich_grid_for_display(
    grid: pd.DataFrame,
    state_summary: pd.DataFrame | None,
) -> tuple[pd.DataFrame, bool]:
    """Add coverage-aware display labels, including graceful legacy fallback."""
    output = grid.copy()
    coverage_available = "stable_state_label" in output.columns and bool(
        output["stable_state_label"].map(_valid_text).any()
    )
    if coverage_available:
        return output, True

    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if state_summary is not None and not state_summary.empty:
        for _, row in state_summary.iterrows():
            state = row.to_dict()
            key = (str(state.get("surface_id", "")), str(state.get("state_id", "")))
            lookup[key] = state

    labels: list[str] = []
    coverage_found = False
    metadata_keys = (
        "actual_coverage_pct",
        "requested_coverage_pct",
        "actual_o_coverage_pct",
        "actual_oh_coverage_pct",
        "requested_o_coverage_pct",
        "requested_oh_coverage_pct",
        "resolved_placement_side",
        "requested_protonation_side",
        "resolved_protonation_side",
        "eligible_protonation_oxygen_sites",
        "eligible_adsorbate_cation_sites",
        "arrangement_id",
        "symmetry_unique_arrangements",
        "symmetry_operations",
        "state_status",
        "pourbaix_eligible",
        "final_family",
        "final_state_label",
        "postprocess_reason",
        "n_surface_O2",
        "n_desorbed_O2",
        "n_desorbed_H2O",
        "n_unbound_H",
        "final_protonated_coverage_pct",
        "final_o_coverage_pct",
        "final_oh_coverage_pct",
        "final_h2o_coverage_pct",
    )
    for key in metadata_keys:
        if key not in output.columns:
            output[key] = None

    for index, row in output.iterrows():
        state = lookup.get(
            (str(row.get("surface_id", "")), str(row.get("stable_state_id", ""))),
            {},
        )
        if state:
            label = surface_state_display_label(state)
            for key in metadata_keys:
                if key in state:
                    output.at[index, key] = state[key]
            if _valid_text(state.get("actual_coverage_pct")) or (
                _valid_text(state.get("actual_o_coverage_pct"))
                and _valid_text(state.get("actual_oh_coverage_pct"))
            ):
                coverage_found = True
        else:
            label = surface_state_display_label(
                {"family": row.get("stable_family", "")}
            )
        labels.append(label)
    output["stable_state_label"] = labels
    return output, coverage_found



def _truthy(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        if pd.isna(value):
            return bool(default)
    except (TypeError, ValueError):
        pass
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n", ""}:
        return False
    return bool(value)


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _competition_group_label(row: pd.Series) -> str:
    """Group all arrangements generated for the same chemistry/coverage."""
    requested = _valid_text(row.get("requested_state_label"))
    if requested:
        return requested
    return surface_state_display_label(row.to_dict())


def _load_pourbaix_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _rebuild_selected_pourbaix_grid(
    states: pd.DataFrame,
    *,
    surface_id: str,
    selected_groups: list[str],
    pH_values: list[float],
    potential_values: list[float],
    potential_scale: str,
    temperature_K: float,
    energy_level: str,
    h2_energy_eV: float,
    h2o_energy_eV: float,
    co_energy_eV: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild a map from already calculated states only.

    Clean is always retained as the CHE reference and as a competing physical
    surface state. Selecting a chemistry/coverage group includes every eligible
    calculated arrangement in that group.
    """
    surface_states = states.copy()
    surface_states["_group_label"] = surface_states.apply(
        _competition_group_label,
        axis=1,
    )
    eligible = surface_states[
        surface_states.apply(
            lambda row: _truthy(row.get("pourbaix_eligible"), True),
            axis=1,
        )
    ].copy()

    clean_mask = eligible["family"].astype(str) == "clean"
    selected_mask = eligible["_group_label"].isin(selected_groups)
    chosen = eligible[clean_mask | selected_mask].copy()

    energy_key = "ml_energy_eV" if energy_level == "ML" else "dft_energy_eV"
    chosen[energy_key] = pd.to_numeric(chosen.get(energy_key), errors="coerce")
    chosen = chosen[np.isfinite(chosen[energy_key])].copy()

    if not (chosen["family"].astype(str) == "clean").any():
        raise ValueError(
            f"No finite clean-surface {energy_level} energy is available."
        )

    records = chosen.to_dict(orient="records")
    rebuilt, _ = build_surface_pourbaix_grid(
        records,
        h2_energy_eV=float(h2_energy_eV),
        h2o_energy_eV=float(h2o_energy_eV), co_energy_eV=co_energy_eV,
        potential_values=potential_values,
        pH_values=pH_values,
        potential_scale=potential_scale,
        temperature_K=float(temperature_K),
        energy_key=energy_key,
        energy_level=energy_level,
    )
    rebuilt.insert(0, "surface_id", str(surface_id))
    rebuilt, _ = _enrich_grid_for_display(rebuilt, chosen)
    domains = summarize_stable_domains(rebuilt)
    return rebuilt, domains, chosen


def _result_path(value: Any) -> Path | None:
    text = _valid_text(value)
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path


def _initial_state_path(row: pd.Series) -> Path | None:
    explicit = _result_path(row.get("ml_initial_structure_path"))
    if explicit is not None and explicit.exists():
        return explicit
    # Backward-compatible fallback: screen_state has always written
    # POSCAR_initial next to POSCAR_relaxed even before the CSV exposed it.
    relaxed = _result_path(row.get("ml_structure_path"))
    if relaxed is not None:
        fallback = relaxed.parent / "POSCAR_initial"
        if fallback.exists():
            return fallback
    return explicit


def _state_option_label(row: pd.Series) -> str:
    final_label = _valid_text(row.get("final_state_label"))
    requested = _valid_text(row.get("requested_state_label"))
    status = _valid_text(row.get("state_status"))
    state_id = _valid_text(row.get("state_id"))
    label = final_label or requested or state_id or "Surface state"
    if status:
        label += f"  [{status}]"
    return label


def _show_structure_panel(
    path: Path | None,
    *,
    heading: str,
    title: str,
    viewer_options: dict[str, Any],
    surface_side: str | None,
) -> None:
    st.markdown(f"#### {heading}")
    if path is None:
        st.warning("No structure path is recorded for this state.")
        return
    st.caption("Saved structure path")
    st.code(str(path), language=None)
    if not path.exists():
        st.warning("The saved path does not currently exist on this machine.")
        return
    try:
        show_structure(
            path,
            title=title,
            width=560,
            height=480,
            viewer_mode="surface",
            surface_side=surface_side,
            **viewer_options,
        )
    except Exception as exc:
        st.warning(f"Could not render this structure: {exc}")


def _cell_edges(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if len(array) == 1:
        return np.asarray([array[0] - 0.5, array[0] + 0.5], dtype=float)
    mid = (array[:-1] + array[1:]) / 2.0
    first = array[0] - (array[1] - array[0]) / 2.0
    last = array[-1] + (array[-1] - array[-2]) / 2.0
    return np.concatenate(([first], mid, [last]))


def _phase_map_figure(view: pd.DataFrame, surface_id: str) -> go.Figure:
    view = view.copy()
    view["stable_state_label"] = view["stable_state_label"].map(
        lambda value: _valid_text(value) or "Unknown surface state"
    )

    pH_values = sorted(float(value) for value in view["pH"].unique())
    potential_values = sorted(
        float(value) for value in view["applied_potential_V"].unique()
    )

    phase_order = list(
        view.groupby("stable_state_label", sort=False)["applied_potential_V"]
        .mean()
        .sort_values()
        .index
    )
    phase_to_code = {phase: index for index, phase in enumerate(phase_order)}

    label_grid = (
        view.pivot(
            index="applied_potential_V",
            columns="pH",
            values="stable_state_label",
        )
        .reindex(index=potential_values, columns=pH_values)
    )
    z = np.asarray(
        [
            [phase_to_code.get(str(value), 0) for value in row]
            for row in label_grid.to_numpy()
        ],
        dtype=float,
    )

    def hover_text(row: pd.Series) -> str:
        parts = [
            f"<b>{row['stable_state_label']}</b>",
            f"pH: {float(row['pH']):.2f}",
            (
                f"Potential: {float(row['applied_potential_V']):.3f} V "
                f"vs {row.get('potential_scale', '')}"
            ),
        ]
        coverage = _coverage_hover(row)
        if coverage:
            parts.append(f"Actual coverage: {coverage}")
        status = _valid_text(row.get("state_status"))
        if status:
            parts.append(f"Relaxed-state status: {status}")
        delta_g = row.get("deltaG_stable_eV")
        if pd.notna(delta_g):
            parts.append(f"Relative CHE free energy: {float(delta_g):.4f} eV")
        parts.append("See Structure comparison tab for the 3D before/after geometry")
        return "<br>".join(parts)

    view["_hover"] = view.apply(hover_text, axis=1)
    hover_grid = (
        view.pivot(
            index="applied_potential_V",
            columns="pH",
            values="_hover",
        )
        .reindex(index=potential_values, columns=pH_values)
        .to_numpy()
    )

    palette = list(px.colors.qualitative.Alphabet)
    colors = [palette[index % len(palette)] for index in range(len(phase_order))]
    n_phases = max(len(phase_order), 1)
    colorscale: list[list[Any]] = []
    for index, color in enumerate(colors):
        low = index / n_phases
        high = (index + 1) / n_phases
        colorscale.extend([[low, color], [high, color]])

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=pH_values,
            y=potential_values,
            z=z,
            text=hover_grid,
            hovertemplate="%{text}<extra></extra>",
            colorscale=colorscale,
            zmin=-0.5,
            zmax=max(len(phase_order) - 0.5, 0.5),
            showscale=False,
            xgap=0,
            ygap=0,
        )
    )

    # Add one compact categorical legend entry per chemistry/coverage state.
    for index, phase in enumerate(phase_order):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 11, "symbol": "square", "color": colors[index]},
                name=phase,
                showlegend=True,
                hoverinfo="skip",
            )
        )

    # Draw boundaries between different chemistry/coverage regions.
    x_edges = _cell_edges(pH_values)
    y_edges = _cell_edges(potential_values)
    matrix = label_grid.to_numpy()
    boundary_x: list[float | None] = []
    boundary_y: list[float | None] = []

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1] - 1):
            if matrix[row, col] != matrix[row, col + 1]:
                x = float(x_edges[col + 1])
                boundary_x.extend([x, x, None])
                boundary_y.extend(
                    [float(y_edges[row]), float(y_edges[row + 1]), None]
                )
    for row in range(matrix.shape[0] - 1):
        for col in range(matrix.shape[1]):
            if matrix[row, col] != matrix[row + 1, col]:
                y = float(y_edges[row + 1])
                boundary_x.extend(
                    [float(x_edges[col]), float(x_edges[col + 1]), None]
                )
                boundary_y.extend([y, y, None])

    if boundary_x:
        fig.add_trace(
            go.Scatter(
                x=boundary_x,
                y=boundary_y,
                mode="lines",
                line={"width": 1.2, "color": "rgba(0,0,0,0.75)"},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    scale = str(view["potential_scale"].iloc[0]) if not view.empty else ""
    energy_levels = ", ".join(
        dict.fromkeys(str(value) for value in view["energy_level"].dropna())
    )
    fig.update_layout(
        title=(
            f"Surface Pourbaix map: {surface_id}"
            + (f" ({energy_levels})" if energy_levels else "")
        ),
        xaxis_title="pH",
        yaxis_title=f"Potential (V vs {scale})",
        height=650,
        legend_title_text="Stable surface state",
        hovermode="closest",
        margin={"l": 70, "r": 30, "t": 70, "b": 60},
    )
    fig.update_xaxes(
        range=[float(x_edges[0]), float(x_edges[-1])],
        constrain="domain",
    )
    fig.update_yaxes(range=[float(y_edges[0]), float(y_edges[-1])])
    return fig


def _run(args: list[str]) -> int:
    st.code(" ".join(args))
    box = st.empty()
    lines: list[str] = []
    process = subprocess.Popen(
        args, cwd=str(project_root), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        lines.append(line.rstrip())
        box.code("\n".join(lines[-40:]))
    code = process.wait()
    if code == 0:
        st.success("Surface-Pourbaix stage finished successfully.")
    else:
        st.error(f"Surface-Pourbaix stage exited with return code {code}.")
    return code


with st.expander("Configuration & run controls", expanded=True):
    enabled = st.checkbox("Enable surface-Pourbaix stage", value=bool(saved.get("enabled", False)))

    st.subheader("Input surfaces")
    c1, c2, c3, c4 = st.columns(4)
    source_modes = [
        "surface",
        "segregation",
        "auto",
        "final-selected",
        "refine-summary",
        "screen-selected",
        "screen-summary",
    ]
    source_labels = {
        "surface": "Surface stage — best available (default)",
        "segregation": "Surface segregation output",
        "auto": "Auto — direct surface first, segregation fallback",
        "final-selected": "Surface stage — final selected",
        "refine-summary": "Surface stage — all refined",
        "screen-selected": "Surface stage — screened shortlist",
        "screen-summary": "Surface stage — all screened/generated",
    }
    saved_mode = str(saved.get("source_mode", "surface"))
    source_mode = c1.selectbox(
        "Surface source",
        source_modes,
        index=source_modes.index(saved_mode) if saved_mode in source_modes else 0,
        format_func=lambda mode: source_labels[mode],
        help=(
            "Surface segregation is optional. The default reads the best available "
            "table produced directly by the surface stage."
        ),
    )
    source_summary = c2.text_input(
        "Explicit source CSV (optional)", value=str(saved.get("source_summary", ""))
    ).strip()
    max_surfaces = c3.number_input(
        "Maximum surfaces", min_value=1, value=int(saved.get("max_surfaces", 10)), step=1
    )
    outdir = c4.text_input(
        "Results directory",
        value=str(saved.get("outdir", "10_surface_pourbaix")),
        help=(
            "Relative to Project root. The GUI reads existing Surface Pourbaix "
            "results here and writes new run results here."
        ),
    ).strip()

    slab_files = [line.strip() for line in st.text_area(
        "Prepared slab files (optional, one path per line)",
        value="\n".join(saved.get("slab_files", [])),
        help="When supplied, these files provide the input slabs directly.",
    ).splitlines() if line.strip()]
    selector_text = st.text_input(
        "Surface selectors (optional, comma-separated exact IDs or globs)",
        value=_csv(saved.get("surface_include", [])),
        help="Leave empty for all surfaces in the chosen source table.",
    )
    requested_selectors = _items(selector_text)

    # First discover all surfaces from the selected source so users can pick
    # exact generated/refined surfaces without having to know their IDs.
    available_preview = pd.DataFrame()
    try:
        available_cfg = dict(cfg)
        available_section = dict(saved)
        available_section.update(
            enabled=True,
            source_mode=source_mode,
            source_summary=source_summary, slab_files=slab_files,
            outdir=outdir, surface_include=[],
            max_surfaces=10000,
        )
        available_cfg["surface_pourbaix"] = available_section
        available_preview = preview_surface_pourbaix_targets(available_cfg, project_root)
    except Exception:
        pass

    exact_surface_ids = (
        list(dict.fromkeys(available_preview["surface_id"].astype(str)))
        if not available_preview.empty and "surface_id" in available_preview.columns
        else []
    )
    exact_defaults = [value for value in requested_selectors if value in exact_surface_ids]
    picked_surfaces = st.multiselect(
        "Pick exact surfaces (optional)",
        exact_surface_ids,
        default=exact_defaults,
        help=(
            "This list is populated directly from the selected surface-stage or "
            "segregation table. If you select entries here, they override the text selectors above."
        ),
    )
    effective_surface_include = picked_surfaces or requested_selectors

    preview_cfg = dict(cfg)
    preview_section = dict(saved)
    preview_section.update(
        enabled=True, source_mode=source_mode, source_summary=source_summary, slab_files=slab_files,
        outdir=outdir, surface_include=effective_surface_include, max_surfaces=int(max_surfaces),
    )
    preview_cfg["surface_pourbaix"] = preview_section
    try:
        preview = preview_surface_pourbaix_targets(preview_cfg, project_root)
        st.caption(
            f"Selected source table: {preview.attrs.get('source_summary', '')} "
            f"({len(preview)} surface(s) selected)"
        )
        st.dataframe(preview, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(str(exc))

    st.subheader("Surface states and adsorbate coverage")
    family_labels = {
        "protonated": "H on lattice oxygen",
        "O": "Adsorbed O", "OH": "Adsorbed OH", "H2O": "Adsorbed H₂O",
        "H": "Adsorbed H", "CO": "Adsorbed CO",
        "mixed-O-OH": "O + OH on the same slab",
        "mixed-H-CO": "H + CO on the same slab",
    }
    saved_families = saved.get("state_families", ["protonated", "O", "OH", "H2O", "mixed-O-OH"])
    families = ["clean", *st.multiselect(
        "Surface states to compare", list(family_labels),
        default=[family for family in saved_families if family in family_labels],
        format_func=family_labels.get,
        help="The clean slab is always included as the reference.",
    )]

    st.markdown("**Prepared molecules**")
    molecules = saved.get("adsorbates", {})
    if molecules:
        st.dataframe([dict(species=k, geometry=v.get("xyz") or v.get("smiles") or v.get("molecule"),
                           counts=str(v.get("counts","percentage mode")),anchors=str(v.get("anchors",v.get("anchor_index",0))))
                      for k,v in molecules.items()],hide_index=True)
    else:
        st.caption("Use Automatic Adsorption to find and rank molecular binding geometries. For a molecular-only search leave built-in families unselected.")
    with st.expander("Advanced molecular settings and raw TOML"):
        adsorbate_text = st.text_area("Adsorbate tables", value=toml.dumps(saved.get("adsorbates", {})),
                                      height=320)
        try:
            adsorbates = toml.loads(adsorbate_text)
            advanced = {k:v for k,v in adsorbates.items() if isinstance(v,dict) and "counts" in v}
            if advanced:
                first_spec = next(iter(advanced.values()))
                seed = st.number_input("Coverage sampling seed", min_value=0,
                                       value=int(first_spec.get("coverage_seed",first_spec.get("seed",42))))
                parents = st.number_input("Additional parent combinations per composition", min_value=0, value=int(next(iter(advanced.values())).get("parent_trials",4)))
                total = 1
                for name, spec in advanced.items():
                    spec["coverage_seed"] = int(seed)
                    spec["parent_trials"] = int(parents)
                    total *= len(set(spec["counts"])) + 1
                st.info(f"{total-1} nonempty compositions per slab before geometry filtering.")
        except ValueError as exc:
            st.error(f"Invalid adsorbate TOML: {exc}")
            st.stop()
    automatic = {k:v for k,v in adsorbates.items() if v.get("motif_dir") or v.get("automatic")}
    if automatic:
        st.subheader("Coverage and coadsorption")
        st.caption("Single-molecule minima are read from Automatic Adsorption and screened again with the current calculator. Higher counts add independent placements and combinations of relaxed parents.")
        combinations_count=1
        for name,spec in automatic.items():
            spec.setdefault("counts",[1])
            a,b=st.columns(2)
            counts=a.multiselect(f"{name} molecules per slab",sorted(set(range(1,51))|set(spec["counts"])),default=spec["counts"])
            spec["counts"]=sorted(set(counts)|{1})
            combinations_count*=1+len(spec["counts"])
            choices=["Neutral molecule","Other neutral SMILES","Water and CHE only"]
            idx=2 if spec.get("reference_copies",1)==0 else (1 if "smiles" in spec.get("reference",{}) else 0)
            reference=b.selectbox(f"{name} reservoir",choices,index=idx)
            if reference==choices[1]:
                spec["reference"]={"smiles":st.text_input(f"{name} reference SMILES",spec.get("reference",{}).get("smiles","O=CO"))}
            elif idx==1:
                spec.pop("reference",None)
            spec["reference_copies"]=0 if reference==choices[2] else 1
            if spec["reference_copies"]:
                spec["activity"]=a.number_input(f"{name} reference activity",value=float(spec.get("activity",1.)),format="%.8g")
                spec["free_energy_correction_eV"]=b.number_input(f"{name} reference correction (eV)",value=float(spec.get("free_energy_correction_eV",0.)))
        st.info(f"{combinations_count-1} automatic-species compositions before filtering. One molecule is always included for parent selection. Check reference consistency across species.")
    st.markdown("**Slab faces and exposed atoms**")
    s1, s2, s3, s4 = st.columns(4)
    side_options = ["dopant-nearest", "top", "bottom", "both"]
    side_labels = {
        "dopant-nearest": "Near dopants — automatic (recommended)",
        "top": "Top",
        "bottom": "Bottom",
        "both": "Both",
    }
    saved_side = str(saved.get("placement_side", "dopant-nearest")).replace("_", "-")
    if saved_side not in side_options:
        saved_side = "dopant-nearest"
    placement_side = s1.selectbox(
        "Adsorbate placement side",
        side_options,
        index=side_options.index(saved_side),
        format_func=lambda value: side_labels[value],
        help=(
            "Selects the slab face for built-in O*/OH*/H2O* states and user-defined "
            "adsorbates. H/CO states use this placement side too. Automatic mode "
            "chooses the side closest to the selected dopant species."
        ),
    )

    protonation_options = [
        "both",
        "same-as-adsorbates",
        "dopant-nearest",
        "top",
        "bottom",
    ]
    protonation_labels = {
        "both": "Both slab sides (recommended)",
        "same-as-adsorbates": "Same face as adsorbates",
        "dopant-nearest": "Near dopants — automatic",
        "top": "Top only",
        "bottom": "Bottom only",
    }
    saved_protonation_side = (
        str(saved.get("protonation_side", "both")).replace("_", "-")
    )
    if saved_protonation_side not in protonation_options:
        saved_protonation_side = "both"
    protonation_side = s2.selectbox(
        "Lattice-O protonation side",
        protonation_options,
        disabled="protonated" not in families,
        index=protonation_options.index(saved_protonation_side),
        format_func=lambda value: protonation_labels[value],
        help=(
            "This is independent from adsorbate placement. With 'both', the "
            "coverage denominator contains every eligible exposed O atom on both "
            "slab faces; therefore 100% protonation means every eligible O on both "
            "faces receives one H."
        ),
    )

    site_mode_options = ["outermost-layer", "window"]
    site_mode_labels = {
        "outermost-layer": "Outermost atomic layer (recommended)",
        "window": "All atoms in height window (legacy)",
    }
    saved_site_mode = str(
        saved.get("surface_site_selection", "outermost-layer")
    ).replace("_", "-")
    if saved_site_mode not in site_mode_options:
        saved_site_mode = "outermost-layer"
    surface_site_selection = s3.selectbox(
        "Surface-site detection",
        site_mode_options,
        index=site_mode_options.index(saved_site_mode),
        format_func=lambda value: site_mode_labels[value],
        help=(
            "The recommended mode identifies the outer surface layer/group from "
            "normal-direction layer spacing. The legacy window mode can include "
            "subsurface atoms on corrugated oxide facets."
        ),
    )

    surface_window = s4.number_input(
        "Safety depth window (Å)",
        min_value=0.1,
        value=float(saved.get("surface_window_A", 2.0)),
        step=0.1,
        help=(
            "Maximum normal depth considered during site detection. In "
            "outermost-layer mode, a layer-boundary test is applied inside this "
            "window rather than treating every atom in the window as exposed."
        ),
    )
    st.caption(
        "**Coverage always uses all detected exposed sites.** The former "
        "`max_surface_oxygen_sites` / `max_surface_cation_sites` caps are ignored. "
        "Use **Outermost atomic layer** to avoid counting the next crystallographic "
        "O/cation layer as a surface site."
    )

    inferred_side_targets = (
        saved.get("side_target_species")
        or surface_cfg.get("dopant_species")
        or []
    )
    side_target_text = st.text_input(
        "Dopant species for automatic side selection",
        value=_csv(inferred_side_targets),
        disabled=(
            placement_side != "dopant-nearest"
            and protonation_side != "dopant-nearest"
        ),
        help=(
            "Example: Sb, In. Leave blank to infer all non-host cations from each "
            "actual surface. The nearest depth is calculated per species, then "
            "averaged so one dopant type does not dominate simply by atom count."
        ),
    )
    side_target_species = _items(side_target_text)
    if placement_side == "dopant-nearest" or protonation_side == "dopant-nearest":
        st.caption(
            "If top and bottom are equally close within the tie tolerance, both sides "
            "are sampled rather than choosing one arbitrarily."
        )

    if set(families)-{"clean"}:
        st.markdown("**Coverage grid (% of all eligible sites on the chosen side(s))**")
    coverage_settings = {}
    metal_settings = {}
    if set(families) & {"H", "CO", "mixed-H-CO"}:
        for family, key in (("H", "h_coverages_pct"), ("CO", "co_coverages_pct")):
            if family not in families:
                continue
            metal_settings[key] = _floats(st.text_input(f"{family} coverage (%)",
                value=_csv(saved.get(key, [25, 50, 75, 100]))))
        if "mixed-H-CO" in families:
            metal_settings["mixed_h_co_coverages_pct"] = _mixed_coverages(st.text_input(
                "Mixed H*:CO* coverage pairs (%)", value=_mixed_coverage_text(
                    saved.get("mixed_h_co_coverages_pct", [[25, 25], [50, 50]]))))
        st.markdown("**H and CO adsorption geometry**")
        metal_settings["metal_site_types"] = st.multiselect("Metal adsorption sites",
            ["ontop", "bridge", "hollow"], default=saved.get("metal_site_types", ["ontop", "bridge", "hollow"]))
        if set(families) & {"CO", "mixed-H-CO"}:
            metal_settings["co_binding_modes"] = st.multiselect(
                "CO starting geometries", ["C-down", "O-down", "side-on"],
                default=saved.get("co_binding_modes", ["C-down"]),
                help="Side-on places the molecular midpoint over the site and tries four in-plane directions. Site symmetry is applied before orientation sampling, so equivalent directions can both be relaxed.")
            metal_settings["co_orientation_limit"] = st.number_input(
                "Maximum orientation starts per site arrangement", 1,
                value=int(saved.get("co_orientation_limit", 9)))
            metal_settings["co_activity"] = st.number_input("CO activity (relative to standard state)",
                value=float(saved.get("co_activity", 1.0)), format="%.6g")
            metal_settings["co_free_energy_correction_eV"] = st.number_input("CO standard-state correction (eV)",
                value=float(saved.get("co_free_energy_correction_eV", 0.0)))
    for family, label, key, default in (
        ("protonated", "Protonated lattice O", "proton_coverages_pct", [25, 50, 75, 100]),
        ("O", "O*", "o_coverages_pct", [25, 50, 75, 100]),
        ("OH", "OH*", "oh_coverages_pct", [25, 50, 75, 100]),
        ("H2O", "H2O*", "h2o_coverages_pct", [25, 50, 100]),
    ):
        if family in families:
            coverage_settings[key] = _floats(st.text_input(
                f"{label} coverage (%)", value=_csv(saved.get(key, default))
            ))
    if "mixed-O-OH" in families:
        coverage_settings["mixed_coverages_pct"] = _mixed_coverages(st.text_input(
            "Mixed O*:OH* coverage pairs (%)", value=_mixed_coverage_text(saved.get("mixed_coverages_pct"))
        ))
    st.caption(
        "Coverage is converted to the nearest realizable integer occupation for each "
        "surface. If the requested coverage lies exactly halfway between two integer "
        "counts (for example 25% of 10 sites), both realizations are kept: 20% and 30%. "
        "You may include 0%; it is treated as the already-present clean surface and "
        "does not create a duplicate state."
    )

    st.markdown("**Arrangement sampling**")
    q1, q2 = st.columns(2)
    max_arrangements = q1.number_input(
        "Max symmetry-distinct configurations / coverage",
        min_value=1,
        value=int(saved.get("max_arrangements_per_stoichiometry", 8)),
        step=1,
        help=(
            "Symmetry-equivalent patterns are removed first. If more configurations "
            "remain, a geometry/dopant-proximity diversity selection is applied."
        ),
    )
    symmetry_reduce = q2.checkbox(
        "Remove symmetry-equivalent arrangements",
        value=bool(saved.get("symmetry_reduce", True)),
        help=(
            "Symmetry is determined from the actual doped/vacancy slab, not the "
            "undoped parent crystal."
        ),
    )

    with st.expander("Advanced site/symmetry controls"):
        a1, a2, a3, a4, a5 = st.columns(5)
        surface_layer_gap = a1.number_input(
            "Layer-separation threshold (Å)",
            min_value=0.05,
            value=float(saved.get("surface_layer_gap_A", 0.75)),
            step=0.05,
            disabled=surface_site_selection != "outermost-layer",
            help=(
                "Within the safety depth window, the largest normal-direction gap "
                "must exceed this threshold to define the boundary between the "
                "exposed layer/group and deeper atoms."
            ),
        )
        symmetry_symprec = a2.number_input(
            "Symmetry tolerance (Å)",
            min_value=0.001,
            value=float(saved.get("symmetry_symprec_A", 0.10)),
            step=0.01,
        )
        symmetry_mapping_tol = a3.number_input(
            "Site mapping tolerance (Å)",
            min_value=0.001,
            value=float(saved.get("symmetry_mapping_tolerance_A", 0.25)),
            step=0.01,
        )
        side_tie_tol = a4.number_input(
            "Dopant-side tie tolerance (Å)",
            min_value=0.0,
            value=float(saved.get("dopant_side_tie_tolerance_A", 0.25)),
            step=0.05,
        )
        max_raw_configs = a5.number_input(
            "Max raw patterns / coverage",
            min_value=100,
            value=int(saved.get("max_raw_configurations_per_stoichiometry", 100000)),
            step=1000,
        )

    with st.expander("Post-relaxation chemistry validation", expanded=False):
        st.caption(
            "The final relaxed geometry, not the generated starting label, determines "
            "whether a state enters the Pourbaix diagram. Detached O2/H2O and fragmented "
            "states are excluded by default; adsorbed reconstructions can be reclassified."
        )
        v1, v2, v3 = st.columns(3)
        validate_relaxed = v1.checkbox(
            "Validate relaxed surface chemistry",
            value=bool(saved.get("postprocess_validate_relaxed_states", True)),
        )
        exclude_desorbed = v2.checkbox(
            "Exclude desorbed states",
            value=bool(saved.get("postprocess_exclude_desorbed", True)),
            disabled=not validate_relaxed,
        )
        exclude_fragmented = v3.checkbox(
            "Exclude fragmented states",
            value=bool(saved.get("postprocess_exclude_fragmented", True)),
            disabled=not validate_relaxed,
        )
        allow_reclassified = st.checkbox(
            "Allow adsorbed reconstructed/reclassified states in Pourbaix competition",
            value=bool(saved.get("postprocess_allow_reclassified", True)),
            disabled=not validate_relaxed,
            help=(
                "For example, if 2OH* relaxes to O* + H2O* while everything remains "
                "surface-bound, the final chemistry is relabeled and can still compete."
            ),
        )
        vc1, vc2, vc3, vc4 = st.columns(4)
        oh_bond_cutoff = vc1.number_input(
            "O-H bond cutoff (Å)",
            min_value=0.5,
            value=float(saved.get("postprocess_oh_bond_cutoff_A", 1.25)),
            step=0.05,
        )
        oo_bond_cutoff = vc2.number_input(
            "O-O molecular cutoff (Å)",
            min_value=0.8,
            value=float(saved.get("postprocess_oo_bond_cutoff_A", 1.75)),
            step=0.05,
            help=(
                "Used only as a structural O-O-like flag; it does not assign "
                "O2/superoxo/peroxo electronic character."
            ),
        )
        attachment_cutoff = vc3.number_input(
            "Surface O-cation attachment cutoff (Å)",
            min_value=1.0,
            value=float(
                saved.get("postprocess_surface_attachment_cutoff_A", 2.80)
            ),
            step=0.05,
        )
        hh_bond_cutoff = vc4.number_input(
            "H-H molecular cutoff (Å)",
            min_value=0.4,
            value=float(saved.get("postprocess_hh_bond_cutoff_A", 0.90)),
            step=0.05,
        )

    st.subheader("Electrochemical grid")
    p1, p2, p3, p4 = st.columns(4)
    ph_min = p1.number_input("pH minimum", value=float(saved.get("pH_min", -1.0)), step=0.1)
    ph_max = p2.number_input("pH maximum", value=float(saved.get("pH_max", 3.0)), step=0.1)
    ph_step = p3.number_input(
        "pH step", min_value=0.01, value=float(saved.get("pH_step", 0.1)), step=0.05
    )
    potential_scale = p4.selectbox(
        "Potential scale", ["SHE", "RHE"],
        index=0 if str(saved.get("potential_scale", "SHE")).upper() == "SHE" else 1,
    )
    u1, u2, u3, u4 = st.columns(4)
    u_min = u1.number_input(
        "Potential minimum (V)", value=float(saved.get("potential_min_V", 0.0)), step=0.1
    )
    u_max = u2.number_input(
        "Potential maximum (V)", value=float(saved.get("potential_max_V", 2.0)), step=0.1
    )
    u_step = u3.number_input(
        "Potential step (V)", min_value=0.01,
        value=float(saved.get("potential_step_V", 0.05)), step=0.01,
    )
    temperature = u4.number_input(
        "Temperature (K)", min_value=1.0,
        value=float(saved.get("temperature_K", 298.15)), step=1.0,
    )
    if potential_scale == "RHE":
        st.info(
            "At fixed RHE potential, ideal CHE H+/e− terms are pH-independent. "
            "Use SHE for the conventional pH-sloped Pourbaix representation."
        )

    st.subheader("ML screening")
    m1, m2, m3, m4 = st.columns(4)

    backend_options = list(BACKEND_CHOICES)
    saved_backend = str(saved_screen.get("backend", "mace")).strip().lower()
    if saved_backend not in backend_options:
        saved_backend = "mace"
    backend = m1.selectbox(
        "Backend",
        backend_options,
        index=backend_options.index(saved_backend),
        key="surface_pourbaix_screen_backend",
    )

    backend_model_default, backend_task_default = _backend_model_defaults(backend)

    if backend == "m3gnet":
        model = "default"
        m2.text_input(
            "Model",
            value="default",
            disabled=True,
            key="surface_pourbaix_screen_model_m3gnet",
            help="M3GNet uses its default pretrained model in this workflow.",
        )
        task = ""
        m3.text_input(
            "Task / head",
            value="not used",
            disabled=True,
            key="surface_pourbaix_screen_task_m3gnet",
        )

    elif backend == "grace":
        current_model = _saved_screen_value(
            backend, "model", backend_model_default
        )
        if current_model not in GRACE_MODEL_CHOICES:
            current_model = "GRACE-1L-OMAT"
        model = m2.selectbox(
            "GRACE model",
            list(GRACE_MODEL_CHOICES),
            index=list(GRACE_MODEL_CHOICES).index(current_model),
            key="surface_pourbaix_screen_model_grace",
        )
        task = ""
        m3.text_input(
            "Task / head",
            value="not used",
            disabled=True,
            key="surface_pourbaix_screen_task_grace",
            help="GRACE model selection defines the potential; no separate task/head is used.",
        )

    elif backend == "uma":
        current_model = _saved_screen_value(
            backend, "model", backend_model_default
        )
        if current_model not in UMA_MODEL_CHOICES:
            current_model = "uma-s-1p2"
        model = m2.selectbox(
            "UMA model",
            list(UMA_MODEL_CHOICES),
            index=list(UMA_MODEL_CHOICES).index(current_model),
            key="surface_pourbaix_screen_model_uma",
        )

        current_task = _saved_screen_value(
            backend, "task", backend_task_default
        )
        if current_task not in UMA_TASK_CHOICES:
            current_task = "omat"
        task = m3.selectbox(
            "UMA task",
            list(UMA_TASK_CHOICES),
            index=list(UMA_TASK_CHOICES).index(current_task),
            key="surface_pourbaix_screen_task_uma",
        )

    elif backend in {"dpa4", "dpa4c"}:
        model, task = dpa_inputs(m2, m3, backend, saved_screen, "surface_pourbaix_screen")

    else:  # MACE
        mace_models = list(_available_mace_models())
        custom_label = "Custom checkpoint path…"
        current_model = _saved_screen_value(
            backend, "model", backend_model_default
        )
        initial_model_choice = (
            current_model if current_model in mace_models else custom_label
        )

        selected_model = m2.selectbox(
            "MACE model",
            [*mace_models, custom_label],
            index=[*mace_models, custom_label].index(initial_model_choice),
            key="surface_pourbaix_screen_model_mace_choice",
        )
        if selected_model == custom_label:
            model = m2.text_input(
                "Checkpoint path",
                value=current_model if current_model not in mace_models else "",
                key="surface_pourbaix_screen_model_mace_custom",
                help="Path to a local MACE checkpoint.",
            ).strip()
        else:
            model = selected_model

        saved_mace_model = (
            str(saved_screen.get("model", "")).strip()
            if str(saved_screen.get("backend", "")).strip().lower() == "mace"
            else ""
        )
        if model == saved_mace_model:
            mace_task_default = str(
                saved_screen.get("task", backend_task_default)
            ).strip()
        elif model == "mh-1":
            mace_task_default = "matpes_r2scan"
        else:
            mace_task_default = ""

        is_multihead_or_custom = (
            model.startswith("mh-") or selected_model == custom_label
        )
        if is_multihead_or_custom:
            task = m3.text_input(
                "MACE head",
                value=mace_task_default,
                key=f"surface_pourbaix_screen_task_mace_{model}",
                help=(
                    "Head for a multi-head MACE checkpoint. For MH-1, "
                    "matpes_r2scan is the default. Leave blank only if the "
                    "selected checkpoint does not require a head."
                ),
            ).strip()
        else:
            task = ""
            m3.text_input(
                "MACE head",
                value="not used",
                disabled=True,
                key=f"surface_pourbaix_screen_task_mace_single_{model}",
            )

    saved_device = str(saved_screen.get("device", "cpu")).strip().lower()
    if saved_device not in DEVICE_CHOICES:
        saved_device = "cpu"
    device = m4.selectbox(
        "Device",
        DEVICE_CHOICES,
        index=DEVICE_CHOICES.index(saved_device),
        key="surface_pourbaix_screen_device",
    )

    st.caption(
        {
            "dpa4": "DPA4: official pretrained checkpoint (automatic download) or custom checkpoint.",
            "dpa4c": "DPA4C: original catalog checkpoint, local CPU/CUDA frozen/compressed export, or custom checkpoint.",
            "m3gnet": "M3GNet: fixed default pretrained model; no task/head.",
            "grace": "GRACE: choose only from GRACE checkpoints; no separate task/head.",
            "uma": "UMA: choose a UMA foundation model and its task.",
            "mace": "MACE: choose an installed packaged model or a custom checkpoint; a head is shown only where relevant.",
        }[backend]
    )

    m5, m6, m7 = st.columns(3)
    saved_optimizer = str(saved_screen.get("optimizer", "bfgs"))
    optimizer = m5.selectbox(
        "Optimizer", OPTIMIZER_CHOICES,
        index=OPTIMIZER_CHOICES.index(saved_optimizer)
        if saved_optimizer in OPTIMIZER_CHOICES else 0,
    )
    fmax = m6.number_input(
        "fmax (eV/Å)", min_value=0.001, value=float(saved_screen.get("fmax", 0.05)), step=0.01
    )
    max_steps = m7.number_input(
        "Max relaxation steps", min_value=1,
        value=int(saved_screen.get("max_steps", 300)), step=10,
    )

    with st.expander("Parallel surface execution", expanded=False):
        pcol1, pcol2 = st.columns(2)
        parallel_surfaces = pcol1.checkbox(
            "Run selected surfaces in parallel",
            value=bool(saved.get("parallel_surfaces", False)),
            help=(
                "Parallelism is applied at the surface level: each worker owns one "
                "surface, creates its own ML calculator, evaluates that surface's "
                "states, and writes only to that surface directory."
            ),
        )
        surface_workers = int(
            pcol2.number_input(
                "Surface workers",
                min_value=1,
                value=int(saved.get("surface_workers", 2)),
                step=1,
                disabled=not parallel_surfaces,
                help=(
                    "Maximum number of different surfaces evaluated simultaneously. "
                    "The effective number is also limited by the number of selected surfaces."
                ),
            )
        )
        if parallel_surfaces and device == "cuda":
            st.warning(
                "A single CUDA device is intentionally limited to one effective "
                "surface worker to avoid loading several ML models into the same GPU. "
                "CPU mode supports true multi-surface process parallelism."
            )
        elif parallel_surfaces:
            tf_threads = int(saved_screen.get("tf_threads", 1))
            omp_threads = int(saved_screen.get("omp_threads", 1))
            per_worker_threads = max(tf_threads, omp_threads, 1)
            st.caption(
                f"CPU mode: up to {surface_workers} independent surface workers. "
                f"Current per-worker thread setting is about {per_worker_threads}; "
                "avoid requesting more worker × thread capacity than your physical cores."
            )
        st.caption(
            "H2/H2O reference energies are calculated once before workers start. "
            "Existing compatible state checkpoints are still reused independently "
            "inside each surface worker."
        )

    with st.expander("Optional DFT refinement"):
        dft_enabled = st.checkbox(
            "Refine competitive surface states with GPAW",
            value=bool(saved_dft.get("enabled", False)),
        )
        dft_xc = xc_input(st, saved_dft.get("xc", "PBE"), key="surface_pourbaix_dft_xc")
        d1, d2, d3, d4 = st.columns(4)
        dft_execute = d1.checkbox(
            "Execute missing GPAW calculations", value=bool(saved_dft.get("execute", False))
        )
        dft_ecut = d2.number_input(
            "PW cutoff (eV)", min_value=100.0,
            value=float(saved_dft.get("ecut_eV", 500.0)), step=50.0,
        )
        dft_kpts = d3.text_input(
            "k-points", value="x".join(str(x) for x in saved_dft.get("kpts", [3, 3, 1]))
        )
        dft_window = d4.number_input(
            "ML candidate window (eV)", min_value=0.0,
            value=float(saved_dft.get("candidate_window_eV", 0.30)), step=0.05,
        )
        dft_cap = st.number_input(
            "Max DFT states / surface", min_value=1,
            value=int(saved_dft.get("max_states_per_surface", 20)), step=1,
        )
        if parallel_surfaces and dft_enabled and dft_execute:
            st.info(
                "Because GPAW execution is enabled, Surface Pourbaix will use one "
                "effective surface worker to avoid nested multiprocessing/MPI "
                "oversubscription. Cached/non-executing DFT lookups do not impose "
                "this restriction."
            )

    section = dict(saved)
    section.update(coverage_settings)
    section.update(metal_settings)
    section.update(
        enabled=enabled, source_mode=source_mode, source_summary=source_summary, slab_files=slab_files,
        outdir=outdir, surface_include=effective_surface_include, max_surfaces=int(max_surfaces),
        parallel_surfaces=bool(parallel_surfaces),
        surface_workers=int(surface_workers),
        placement_side=placement_side,
        protonation_side=protonation_side,
        side_target_species=side_target_species,
        state_families=families, adsorbates=adsorbates,
        surface_window_A=float(surface_window),
        surface_site_selection=surface_site_selection,
        surface_layer_gap_A=float(surface_layer_gap),
        symmetry_reduce=bool(symmetry_reduce),
        symmetry_symprec_A=float(symmetry_symprec),
        symmetry_mapping_tolerance_A=float(symmetry_mapping_tol),
        dopant_side_tie_tolerance_A=float(side_tie_tol),
        max_raw_configurations_per_stoichiometry=int(max_raw_configs),
        max_arrangements_per_stoichiometry=int(max_arrangements),
        postprocess_validate_relaxed_states=bool(validate_relaxed),
        postprocess_exclude_desorbed=bool(exclude_desorbed),
        postprocess_exclude_fragmented=bool(exclude_fragmented),
        postprocess_allow_reclassified=bool(allow_reclassified),
        postprocess_oh_bond_cutoff_A=float(oh_bond_cutoff),
        postprocess_oo_bond_cutoff_A=float(oo_bond_cutoff),
        postprocess_surface_attachment_cutoff_A=float(attachment_cutoff),
        postprocess_hh_bond_cutoff_A=float(hh_bond_cutoff),
        pH_min=float(ph_min), pH_max=float(ph_max), pH_step=float(ph_step),
        potential_scale=potential_scale, potential_min_V=float(u_min),
        potential_max_V=float(u_max), potential_step_V=float(u_step),
        temperature_K=float(temperature),
    )
    # Remove superseded count-based controls when an older input.toml is upgraded.
    for legacy_key in (
        "h_counts",
        "adsorbate_counts",
        "mixed_compositions",
        "max_surface_oxygen_sites",
        "max_surface_cation_sites",
    ):
        section.pop(legacy_key, None)

    section["screen"] = {
        **saved_screen, "backend": backend, "model": model, "task": task,
        "device": device, "optimizer": optimizer, "fmax": float(fmax),
        "max_steps": int(max_steps), "relax": True,
    }
    try:
        kpts = [int(x) for x in dft_kpts.lower().replace("x", ",").split(",") if x.strip()]
    except ValueError:
        kpts = [3, 3, 1]
    section["dft"] = {
        **saved_dft, "enabled": dft_enabled, "execute": dft_execute,
        "xc": dft_xc, "ecut_eV": float(dft_ecut), "kpts": kpts,
        "candidate_window_eV": float(dft_window),
        "max_states_per_surface": int(dft_cap),
    }

    b1, b2, b3 = st.columns(3)
    if b1.button("Save settings", type="primary"):
        cfg["surface_pourbaix"] = pack_state_settings(section)
        with config_path.open("w", encoding="utf-8") as handle:
            toml.dump(cfg, handle)
        st.success(f"Saved {config_path}")
    if b2.button("Dry run"):
        cfg["surface_pourbaix"] = pack_state_settings(section)
        with config_path.open("w", encoding="utf-8") as handle:
            toml.dump(cfg, handle)
        _run(["dopingflow", "surface-pourbaix", "-c", str(config_path), "--dry-run"])
    if b3.button("Run surface-Pourbaix"):
        cfg["surface_pourbaix"] = pack_state_settings(section)
        with config_path.open("w", encoding="utf-8") as handle:
            toml.dump(cfg, handle)
        _run(["dopingflow", "surface-pourbaix", "-c", str(config_path)])

st.divider()
st.subheader("Results")
try:
    resolved = resolve_surface_pourbaix_output_dir(cfg, project_root)
    grid_path = resolved / "pourbaix_grid.csv"
    state_summary_path = resolved / "surface_state_summary.csv"
    domains_path = resolved / "stable_surface_states.csv"
    run_summary_path = resolved / "surface_pourbaix_summary.json"

    state_summary = (
        pd.read_csv(state_summary_path) if state_summary_path.exists() else None
    )
    run_summary = _load_pourbaix_summary(run_summary_path)

    if not grid_path.exists():
        st.info("No surface-Pourbaix results yet.")
    else:
        grid = pd.read_csv(grid_path)
        grid, coverage_labels_available = _enrich_grid_for_display(
            grid, state_summary
        )
        surface_ids = list(dict.fromkeys(grid["surface_id"].astype(str)))
        selected = st.selectbox(
            "Surface",
            surface_ids,
            key="surface_pourbaix_result_surface",
        )
        view = grid[grid["surface_id"].astype(str) == selected].copy()
        if "coverage_json" in view:
            fractions = view.coverage_json.fillna("{}").map(lambda x: json.loads(x or "{}"))
            species = sorted(set().union(*(d.keys() for d in fractions)))
            if species:
                with st.expander("Molecular coverage of the predicted minimum"):
                    species_name = st.selectbox("Configured species", species)
                    matrix = view.assign(ML=fractions.map(lambda d:d.get(species_name,0))).pivot_table(
                        index="applied_potential_V",columns="pH",values="ML")
                    st.plotly_chart(px.imshow(matrix,origin="lower",aspect="auto",labels={"color":"ML"}))
                    st.caption("Counts per exposed atom for molecular search states. Other families are shown as zero.")

        result_tabs = st.tabs(
            [
                "Pourbaix map",
                "Structure comparison",
                "State validation / provenance",
            ]
        )

        # Keep the structure-comparison selector synchronized with the states
        # currently allowed to compete in the interactive Pourbaix map. For
        # legacy runs where interactive rebuilding is unavailable, fall back to
        # the states stable on the saved map.
        competition_state_ids = set(view["stable_state_id"].astype(str))

        with result_tabs[0]:
            if not coverage_labels_available:
                st.warning(
                    "These results were generated by an older Surface-Pourbaix run "
                    "without coverage metadata. Rerun the stage with the current "
                    "implementation for full coverage-aware labels."
                )

            plot_view = view.copy()
            plot_domains: pd.DataFrame | None = None

            surface_states = None
            if state_summary is not None and not state_summary.empty:
                surface_states = state_summary[
                    state_summary["surface_id"].astype(str) == selected
                ].copy()

            if surface_states is not None and not surface_states.empty and run_summary:
                eligible_states = surface_states[
                    surface_states.apply(
                        lambda row: _truthy(
                            row.get("pourbaix_eligible"),
                            True,
                        ),
                        axis=1,
                    )
                ].copy()
                eligible_states["_group_label"] = eligible_states.apply(
                    _competition_group_label,
                    axis=1,
                )

                nonclean = eligible_states[
                    eligible_states["family"].astype(str) != "clean"
                ].copy()
                group_order = list(
                    dict.fromkeys(nonclean["_group_label"].astype(str))
                )
                group_counts = (
                    nonclean.groupby("_group_label", sort=False)
                    .size()
                    .to_dict()
                )

                h2_ml = _finite_number(run_summary.get("h2_reference_eV_ml"))
                h2o_ml = _finite_number(run_summary.get("h2o_reference_eV_ml"))
                h2_dft = _finite_number(run_summary.get("h2_reference_eV_dft"))
                h2o_dft = _finite_number(run_summary.get("h2o_reference_eV_dft"))

                energy_options: list[str] = []
                if h2_ml is not None and h2o_ml is not None:
                    ml_values = pd.to_numeric(
                        eligible_states.get("ml_energy_eV"),
                        errors="coerce",
                    )
                    if ml_values.notna().any():
                        energy_options.append("ML")

                if (
                    h2_dft is not None
                    and h2o_dft is not None
                    and "dft_energy_eV" in eligible_states.columns
                ):
                    dft_values = pd.to_numeric(
                        eligible_states["dft_energy_eV"],
                        errors="coerce",
                    )
                    clean_dft = dft_values[
                        eligible_states["family"].astype(str) == "clean"
                    ]
                    if dft_values.notna().any() and clean_dft.notna().any():
                        energy_options.append("DFT")

                with st.expander(
                    "Choose calculated states included in the Pourbaix plot",
                    expanded=True,
                ):
                    st.caption(
                        "This does **not** run new calculations. It rebuilds the "
                        "Pourbaix map from the energies already stored in "
                        "`surface_state_summary.csv`. Selecting one chemistry/coverage "
                        "entry includes every eligible calculated arrangement at that "
                        "coverage. The clean slab is always included as the CHE "
                        "reference and as a competing physical state."
                    )

                    if energy_options:
                        current_levels = [
                            str(value)
                            for value in view.get(
                                "energy_level",
                                pd.Series(dtype=str),
                            ).dropna()
                        ]
                        default_level = (
                            current_levels[0]
                            if current_levels
                            and current_levels[0] in energy_options
                            else energy_options[0]
                        )
                        energy_level = st.selectbox(
                            "Energy set for interactive plot",
                            energy_options,
                            index=energy_options.index(default_level),
                            key=f"surface_pourbaix_plot_energy_{selected}",
                        )

                        selected_groups = st.multiselect(
                            "Chemistry / coverage groups allowed to compete",
                            group_order,
                            default=group_order,
                            format_func=lambda label: (
                                f"{label}  "
                                f"({int(group_counts.get(label, 0))} calculated "
                                f"arrangement"
                                f"{'s' if int(group_counts.get(label, 0)) != 1 else ''})"
                            ),
                            key=(
                                f"surface_pourbaix_plot_groups_"
                                f"{selected}_{energy_level}"
                            ),
                            help=(
                                "For example, if 50% and 100% protonation were "
                                "calculated, keep both to reproduce their competition "
                                "or deselect either coverage to remove it from the plot."
                            ),
                        )

                        total_arrangements = int(
                            nonclean[
                                nonclean["_group_label"].isin(selected_groups)
                            ].shape[0]
                        )
                        st.caption(
                            f"{len(selected_groups)} selected coverage group(s), "
                            f"{total_arrangements} non-clean calculated arrangement(s) "
                            "entering the thermodynamic competition."
                        )

                        try:
                            if energy_level == "ML":
                                h2_ref, h2o_ref = h2_ml, h2o_ml
                            else:
                                h2_ref, h2o_ref = h2_dft, h2o_dft
                            assert h2_ref is not None and h2o_ref is not None

                            pH_values = sorted(
                                float(value) for value in view["pH"].unique()
                            )
                            potential_values = sorted(
                                float(value)
                                for value in view["applied_potential_V"].unique()
                            )
                            potential_scale = (
                                str(view["potential_scale"].iloc[0])
                                if not view.empty
                                else str(run_summary.get("potential_scale", "SHE"))
                            )
                            temperature_K = (
                                float(view["temperature_K"].iloc[0])
                                if "temperature_K" in view.columns
                                and not view.empty
                                else float(run_summary.get("temperature_K", 298.15))
                            )

                            plot_view, plot_domains, selected_state_rows = (
                                _rebuild_selected_pourbaix_grid(
                                    surface_states,
                                    surface_id=selected,
                                    selected_groups=selected_groups,
                                    pH_values=pH_values,
                                    potential_values=potential_values,
                                    potential_scale=potential_scale,
                                    temperature_K=temperature_K,
                                    energy_level=energy_level,
                                    h2_energy_eV=h2_ref,
                                    h2o_energy_eV=h2o_ref,
                                    co_energy_eV=run_summary.get(f"co_reference_eV_{energy_level.lower()}"),
                                )
                            )

                            competition_state_ids = set(
                                selected_state_rows["state_id"].astype(str)
                            )
                            available_selected = set(
                                selected_state_rows["_group_label"].astype(str)
                            )
                            unavailable_groups = [
                                group
                                for group in selected_groups
                                if group not in available_selected
                            ]
                            if unavailable_groups:
                                st.warning(
                                    f"{energy_level} energies are unavailable for "
                                    f"{len(unavailable_groups)} selected group(s); "
                                    "those groups cannot enter this plot."
                                )
                        except Exception as exc:
                            st.warning(
                                "Could not rebuild the interactive Pourbaix map; "
                                f"showing the saved map instead. {exc}"
                            )
                            plot_view = view.copy()
                            plot_domains = None
                    else:
                        st.info(
                            "The saved run does not contain the reference energies "
                            "needed to rebuild the map interactively. Rerun Surface "
                            "Pourbaix once with the current implementation."
                        )

            fig = _phase_map_figure(plot_view, selected)
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Hover shows only the essential thermodynamic information. "
                "Use **Structure comparison** to inspect the generated and relaxed "
                "geometry of any stable state."
            )

            if plot_domains is None and domains_path.exists():
                domains = pd.read_csv(domains_path)
                plot_domains = domains[
                    domains["surface_id"].astype(str) == selected
                ].copy()

            if plot_domains is not None and not plot_domains.empty:
                domain_view = plot_domains.copy()
                label_map = dict(
                    plot_view[["stable_state_id", "stable_state_label"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                )
                if "surface_state" in domain_view.columns:
                    domain_view["surface_state"] = (
                        domain_view["state_id"].astype(str).map(label_map)
                    )
                else:
                    insert_at = min(2, len(domain_view.columns))
                    domain_view.insert(
                        insert_at,
                        "surface_state",
                        domain_view["state_id"].astype(str).map(label_map),
                    )
                preferred = [
                    "surface_state",
                    "family",
                    "energy_level",
                    "grid_fraction",
                    "pH_min_stable",
                    "pH_max_stable",
                    "potential_min_V_stable",
                    "potential_max_V_stable",
                    "state_id",
                ]
                st.markdown("**Stable surface-state domains**")
                st.dataframe(
                    domain_view[
                        [
                            column
                            for column in preferred
                            if column in domain_view.columns
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        with result_tabs[1]:
            if state_summary is None or state_summary.empty:
                st.info("No surface-state summary is available.")
            else:
                surface_states = state_summary[
                    state_summary["surface_id"].astype(str) == selected
                ].copy()
                if surface_states.empty:
                    st.info("No calculated states were found for this surface.")
                else:
                    show_all_states = st.checkbox(
                        "Include all calculated states (also outside the current "
                        "Pourbaix-map selection)",
                        value=False,
                        key=f"surface_pourbaix_show_all_states_{selected}",
                        help=(
                            "When off, the list mirrors the chemistry/coverage groups "
                            "currently selected under **Chemistry / coverage groups "
                            "allowed to compete** in the Pourbaix-map tab, including "
                            "all eligible calculated arrangements in those groups and "
                            "the clean reference. Turn this on to inspect states that "
                            "were not included in the current map competition."
                        ),
                    )
                    selectable = (
                        surface_states
                        if show_all_states
                        else surface_states[
                            surface_states["state_id"]
                            .astype(str)
                            .isin(competition_state_ids)
                        ]
                    ).copy()

                    if selectable.empty:
                        st.warning(
                            "No inspectable states match the current Pourbaix-map "
                            "competition. Select at least one chemistry/coverage group "
                            "in the Pourbaix-map tab or enable all calculated states."
                        )
                        st.stop()

                    if not show_all_states:
                        st.caption(
                            "This list is synchronized with the current Pourbaix-map "
                            "competition selection."
                        )

                    selectable["_option_label"] = selectable.apply(
                        _state_option_label,
                        axis=1,
                    )
                    option_rows = list(selectable.index)
                    chosen_index = st.selectbox(
                        "Surface state to inspect",
                        option_rows,
                        format_func=lambda index: selectable.loc[
                            index, "_option_label"
                        ],
                        key=f"surface_pourbaix_structure_state_{selected}",
                        help=(
                            "By default this list contains the clean reference plus "
                            "all eligible calculated arrangements belonging to the "
                            "chemistry/coverage groups currently allowed to compete in "
                            "the Pourbaix-map tab."
                        ),
                    )
                    chosen = selectable.loc[chosen_index]

                    info_cols = st.columns(4)
                    info_cols[0].metric(
                        "Status",
                        _valid_text(chosen.get("state_status")) or "not recorded",
                    )
                    info_cols[1].metric(
                        "Pourbaix eligible",
                        (
                            "Yes"
                            if bool(chosen.get("pourbaix_eligible", True))
                            else "No"
                        ),
                    )
                    info_cols[2].metric(
                        "Requested state",
                        _valid_text(chosen.get("requested_state_label"))
                        or _valid_text(chosen.get("family"))
                        or "—",
                    )
                    info_cols[3].metric(
                        "Final relaxed state",
                        _valid_text(chosen.get("final_state_label"))
                        or _valid_text(chosen.get("family"))
                        or "—",
                    )

                    reason = _valid_text(chosen.get("postprocess_reason"))
                    if reason:
                        st.caption(f"Post-relaxation classification: {reason}")

                    initial_path = _initial_state_path(chosen)
                    relaxed_path = _result_path(chosen.get("ml_structure_path"))
                    chosen_family = _valid_text(chosen.get("family"))
                    if chosen_family == "protonated":
                        resolved_side = (
                            _valid_text(chosen.get("resolved_protonation_side"))
                            or _valid_text(chosen.get("resolved_placement_side"))
                            or None
                        )
                    else:
                        resolved_side = (
                            _valid_text(chosen.get("resolved_placement_side")) or None
                        )
                    viewer_options = structure_viewer_controls(
                        [initial_path, relaxed_path],
                        key_prefix=(
                            f"surface_pourbaix_viewer_{selected}_{chosen['state_id']}"
                        ),
                        expanded=False,
                        show_orientation_default=True,
                        show_unit_cell_default=True,
                    )

                    before_col, after_col = st.columns(2)
                    with before_col:
                        _show_structure_panel(
                            initial_path,
                            heading="Before relaxation",
                            title=(
                                f"{selected} | {chosen['state_id']} | "
                                "generated structure"
                            ),
                            viewer_options=viewer_options,
                            surface_side=resolved_side,
                        )
                    with after_col:
                        _show_structure_panel(
                            relaxed_path,
                            heading="After ML relaxation",
                            title=(
                                f"{selected} | {chosen['state_id']} | "
                                "relaxed structure"
                            ),
                            viewer_options=viewer_options,
                            surface_side=resolved_side,
                        )

                    source_path = _result_path(
                        chosen.get("source_structure_path")
                    )
                    with st.expander("Parent surface and calculation paths"):
                        st.markdown("**Parent surface used to generate this state**")
                        if source_path is not None:
                            st.code(str(source_path), language=None)
                        else:
                            st.write("No parent-surface path recorded.")
                        st.markdown("**State calculation directory**")
                        state_dir = (
                            relaxed_path.parent
                            if relaxed_path is not None
                            else (
                                initial_path.parent
                                if initial_path is not None
                                else None
                            )
                        )
                        if state_dir is not None:
                            st.code(str(state_dir), language=None)
                        else:
                            st.write("No state directory could be resolved.")
                        st.markdown("**Raw state ID**")
                        st.code(str(chosen["state_id"]), language=None)

        with result_tabs[2]:
            if state_summary is None or state_summary.empty:
                st.info("No state validation/provenance table is available.")
            else:
                surface_states = state_summary[
                    state_summary["surface_id"].astype(str) == selected
                ].copy()
                if "state_status" in surface_states.columns:
                    validation_summary = (
                        surface_states.groupby(
                            ["state_status", "pourbaix_eligible"],
                            dropna=False,
                        )
                        .size()
                        .reset_index(name="n_states")
                        .sort_values("n_states", ascending=False)
                    )
                    st.markdown("**Post-relaxation state validation**")
                    st.dataframe(
                        validation_summary,
                        width="stretch",
                        hide_index=True,
                    )

                    eligible_series = (
                        surface_states["pourbaix_eligible"]
                        .fillna(False)
                        .astype(bool)
                    )
                    excluded = surface_states[~eligible_series].copy()
                    if not excluded.empty:
                        st.warning(
                            f"{len(excluded)} relaxed state(s) for this surface were "
                            "excluded from the Pourbaix competition."
                        )
                        excluded_columns = [
                            "requested_state_label",
                            "final_state_label",
                            "state_status",
                            "postprocess_reason",
                            "n_desorbed_O2",
                            "n_desorbed_H2O",
                            "n_unbound_H",
                            "ml_initial_structure_path",
                            "ml_structure_path",
                            "state_id",
                        ]
                        st.dataframe(
                            excluded[
                                [
                                    column
                                    for column in excluded_columns
                                    if column in excluded.columns
                                ]
                            ],
                            width="stretch",
                            hide_index=True,
                        )

                with st.expander(
                    "All sampled states and full provenance",
                    expanded=False,
                ):
                    st.dataframe(
                        surface_states.drop(
                            columns=["_option_label"],
                            errors="ignore",
                        ),
                        width="stretch",
                        hide_index=True,
                    )
except Exception as exc:
    st.warning(str(exc))
