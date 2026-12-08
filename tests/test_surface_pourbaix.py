from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from dopingflow.surface_pourbaix import (
    _effective_surface_workers,
    _select_dft_candidates,
    build_surface_pourbaix_grid,
    enumerate_surface_states,
    parse_surface_pourbaix_config,
    resolve_surface_pourbaix_source_summary,
    surface_state_delta_g_eV,
    surface_state_display_label,
)
from dopingflow.surface_pourbaix_thermo import KB_EV_K, LN10
from dopingflow.surface_pourbaix_sampling import (
    coverage_count_options,
    enumerate_binary_patterns,
    exposed_sites,
    resolve_placement_side,
    symmetry_permutations,
)
from dopingflow.surface_pourbaix_postprocess import (
    analyze_relaxed_surface_state,
)
from dopingflow.leaching import (
    enumerate_leaching_sites,
    parse_leaching_config,
    resolve_surface_summary,
)


def _slab() -> Structure:
    lattice = Lattice.from_parameters(6.0, 6.0, 24.0, 90, 90, 90)
    species = ["Sn", "Sn", "Sb", "O", "O", "O", "O"]
    frac = [
        [0.25, 0.25, 0.38],
        [0.75, 0.75, 0.52],
        [0.25, 0.75, 0.62],
        [0.25, 0.25, 0.35],
        [0.75, 0.75, 0.55],
        [0.25, 0.75, 0.67],
        [0.75, 0.25, 0.30],
    ]
    return Structure(lattice, species, frac)


def test_default_ph_window_is_minus_one_to_three(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {"surface_pourbaix": {"enabled": True}}, tmp_path
    )
    assert cfg["pH_min"] == pytest.approx(-1.0)
    assert cfg["pH_max"] == pytest.approx(3.0)
    assert cfg["potential_scale"] == "SHE"
    assert cfg["protonation_side"] == "both"
    assert cfg["parallel_surfaces"] is False
    assert cfg["surface_workers"] == 2


def test_zero_single_family_coverage_is_accepted_as_clean(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "proton_coverages_pct": [0, 25, 100],
                "o_coverages_pct": [0, 25, 50, 100],
                "oh_coverages_pct": [0],
                "h2o_coverages_pct": [0, 50],
            }
        },
        tmp_path,
    )
    assert cfg["proton_coverages_pct"] == [25.0, 100.0]
    assert cfg["o_coverages_pct"] == [25.0, 50.0, 100.0]
    assert cfg["oh_coverages_pct"] == []
    assert cfg["h2o_coverages_pct"] == [50.0]


def test_surface_pourbaix_coverage_still_rejects_out_of_range_values(tmp_path) -> None:
    with pytest.raises(ValueError, match="o_coverages_pct values must lie in"):
        parse_surface_pourbaix_config(
            {
                "surface_pourbaix": {
                    "enabled": True,
                    "o_coverages_pct": [0, 25, 125],
                }
            },
            tmp_path,
        )


def test_rhe_che_is_ph_independent_for_fixed_rhe_potential() -> None:
    kwargs = dict(
        state_energy_eV=-11.0,
        clean_energy_eV=-10.0,
        delta_n_H=1,
        delta_n_O=0,
        h2_energy_eV=-6.0,
        h2o_energy_eV=-14.0,
        applied_potential_V=1.4,
        potential_scale="RHE",
        temperature_K=298.15,
    )
    low = surface_state_delta_g_eV(pH=-1.0, **kwargs)
    high = surface_state_delta_g_eV(pH=3.0, **kwargs)
    assert high == pytest.approx(low)


def test_she_che_has_expected_ph_slope() -> None:
    kwargs = dict(
        state_energy_eV=-11.0,
        clean_energy_eV=-10.0,
        delta_n_H=1,
        delta_n_O=0,
        h2_energy_eV=-6.0,
        h2o_energy_eV=-14.0,
        applied_potential_V=1.4,
        potential_scale="SHE",
        temperature_K=298.15,
    )
    low = surface_state_delta_g_eV(pH=-1.0, **kwargs)
    high = surface_state_delta_g_eV(pH=3.0, **kwargs)
    expected = 4.0 * KB_EV_K * 298.15 * LN10
    assert high - low == pytest.approx(expected)


def test_enumeration_includes_all_requested_surface_state_families(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "placement_side": "top",
                # This test checks family enumeration rather than the new
                # outermost-layer detector; keep the broad legacy site set so
                # mixed 50/50 O/OH has enough cation sites to be realizable.
                "surface_site_selection": "window",
                "surface_window_A": 4.0,
                "proton_coverages_pct": [50],
                "o_coverages_pct": [50],
                "oh_coverages_pct": [50],
                "h2o_coverages_pct": [50],
                "mixed_coverages_pct": [[50, 50]],
                "max_arrangements_per_stoichiometry": 2,
            }
        },
        tmp_path,
    )
    states = enumerate_surface_states(_slab(), cfg)
    families = {state["family"] for state in states}
    assert {"clean", "protonated", "O", "OH", "H2O", "mixed-O-OH"} <= families
    protonated = [state for state in states if state["family"] == "protonated"]
    assert protonated
    assert all(state["actual_coverage_pct"] > 0 for state in protonated)
    oh = [state for state in states if state["family"] == "OH"]
    assert oh and all(state["delta_n_H"] == state["delta_n_O"] for state in oh)
    water = [state for state in states if state["family"] == "H2O"]
    assert water and all(state["proton_electron_pairs"] == 0 for state in water)
    clean = next(state for state in states if state["family"] == "clean")
    assert clean["eligible_surface_oxygen_sites"] >= 1
    assert clean["eligible_surface_cation_sites"] >= 1


def test_grid_selects_lowest_free_energy_state() -> None:
    states = [
        dict(
            state_id="clean", family="clean", delta_n_H=0, delta_n_O=0,
            proton_electron_pairs=0, energy=-10.0,
        ),
        dict(
            state_id="H", family="protonated", delta_n_H=1, delta_n_O=0,
            proton_electron_pairs=1, energy=-14.0,
        ),
    ]
    grid, gaps = build_surface_pourbaix_grid(
        states,
        h2_energy_eV=-6.0,
        h2o_energy_eV=-14.0,
        potential_values=[0.0, 2.0],
        pH_values=[0.0],
        potential_scale="SHE",
        temperature_K=298.15,
        energy_key="energy",
        energy_level="test",
    )
    assert list(grid["stable_state_id"]) == ["H", "clean"]
    assert set(gaps["state_id"]) == {"clean", "H"}


def test_leaching_auto_prefers_surface_pourbaix_handoff(tmp_path) -> None:
    source_root = tmp_path / "structures-analysis"
    old_surface = source_root / "08_surfaces"
    old_surface.mkdir(parents=True)
    final_selected = old_surface / "surface_final_selected.csv"
    final_selected.write_text("surface_id\nold-clean-surface\n", encoding="utf-8")

    pourbaix_dir = source_root / "10_surface_pourbaix"
    pourbaix_dir.mkdir(parents=True)
    handoff = pourbaix_dir / "leaching_surface_states.csv"
    handoff.write_text("surface_id\nstable-electrochemical-surface\n", encoding="utf-8")

    config = {
        "surface": {
            "source_root": "structures-analysis",
            "outdir": "08_surfaces",
        },
        "surface_pourbaix": {
            "outdir": "10_surface_pourbaix",
        },
        "leaching": {
            "enabled": True,
            "source_mode": "auto",
        },
    }
    cfg = parse_leaching_config(config, tmp_path)
    assert resolve_surface_summary(config, cfg) == handoff.resolve()


def test_leaching_does_not_treat_surface_hydrogen_as_a_dopant(tmp_path) -> None:
    structure = _slab().copy()
    structure.append("H", [0.25, 0.75, 0.72])
    config = {
        "surface": {
            "host_species": "Sn",
            "anion_species": ["O"],
            "placement_side": "top",
            "cation_layer_tolerance_A": 2.0,
            "layers_per_zone": 1,
        },
        "leaching": {
            "enabled": True,
            "dopant_species": [],
            "zones": ["surface", "subsurface", "bulk"],
            "max_sites_per_surface_species": 20,
        },
    }
    cfg = parse_leaching_config(config, tmp_path)
    rows = enumerate_leaching_sites(
        {"host_species": "Sn", "dopant_species_json": "[]"},
        structure,
        cfg,
    )
    assert rows
    assert {row["dopant"] for row in rows} == {"Sb"}


def test_dft_candidate_selection_ignores_failed_ml_state_gap() -> None:
    records = [
        {
            "state_id": "clean",
            "family": "clean",
            "minimum_deltaG_above_stable_ml_eV": 0.0,
        },
        {
            "state_id": "good",
            "family": "OH",
            "minimum_deltaG_above_stable_ml_eV": 0.12,
        },
        {
            "state_id": "failed",
            "family": "O",
            "minimum_deltaG_above_stable_ml_eV": None,
        },
    ]
    cfg = {"dft": {"candidate_window_eV": 0.30, "max_states_per_surface": 10}}
    selected = _select_dft_candidates(records, cfg)
    assert [row["state_id"] for row in selected] == ["clean", "good"]


def test_surface_pourbaix_direct_surface_source_does_not_require_segregation(tmp_path) -> None:
    surface_dir = tmp_path / "structures-analysis" / "08_surfaces"
    surface_dir.mkdir(parents=True)
    direct = surface_dir / "surface_final_selected.csv"
    direct.write_text("surface_id\ndirect-surface\n", encoding="utf-8")

    config = {
        "surface": {
            "source_root": "structures-analysis",
            "outdir": "08_surfaces",
        },
        "surface_pourbaix": {
            "enabled": True,
            "source_mode": "surface",
        },
    }
    path, mode = resolve_surface_pourbaix_source_summary(config, tmp_path)
    assert path == direct.resolve()
    assert mode == "final-selected"


def test_surface_pourbaix_auto_prefers_direct_surface_over_existing_segregation(tmp_path) -> None:
    root = tmp_path / "structures-analysis"
    surface_dir = root / "08_surfaces"
    surface_dir.mkdir(parents=True)
    direct = surface_dir / "surface_final_selected.csv"
    direct.write_text("surface_id\ndirect-surface\n", encoding="utf-8")

    segregation_dir = root / "09_surface_segregation"
    segregation_dir.mkdir(parents=True)
    segregation = segregation_dir / "surface_segregation_summary.csv"
    segregation.write_text("surface_id\nsegregated-surface\n", encoding="utf-8")

    config = {
        "surface": {
            "source_root": "structures-analysis",
            "outdir": "08_surfaces",
        },
        "surface_segregation": {
            "source_root": "structures-analysis",
            "outdir": "09_surface_segregation",
        },
        "surface_pourbaix": {
            "enabled": True,
            "source_mode": "auto",
        },
    }

    auto_path, auto_mode = resolve_surface_pourbaix_source_summary(config, tmp_path)
    assert auto_path == direct.resolve()
    assert auto_mode == "final-selected"

    config["surface_pourbaix"]["source_mode"] = "segregation"
    seg_path, seg_mode = resolve_surface_pourbaix_source_summary(config, tmp_path)
    assert seg_path == segregation.resolve()
    assert seg_mode == "segregation"


def test_coverage_rounding_uses_actual_surface_site_count() -> None:
    assert coverage_count_options(12, 25.0) == [3]
    assert coverage_count_options(12, 50.0) == [6]
    # 25% of ten sites is exactly halfway between two and three occupied sites,
    # so both finite-cell realizations are intentionally retained.
    assert coverage_count_options(10, 25.0) == [2, 3]
    assert coverage_count_options(10, 75.0) == [7, 8]


def _corrugated_two_layer_oxide() -> Structure:
    lattice = Lattice.from_parameters(8.0, 8.0, 30.0, 90, 90, 90)
    species = (
        ["Sn"] * 4
        + ["O"] * 4   # bottom outer O
        + ["O"] * 4   # bottom second O layer
        + ["O"] * 4   # top second O layer
        + ["O"] * 4   # top outer O
    )
    frac = (
        [[0.20, 0.20, 0.32], [0.70, 0.20, 0.32], [0.20, 0.70, 0.68], [0.70, 0.70, 0.68]]
        + [[0.10, 0.10, 0.250], [0.40, 0.10, 0.253], [0.10, 0.40, 0.257], [0.40, 0.40, 0.260]]
        + [[0.15, 0.15, 0.313], [0.45, 0.15, 0.314], [0.15, 0.45, 0.316], [0.45, 0.45, 0.317]]
        + [[0.15, 0.15, 0.683], [0.45, 0.15, 0.684], [0.15, 0.45, 0.686], [0.45, 0.45, 0.687]]
        + [[0.10, 0.10, 0.740], [0.40, 0.10, 0.743], [0.10, 0.40, 0.747], [0.40, 0.40, 0.750]]
    )
    return Structure(lattice, species, frac)


def test_outermost_layer_site_detection_excludes_second_oxygen_layer() -> None:
    structure = _corrugated_two_layer_oxide()
    normal = [0.0, 0.0, 1.0]

    outer = exposed_sites(
        structure,
        ["O"],
        normal=normal,
        placement_side="both",
        window_A=2.0,
        selection_mode="outermost-layer",
        layer_gap_A=0.75,
    )
    legacy = exposed_sites(
        structure,
        ["O"],
        normal=normal,
        placement_side="both",
        window_A=2.0,
        selection_mode="window",
        layer_gap_A=0.75,
    )

    assert len(outer) == 8
    assert {sign for _, sign in outer} == {-1, 1}
    # The legacy height window includes atoms from the second O layer as well.
    # The exact count depends on the synthetic layer corrugation at the 2 Å edge.
    assert len(legacy) > len(outer)


def test_100_percent_protonation_uses_only_detected_outermost_oxygen_layer(
    tmp_path,
) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "placement_side": "both",
                "protonation_side": "both",
                "surface_site_selection": "outermost-layer",
                "surface_layer_gap_A": 0.75,
                "surface_window_A": 2.0,
                "state_families": ["clean", "protonated"],
                "proton_coverages_pct": [100],
            }
        },
        tmp_path,
    )
    states = enumerate_surface_states(_corrugated_two_layer_oxide(), cfg)
    protonated = next(state for state in states if state["family"] == "protonated")
    assert protonated["eligible_protonation_oxygen_sites"] == 8
    assert protonated["delta_n_H"] == 8
    assert protonated["actual_coverage_pct"] == pytest.approx(100.0)
    assert len(protonated["eligible_protonation_site_indices"]) == 8
    assert set(protonated["eligible_protonation_site_sides"]) == {-1, 1}


def _dopant_bottom_slab() -> Structure:
    lattice = Lattice.from_parameters(6.0, 6.0, 24.0, 90, 90, 90)
    return Structure(
        lattice,
        ["Sn", "Sn", "Sb", "In", "O", "O"],
        [
            [0.25, 0.25, 0.30],
            [0.75, 0.75, 0.70],
            [0.25, 0.75, 0.32],
            [0.75, 0.25, 0.38],
            [0.25, 0.25, 0.25],
            [0.75, 0.75, 0.75],
        ],
    )


def test_dopant_nearest_side_selects_side_closest_to_codopants() -> None:
    structure = _dopant_bottom_slab()
    side, info = resolve_placement_side(
        structure,
        {
            "placement_side": "dopant-nearest",
            "anion_species": ["O"],
            "host_species": "Sn",
            "side_target_species": ["Sb", "In"],
            "dopant_side_tie_tolerance_A": 0.10,
        },
    )
    assert side == "bottom"
    assert info["side_target_species"] == ["Sb", "In"]
    assert info["bottom_dopant_depth_A"] < info["top_dopant_depth_A"]


def _symmetric_square_slab() -> Structure:
    lattice = Lattice.from_parameters(4.0, 4.0, 20.0, 90, 90, 90)
    xy = [
        [0.25, 0.25],
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.75],
    ]
    species = ["Sn"] * 4 + ["O"] * 4
    frac = [[x, y, 0.45] for x, y in xy] + [[x, y, 0.55] for x, y in xy]
    return Structure(lattice, species, frac)


def test_surface_site_symmetry_reduces_equivalent_single_occupations() -> None:
    structure = _symmetric_square_slab()
    sites = [(4, 1), (5, 1), (6, 1), (7, 1)]
    permutations = symmetry_permutations(
        structure,
        sites,
        enabled=True,
        symprec_A=0.05,
        mapping_tolerance_A=0.10,
    )
    assert len(permutations) > 1

    patterns, stats = enumerate_binary_patterns(
        structure,
        sites,
        1,
        {
            "symmetry_reduce": True,
            "symmetry_symprec_A": 0.05,
            "symmetry_angle_tolerance_deg": 5.0,
            "symmetry_mapping_tolerance_A": 0.10,
            "max_raw_configurations_per_stoichiometry": 1000,
            "max_arrangements_per_stoichiometry": 8,
            "anion_species": ["O"],
            "host_species": "Sn",
            "side_target_species": [],
        },
    )
    assert stats["raw_total"] == 4
    assert stats["symmetry_unique"] == 1
    assert len(patterns) == 1


def test_surface_state_display_labels_use_actual_coverage_not_arrangement_ids() -> None:
    assert surface_state_display_label(
        {
            "state_id": "protonated_H04_arr006",
            "family": "protonated",
            "actual_coverage_pct": 33.333333,
        }
    ) == "Protonated lattice O — 33.3%"
    assert surface_state_display_label(
        {
            "state_id": "O_02_arr004",
            "family": "O",
            "actual_coverage_pct": 20.0,
        }
    ) == "O* — 20%"
    assert surface_state_display_label(
        {
            "state_id": "mixed_O02_OH03_arr007",
            "family": "mixed-O-OH",
            "actual_o_coverage_pct": 20.0,
            "actual_oh_coverage_pct": 30.0,
        }
    ) == "Mixed O*/OH* — 20% O* + 30% OH*"
    assert surface_state_display_label(
        {"state_id": "clean", "family": "clean"}
    ) == "Clean"


def _postprocess_parent() -> Structure:
    lattice = Lattice.from_parameters(6.0, 6.0, 20.0, 90, 90, 90)
    return Structure(
        lattice,
        ["Sn", "Sn", "O", "O"],
        [
            [0.25, 0.25, 0.45],
            [0.75, 0.75, 0.45],
            [0.25, 0.25, 0.38],
            [0.75, 0.75, 0.38],
        ],
    )


def _mixed_o_oh_generated() -> tuple[Structure, Structure, dict]:
    parent = _postprocess_parent()
    generated = parent.copy()
    o_site_0 = parent[0].coords + [0.0, 0.0, 2.0]
    o_site_1 = parent[1].coords + [0.0, 0.0, 2.0]
    generated.append("O", o_site_0, coords_are_cartesian=True)
    generated.append("O", o_site_1, coords_are_cartesian=True)
    generated.append(
        "H",
        o_site_1 + [0.0, 0.0, 0.98],
        coords_are_cartesian=True,
    )
    state = {
        "state_id": "mixed_O01_OH01_arr001",
        "family": "mixed-O-OH",
        "delta_n_H": 1,
        "delta_n_O": 2,
        "site_indices": [0, 1],
        "o_site_indices": [0],
        "oh_site_indices": [1],
        "eligible_surface_oxygen_sites": 2,
        "eligible_surface_cation_sites": 2,
    }
    return parent, generated, state


def _postprocess_cfg() -> dict:
    return {
        "anion_species": ["O"],
        "postprocess_validate_relaxed_states": True,
        "postprocess_oh_bond_cutoff_A": 1.25,
        "postprocess_oo_bond_cutoff_A": 1.75,
        "postprocess_surface_attachment_cutoff_A": 2.80,
        "postprocess_hh_bond_cutoff_A": 0.90,
        "postprocess_exclude_desorbed": True,
        "postprocess_exclude_fragmented": True,
        "postprocess_allow_reclassified": True,
    }


def test_postprocess_retains_intact_mixed_o_oh_state() -> None:
    parent, generated, state = _mixed_o_oh_generated()
    result = analyze_relaxed_surface_state(
        parent,
        generated,
        generated.copy(),
        state,
        _postprocess_cfg(),
    )
    assert result["state_status"] == "retained"
    assert result["pourbaix_eligible"] is True
    assert result["final_family"] == "mixed-O-OH"
    assert result["n_surface_O"] == 1
    assert result["n_surface_OH"] == 1
    assert result["n_desorbed_O2"] == 0


def test_postprocess_excludes_mixed_state_that_forms_detached_o2() -> None:
    parent, generated, state = _mixed_o_oh_generated()
    coords = generated.cart_coords.copy()

    # The two added oxygen atoms form an O-O molecule far from the slab.
    coords[4] = [2.4, 2.4, 16.0]
    coords[5] = [3.6, 2.4, 16.0]
    # The proton transfers back to an original lattice oxygen.
    coords[6] = parent[2].coords + [0.0, 0.0, 0.98]
    relaxed = Structure(
        generated.lattice,
        [site.specie for site in generated],
        coords,
        coords_are_cartesian=True,
    )

    result = analyze_relaxed_surface_state(
        parent,
        generated,
        relaxed,
        state,
        _postprocess_cfg(),
    )
    assert result["state_status"] == "desorbed"
    assert result["pourbaix_eligible"] is False
    assert result["n_desorbed_O2"] == 1
    assert result["n_protonated_lattice_O"] == 1


def test_postprocess_reclassifies_surface_bound_oh_disproportionation() -> None:
    parent = _postprocess_parent()
    generated = parent.copy()
    o0 = parent[0].coords + [0.0, 0.0, 2.0]
    o1 = parent[1].coords + [0.0, 0.0, 2.0]
    generated.append("O", o0, coords_are_cartesian=True)
    generated.append("H", o0 + [0.0, 0.0, 0.98], coords_are_cartesian=True)
    generated.append("O", o1, coords_are_cartesian=True)
    generated.append("H", o1 + [0.0, 0.0, 0.98], coords_are_cartesian=True)

    state = {
        "state_id": "OH_02_arr001",
        "family": "OH",
        "delta_n_H": 2,
        "delta_n_O": 2,
        "site_indices": [0, 1],
        "eligible_surface_oxygen_sites": 2,
        "eligible_surface_cation_sites": 2,
    }

    coords = generated.cart_coords.copy()
    # Move both H atoms onto the second added O: O* + H2O* remains surface-bound.
    coords[5] = o1 + [0.70, 0.0, 0.70]
    coords[7] = o1 + [-0.70, 0.0, 0.70]
    relaxed = Structure(
        generated.lattice,
        [site.specie for site in generated],
        coords,
        coords_are_cartesian=True,
    )

    result = analyze_relaxed_surface_state(
        parent,
        generated,
        relaxed,
        state,
        _postprocess_cfg(),
    )
    assert result["state_status"] == "reclassified"
    assert result["pourbaix_eligible"] is True
    assert result["n_surface_O"] == 1
    assert result["n_surface_H2O"] == 1
    assert result["final_family"] == "reconstructed"
    assert "O*" in result["final_state_label"]
    assert "H₂O*" in result["final_state_label"]


def test_pourbaix_grid_ignores_postprocess_ineligible_low_energy_state() -> None:
    states = [
        {
            "state_id": "clean",
            "family": "clean",
            "final_family": "clean",
            "pourbaix_eligible": True,
            "delta_n_H": 0,
            "delta_n_O": 0,
            "proton_electron_pairs": 0,
            "energy": -10.0,
        },
        {
            "state_id": "detached_o2",
            "family": "O",
            "final_family": "desorbed",
            "pourbaix_eligible": False,
            "delta_n_H": 0,
            "delta_n_O": 2,
            "proton_electron_pairs": -4,
            "energy": -100.0,
        },
        {
            "state_id": "valid_oh",
            "family": "OH",
            "final_family": "OH",
            "pourbaix_eligible": True,
            "delta_n_H": 1,
            "delta_n_O": 1,
            "proton_electron_pairs": -1,
            "energy": -11.0,
        },
    ]
    grid, _ = build_surface_pourbaix_grid(
        states,
        h2_energy_eV=-6.0,
        h2o_energy_eV=-14.0,
        potential_values=[0.0, 1.0],
        pH_values=[0.0],
        potential_scale="SHE",
        temperature_K=298.15,
        energy_key="energy",
        energy_level="test",
    )
    assert "detached_o2" not in set(grid["stable_state_id"])


def test_display_label_prefers_post_relaxation_final_chemistry() -> None:
    assert surface_state_display_label(
        {
            "state_id": "OH_02_arr001",
            "family": "OH",
            "actual_coverage_pct": 100.0,
            "final_family": "reconstructed",
            "final_state_label": "Reconstructed surface — 50% O*, 50% H₂O*",
        }
    ) == "Reconstructed surface — 50% O*, 50% H₂O*"


def _ten_site_bottom_surface() -> Structure:
    lattice = Lattice.from_parameters(10.0, 10.0, 24.0, 90, 90, 90)
    xy = [
        (0.10, 0.10), (0.30, 0.10), (0.50, 0.10), (0.70, 0.10), (0.90, 0.10),
        (0.10, 0.40), (0.30, 0.40), (0.50, 0.40), (0.70, 0.40), (0.90, 0.40),
    ]
    species = ["Sn"] * 10 + ["O"] * 10
    frac = (
        [[x, y, 0.30] for x, y in xy]
        + [[x, y, 0.25] for x, y in xy]
    )
    return Structure(lattice, species, frac)


def test_legacy_site_caps_do_not_truncate_100_percent_coverage(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "placement_side": "bottom",
                "protonation_side": "same-as-adsorbates",
                "surface_window_A": 1.5,
                "state_families": ["clean", "protonated", "O"],
                "proton_coverages_pct": [100],
                "o_coverages_pct": [100],
                # Reproduce an older saved GUI configuration.
                "max_surface_oxygen_sites": 8,
                "max_surface_cation_sites": 8,
                "max_arrangements_per_stoichiometry": 2,
            }
        },
        tmp_path,
    )
    assert cfg["max_surface_oxygen_sites"] == 0
    assert cfg["max_surface_cation_sites"] == 0

    states = enumerate_surface_states(_ten_site_bottom_surface(), cfg)
    protonated = next(state for state in states if state["family"] == "protonated")
    oxygen = next(state for state in states if state["family"] == "O")

    assert protonated["eligible_protonation_oxygen_sites"] == 10
    assert protonated["delta_n_H"] == 10
    assert protonated["actual_coverage_pct"] == pytest.approx(100.0)

    assert oxygen["eligible_adsorbate_cation_sites"] == 10
    assert oxygen["delta_n_O"] == 10
    assert oxygen["actual_coverage_pct"] == pytest.approx(100.0)


def _two_sided_surface() -> Structure:
    lattice = Lattice.from_parameters(6.0, 6.0, 24.0, 90, 90, 90)
    return Structure(
        lattice,
        ["Sn", "Sn", "Sn", "Sn", "O", "O", "O", "O"],
        [
            [0.25, 0.25, 0.30],
            [0.75, 0.75, 0.30],
            [0.25, 0.25, 0.70],
            [0.75, 0.75, 0.70],
            [0.25, 0.75, 0.25],
            [0.75, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
        ],
    )


def test_protonation_side_can_be_both_while_adsorbates_use_one_side(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "placement_side": "bottom",
                "protonation_side": "both",
                "surface_window_A": 1.5,
                "state_families": ["clean", "protonated", "O"],
                "proton_coverages_pct": [100],
                "o_coverages_pct": [100],
                "max_arrangements_per_stoichiometry": 2,
            }
        },
        tmp_path,
    )
    states = enumerate_surface_states(_two_sided_surface(), cfg)
    protonated = next(state for state in states if state["family"] == "protonated")
    oxygen = next(state for state in states if state["family"] == "O")

    assert protonated["resolved_protonation_side"] == "both"
    assert protonated["eligible_protonation_oxygen_sites"] == 4
    assert protonated["delta_n_H"] == 4
    assert set(protonated["site_sides"]) == {-1, 1}

    assert oxygen["resolved_placement_side"] == "bottom"
    assert oxygen["eligible_adsorbate_cation_sites"] == 2
    assert oxygen["delta_n_O"] == 2
    assert set(oxygen["site_sides"]) == {-1}


def test_protonation_can_follow_adsorbate_side(tmp_path) -> None:
    cfg = parse_surface_pourbaix_config(
        {
            "surface_pourbaix": {
                "enabled": True,
                "placement_side": "bottom",
                "protonation_side": "same-as-adsorbates",
                "surface_window_A": 1.5,
                "state_families": ["clean", "protonated"],
                "proton_coverages_pct": [100],
            }
        },
        tmp_path,
    )
    states = enumerate_surface_states(_two_sided_surface(), cfg)
    protonated = next(state for state in states if state["family"] == "protonated")
    assert protonated["resolved_protonation_side"] == "bottom"
    assert protonated["eligible_protonation_oxygen_sites"] == 2
    assert protonated["delta_n_H"] == 2
    assert set(protonated["site_sides"]) == {-1}


def test_parallel_surface_workers_use_requested_cpu_concurrency() -> None:
    cfg = {
        "parallel_surfaces": True,
        "surface_workers": 4,
        "screen": {"device": "cpu"},
        "dft": {"enabled": False, "execute": False},
    }
    workers, reason = _effective_surface_workers(cfg, 3)
    assert workers == 3
    assert "CPU surface-level" in reason


def test_parallel_surface_workers_remain_serial_when_disabled() -> None:
    cfg = {
        "parallel_surfaces": False,
        "surface_workers": 8,
        "screen": {"device": "cpu"},
        "dft": {"enabled": False, "execute": False},
    }
    workers, _ = _effective_surface_workers(cfg, 5)
    assert workers == 1


def test_parallel_surface_workers_limit_single_cuda_device_to_one() -> None:
    cfg = {
        "parallel_surfaces": True,
        "surface_workers": 4,
        "screen": {"device": "cuda"},
        "dft": {"enabled": False, "execute": False},
    }
    workers, reason = _effective_surface_workers(cfg, 4)
    assert workers == 1
    assert "single-GPU safety" in reason


def test_parallel_surface_workers_avoid_nested_gpaw_execution() -> None:
    cfg = {
        "parallel_surfaces": True,
        "surface_workers": 4,
        "screen": {"device": "cpu"},
        "dft": {"enabled": True, "execute": True},
    }
    workers, reason = _effective_surface_workers(cfg, 4)
    assert workers == 1
    assert "GPAW/MPI" in reason


def test_parallel_surface_worker_count_must_be_positive(tmp_path) -> None:
    with pytest.raises(ValueError, match="surface_workers must be positive"):
        parse_surface_pourbaix_config(
            {
                "surface_pourbaix": {
                    "enabled": True,
                    "parallel_surfaces": True,
                    "surface_workers": 0,
                }
            },
            tmp_path,
        )


def test_grouped_state_settings_roundtrip_and_parser(tmp_path):
    import copy
    from dopingflow.surface_pourbaix_config import (
        pack_state_settings, unpack_state_settings, parse_surface_pourbaix_config,
    )
    flat = {
        "enabled": True,
        "slab_files": ["Pd.vasp"],
        "state_families": ["clean", "H", "CO", "mixed-H-CO"],
        "h_coverages_pct": [25, 50],
        "co_coverages_pct": [25],
        "mixed_h_co_coverages_pct": [[25, 25]],
        "placement_side": "top",
        "protonation_side": "both",
        "metal_site_types": ["ontop", "bridge"],
        "co_binding_modes": ["C-down", "side-on"],
        "co_orientation_limit": 3,
        "co_activity": 0.1,
        "symmetry_reduce": False,
        "max_arrangements_per_stoichiometry": 2,
        "screen": {"backend": "mace", "model": "mh-1", "task": "matpes_r2scan"},
        "adsorbates": {},
        "pH_min": 0.0,
        "pH_max": 14.0,
    }
    original = copy.deepcopy(flat)
    grouped = pack_state_settings(flat)
    assert grouped["coverage"]["state_families"] == flat["state_families"]
    assert grouped["placement"]["placement_side"] == "top"
    assert grouped["metal_adsorption"]["co_binding_modes"] == ["C-down", "side-on"]
    assert grouped["sampling"]["max_arrangements_per_stoichiometry"] == 2
    assert "state_families" not in grouped
    assert unpack_state_settings(grouped) == flat == original
    assert pack_state_settings(grouped) == grouped
    legacy_cfg = parse_surface_pourbaix_config({"surface_pourbaix": flat}, tmp_path)
    grouped_cfg = parse_surface_pourbaix_config({"surface_pourbaix": grouped}, tmp_path)
    assert grouped_cfg == legacy_cfg
    assert grouped_cfg["state_families"] == flat["state_families"]


def test_mixed_state_settings_preserve_flat_overrides_and_other_tables():
    from dopingflow.surface_pourbaix_config import pack_state_settings, unpack_state_settings
    mixed = {
        "coverage": {"h_coverages_pct": [25], "future_option": True},
        "metal_adsorption": {"co_coverages_pct": [50]},
        "h_coverages_pct": [75],
        "adsorbates": {"CO": {"molecule": "CO"}},
        "screen": {"backend": "dpa4", "model": "DPA4-Nano-OMat24-v20260805"},
    }
    flat = unpack_state_settings(mixed)
    assert flat["h_coverages_pct"] == [75]
    assert flat["co_coverages_pct"] == [50]
    packed = pack_state_settings(mixed)
    assert packed["coverage"] == {
        "future_option": True, "h_coverages_pct": [75], "co_coverages_pct": [50],
    }
    assert packed["screen"] == mixed["screen"]
    assert packed["adsorbates"] == mixed["adsorbates"]
    assert unpack_state_settings(packed) == flat


def test_grouped_state_settings_toml_serialization(tmp_path):
    from dopingflow.surface_pourbaix_config import pack_state_settings, unpack_state_settings
    from dopingflow import surface_pourbaix as pb
    flat = {
        "state_families": ["clean", "H", "CO"],
        "h_coverages_pct": [25, 50],
        "placement_side": "top",
        "metal_site_types": ["ontop"],
        "symmetry_reduce": True,
        "screen": {"backend": "dpa4", "model": "DPA4-Nano-OMat24-v20260805", "task": ""},
    }
    # This is the TOML shape written by the GUI. No optional GUI dependency
    # is needed to validate parsing of the resulting tables.
    raw = pb.tomllib.loads("""
[surface_pourbaix.coverage]
state_families = ["clean", "H", "CO"]
h_coverages_pct = [25, 50]
[surface_pourbaix.placement]
placement_side = "top"
[surface_pourbaix.metal_adsorption]
metal_site_types = ["ontop"]
[surface_pourbaix.sampling]
symmetry_reduce = true
[surface_pourbaix.screen]
backend = "dpa4"
model = "DPA4-Nano-OMat24-v20260805"
task = ""
""")
    assert unpack_state_settings(raw["surface_pourbaix"]) == flat
    assert pack_state_settings(flat) == raw["surface_pourbaix"]
