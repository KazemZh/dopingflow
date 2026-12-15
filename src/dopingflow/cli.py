# src/dopingflow/cli.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from dopingflow.alloy_hull import run_alloy_hull_from_toml
from dopingflow.bandgap import run_bandgap_from_toml
from dopingflow.collect_relative import run_collect_from_toml
from dopingflow.correction_workflow import run_corrections_fit_from_toml
from dopingflow.corrections import load_correction_model
from dopingflow.filtering import run_filtering_from_toml
from dopingflow.formation_oxygen_extensions import run_formation_from_toml
from dopingflow.generate import run_generate_from_toml
from dopingflow.logging import setup_logging
from dopingflow.oxidation import run_oxidation_from_toml
from dopingflow.conductivity import rebuild_reference_comparison_from_toml, run_conductivity_from_toml
from dopingflow.leaching import run_leaching_from_toml
from dopingflow.site_preference import run_site_preference_from_toml
from dopingflow.surface_segregation import run_surface_segregation_from_toml
from dopingflow.surface_pourbaix import run_surface_pourbaix_from_toml
from dopingflow.surface_staged import (
    run_surface_refine_from_toml,
    run_surface_scan_from_toml,
    run_surface_workflow_from_toml,
)
from dopingflow.phase_diagram_convergence_extensions import run_phase_diagram_from_toml
from dopingflow.refs_oxygen_extensions import run_refs_build_from_toml
from dopingflow.relax import run_relax_from_toml
from dopingflow.scan import run_scan_from_toml
from dopingflow.sequential_extensions import run_sequential_from_toml
from dopingflow.vacancies import run_vacancies_from_toml
from dopingflow.vacancy_mc_staged import (
    run_vacancy_finalize_from_toml,
    run_vacancy_mc_search_from_toml,
    validate_vacancy_finalize_from_toml,
)

app = typer.Typer(help="dopingflow: ML doping workflow pipeline")


def _init(config: Path, verbose: bool) -> None:
    root = config.resolve().parent
    setup_logging(root, verbose=verbose)


@app.command("refs-build")
def refs_build_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 00: Build/cache reference energies."""
    _init(config, verbose)
    run_refs_build_from_toml(config)


@app.command("generate")
def generate_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 01: Generate random doped structures."""
    _init(config, verbose)
    run_generate_from_toml(config)


@app.command("corrections-fit")
def corrections_fit_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Optional: fit/reuse a same-backend experimental energy correction."""
    _init(config, verbose)
    output = run_corrections_fit_from_toml(config)
    if output is None:
        typer.echo("Energy correction is disabled; no model was fitted.")
    else:
        model = load_correction_model(output)
        typer.echo(
            f"\nWrote correction model: {output}\n"
            f"Selected family: {model.model_family.upper()}\n"
            f"Terms: {', '.join(model.correction_terms)}"
        )


@app.command("corrections-apply")
def corrections_apply_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Fit/apply M0/M1/CCE to external structures; optional missing-energy SPC."""
    from dopingflow.correction_batch import run_corrections_apply_from_toml

    _init(config, verbose)
    output = run_corrections_apply_from_toml(config)
    typer.echo(f"Wrote batch correction results: {output}")


@app.command("scan")
def scan_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 02: Symmetry-unique scan + M3GNet single-point energies (top-k)."""
    _init(config, verbose)
    run_scan_from_toml(config)


@app.command("relax")
def relax_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 03: Relax scanned candidates with the configured MLFF backend."""
    _init(config, verbose)
    run_relax_from_toml(config)


@app.command("filter")
def filter_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    only: Optional[str] = typer.Option(None, "--only", help="Run only one folder name (e.g. Sb5_Zr5)"),
    force: bool = typer.Option(False, "--force", help="Rerun even if outputs already exist"),
    window_meV: Optional[float] = typer.Option(None, "--window-mev", help="Override window filter (forces mode=window)"),
    topn: Optional[int] = typer.Option(None, "--topn", help="Override top-N filter (forces mode=topn)"),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 04: Filter relaxed candidates (window or top-N)."""
    _init(config, verbose)
    run_filtering_from_toml(config, only=only, force=force, window_meV=window_meV, topn=topn)


@app.command("bandgap")
def bandgap_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 05: Predict bandgap for filtered relaxed candidates (ALIGNN)."""
    _init(config, verbose)
    run_bandgap_from_toml(config)


@app.command("formation")
def formation_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 06: Compute formation energies using cached references."""
    _init(config, verbose)
    run_formation_from_toml(config)


@app.command("collect")
def collect_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 07: Collect selected candidates into one CSV database."""
    _init(config, verbose)
    out_path = run_collect_from_toml(config)
    typer.echo(f"\nWrote database CSV: {out_path}")


@app.command("alloy-hull")
def alloy_hull_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 08: Build restricted one-dimensional alloy convex hull."""
    _init(config, verbose)
    out_path = run_alloy_hull_from_toml(config)
    typer.echo(f"\nWrote alloy-hull CSV: {out_path}")


@app.command("phase-diagram")
def phase_diagram_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 09: Compute full phase-diagram energy above hull."""
    _init(config, verbose)
    out_path = run_phase_diagram_from_toml(config)
    typer.echo(f"\nWrote phase-diagram CSV: {out_path}")


@app.command("vacancies")
def vacancies_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 10: Search oxygen vacancies, ML-screen, relax, and rerank."""
    _init(config, verbose)
    out_path = run_vacancies_from_toml(config)
    typer.echo(f"\nWrote vacancy database CSV: {out_path}")


@app.command("vacancies-mc-search")
def vacancies_mc_search_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Run only Monte Carlo occupation search with the mc_* calculator."""
    _init(config, verbose)
    out_path = run_vacancy_mc_search_from_toml(config)
    typer.echo(f"\nWrote MC-search database CSV: {out_path}")


@app.command("vacancies-finalize")
def vacancies_finalize_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
    check_only: bool = typer.Option(
        False,
        "--check-only",
        help="Validate the GRACE checkpoint handoff without loading MACE or a GPU",
    ),
) -> None:
    """Validate or finalize completed GRACE MC searches with the final calculator."""
    _init(config, verbose)
    if check_only:
        parents = validate_vacancy_finalize_from_toml(config)
        typer.echo(f"Validated {len(parents)} GRACE parent checkpoints; no MLFF calculations run.")
        for parent in parents:
            typer.echo(f"  OK {parent}")
        return
    out_path = run_vacancy_finalize_from_toml(config)
    typer.echo(f"\nWrote finalized vacancy database CSV: {out_path}")


@app.command("oxidation")
def oxidation_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    strategy: Optional[str] = typer.Option(
        None,
        "--strategy",
        help="Override [oxidation].strategy: structural, ml, dft, or combined",
    ),
    methods: Optional[str] = typer.Option(
        None,
        "--methods",
        help=(
            "Comma-separated method override. Choices: bond-valence,toss-gnn,"
            "chgnet,bertos,dft-electronic,bader,wannier,eos"
        ),
    ),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 12: Analyze oxidation states/electronic descriptors on relaxed parent and O-vacancy structures."""
    _init(config, verbose)
    out_path = run_oxidation_from_toml(
        config,
        strategy_override=strategy,
        methods_override=methods,
    )
    typer.echo(f"\nWrote oxidation-state results JSON: {out_path}")


@app.command("site-preference")
def site_preference_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 11: Analyze dopant ordering, pair/site preferences, SRO, and optional ordering scans."""
    _init(config, verbose)
    output = run_site_preference_from_toml(config)
    if output is None:
        typer.echo("Site-preference stage disabled; set [site_preference].enabled=true")
        return
    typer.echo(f"\nWrote site-preference summary: {output}")


@app.command("conductivity")
def conductivity_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview selection without DFT or transport"),
    reference_only: bool = typer.Option(
        False,
        "--reference-only",
        help="Calculate/reuse only the selected conductivity reference and rebuild comparison tables from saved target results",
    ),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Step 13: Calculate band conductivity/tau on oxidation-style selected targets."""
    _init(config, verbose)
    if reference_only:
        if dry_run:
            raise typer.BadParameter("--reference-only cannot be combined with --dry-run")
        output = rebuild_reference_comparison_from_toml(config)
        typer.echo(f"Wrote reference comparison results: {output}")
        return
    output = run_conductivity_from_toml(config, dry_run=dry_run)
    if output is None:
        typer.echo("Conductivity disabled; set [conductivity].enabled=true")
        return
    typer.echo(f"Wrote conductivity results: {output}")
    if not dry_run:
        import json
        results = json.loads(output.read_text())["results"]
        failed = sum(row["status"] != "calculated" for row in results)
        if failed:
            typer.echo(f"{failed}/{len(results)} targets did not complete; see per-target errors")
            raise typer.Exit(code=1)


@app.command("surface-scan")
def surface_scan_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 14a: Generate, relax, and rank surface orientations/terminations."""
    _init(config, verbose)
    output = run_surface_scan_from_toml(config)
    if output is None:
        typer.echo("Surface stage disabled; set [surface].enabled=true")
        return
    typer.echo(f"\nWrote surface screen summary: {output}")


@app.command("surface-refine")
def surface_refine_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 14b: Re-evaluate the surface shortlist with a higher-fidelity MLFF."""
    _init(config, verbose)
    output = run_surface_refine_from_toml(config)
    if output is None:
        typer.echo("Surface refinement disabled; set [surface.refine].enabled=true")
        return
    typer.echo(f"\nWrote refined surface summary: {output}")


@app.command("surface")
def surface_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 14: Run surface screening and optional higher-fidelity refinement."""
    _init(config, verbose)
    output = run_surface_workflow_from_toml(config)
    if output is None:
        typer.echo("Surface stage disabled; set [surface].enabled=true")
        return
    typer.echo(f"\nWrote surface workflow summary: {output}")


@app.command("surface-segregation")
def surface_segregation_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Write the selected-surface MC plan without running MLFF calculations",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 15: Sample finite-temperature dopant segregation on selected surfaces."""
    _init(config, verbose)
    output = run_surface_segregation_from_toml(config, dry_run=dry_run)
    if output is None:
        typer.echo(
            "Surface segregation stage disabled; "
            "set [surface_segregation].enabled=true"
        )
        return
    typer.echo(f"\nWrote surface segregation output: {output}")


@app.command("adsorption-search")
def adsorption_search_cmd(config: Path = typer.Option(Path("input.toml"), "-c", "--config",exists=True),
                          dry_run: bool = typer.Option(False,"--dry-run")):
    """Relax and rank automatic single-molecule adsorption candidates."""
    from dopingflow.automatic_adsorption import run
    from dopingflow.surface_pourbaix import tomllib
    for report in run(tomllib.loads(config.read_text()),config.resolve().parent,dry_run=dry_run):
        typer.echo(str(report))


@app.command("surface-pourbaix")
def surface_pourbaix_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview electrochemical surface states without running ML/DFT calculations",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 16: Sample electrochemical surface states and build a CHE surface Pourbaix map."""
    _init(config, verbose)
    output = run_surface_pourbaix_from_toml(config, dry_run=dry_run)
    if output is None:
        typer.echo("Surface-Pourbaix stage disabled; set [surface_pourbaix].enabled=true")
        return
    typer.echo(f"\nWrote surface-Pourbaix output: {output}")


@app.command("leaching")
def leaching_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview exact surface dopant-removal sites without running the calculator",
    ),
    stop_after_site: str = typer.Option(
        "",
        "--stop-after-site",
        help=(
            "Recovery mode: stop normally after one exact site and write partial "
            "summary outputs. Accepts e.g. 'In_site_0078' or "
            "'<safe-surface-id>/In_site_0078'. Completed checkpoints are reused."
        ),
    ),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Step 17: Analyze thermodynamic dopant leaching from electrochemically stable surfaces."""
    _init(config, verbose)
    output = run_leaching_from_toml(
        config,
        dry_run=dry_run,
        stop_after_site=stop_after_site,
    )
    if output is None:
        typer.echo("Leaching stage disabled; set [leaching].enabled=true")
        return
    typer.echo(f"\nWrote leaching results: {output}")


@app.command("run-all")
def run_all_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    start: str = typer.Option(
        "refs",
        "--from",
        help=(
            "Start step key (refs, corrections, generate, scan, relax, filter, "
            "bandgap, formation, collect, alloy-hull, phase-diagram, vacancies, site-preference, oxidation, conductivity, surface, surface-segregation, surface-pourbaix, leaching)"
        ),
    ),
    stop: str = typer.Option("phase-diagram", "--until", help="Stop step key (inclusive)"),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Comma-separated list of step keys to run (subset). Example: refs,generate,scan",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print planned steps without running"),
    filter_only: Optional[str] = typer.Option(None, "--filter-only", help="Filter step: run only one folder name (e.g. Sb5_Zr5)"),
    force: bool = typer.Option(False, "--force", help="Filter step: rerun even if outputs exist"),
    window_meV: Optional[float] = typer.Option(None, "--window-mev", help="Filter step: override window filter (forces mode=window)"),
    topn: Optional[int] = typer.Option(None, "--topn", help="Filter step: override top-N filter (forces mode=topn)"),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """
    Run the full pipeline in order, with optional step selection.

    Step keys:
      refs -> corrections -> generate -> scan -> relax -> filter -> bandgap
      -> formation -> collect -> alloy-hull -> phase-diagram -> vacancies
      -> site-preference -> oxidation -> conductivity -> surface -> surface-segregation -> surface-pourbaix -> leaching
    """
    _init(config, verbose)

    steps = [
        ("refs", "00 refs-build", lambda: run_refs_build_from_toml(config)),
        (
            "corrections",
            "00b corrections-fit (optional)",
            lambda: run_corrections_fit_from_toml(config),
        ),
        ("generate", "01 generate", lambda: run_generate_from_toml(config)),
        ("scan", "02 scan", lambda: run_scan_from_toml(config)),
        ("relax", "03 relax", lambda: run_relax_from_toml(config)),
        ("filter", "04 filter", lambda: run_filtering_from_toml(
            config, only=filter_only, force=force, window_meV=window_meV, topn=topn
        )),
        ("bandgap", "05 bandgap", lambda: run_bandgap_from_toml(config)),
        ("formation", "06 formation", lambda: run_formation_from_toml(config)),
        ("collect", "07 collect", lambda: run_collect_from_toml(config)),
        ("alloy-hull", "08 alloy-hull", lambda: run_alloy_hull_from_toml(config)),
        ("phase-diagram", "09 phase-diagram", lambda: run_phase_diagram_from_toml(config)),
        ("vacancies", "10 vacancies", lambda: run_vacancies_from_toml(config)),
        ("site-preference", "11 site-preference", lambda: run_site_preference_from_toml(config)),
        ("oxidation", "12 oxidation", lambda: run_oxidation_from_toml(config)),
        ("conductivity", "13 conductivity", lambda: run_conductivity_from_toml(config)),
        ("surface", "14 surface scan/refine", lambda: run_surface_workflow_from_toml(config)),
        ("surface-segregation", "15 surface segregation MC", lambda: run_surface_segregation_from_toml(config)),
        ("surface-pourbaix", "16 electrochemical surface states / Pourbaix", lambda: run_surface_pourbaix_from_toml(config)),
        ("leaching", "17 dopant leaching", lambda: run_leaching_from_toml(config)),
    ]

    key_to_idx = {k: i for i, (k, _, _) in enumerate(steps)}
    valid_keys = list(key_to_idx.keys())

    def _parse_key(name: str, opt: str) -> int:
        name = (name or "").strip().lower()
        if name not in key_to_idx:
            raise typer.BadParameter(f"{opt}: unknown step '{name}'. Valid: {valid_keys}")
        return key_to_idx[name]

    i_start = _parse_key(start, "--from")
    i_stop = _parse_key(stop, "--until")
    if i_start > i_stop:
        raise typer.BadParameter("Require --from to be <= --until in pipeline order.")

    selected_indices = list(range(i_start, i_stop + 1))

    if only:
        only_keys = [x.strip().lower() for x in only.split(",") if x.strip()]
        unknown = [k for k in only_keys if k not in key_to_idx]
        if unknown:
            raise typer.BadParameter(f"--only: unknown step(s) {unknown}. Valid: {valid_keys}")
        selected_indices = [i for i, step in enumerate(steps) if step[0] in set(only_keys)]

    typer.echo("\nPlanned steps:")
    for i in selected_indices:
        k, title, _ = steps[i]
        typer.echo(f"  - {k:11s} {title}")

    if dry_run:
        typer.echo("\n(dry-run) Nothing executed.")
        return

    for i in selected_indices:
        k, title, fn = steps[i]
        typer.echo(f"\n=== {title} ({k}) ===")
        res = fn()

        if k in {"collect", "alloy-hull", "phase-diagram", "vacancies", "site-preference", "oxidation", "surface", "surface-segregation", "surface-pourbaix", "leaching"} and isinstance(res, Path):
            typer.echo(f"\nWrote output: {res}")


@app.command("sequential-run")
def sequential_run_cmd(
    config: Path = typer.Option(Path("input.toml"), "-c", "--config", exists=True),
    verbose: bool = typer.Option(False, "--verbose", help="More detailed logs"),
) -> None:
    """Run gradual sequential doping workflow."""
    _init(config, verbose)
    out_path = run_sequential_from_toml(config)
    typer.echo(f"\nSequential workflow finished. Output directory: {out_path}")


@app.command("mlip-benchmark")
def mlip_benchmark_cmd(
    config: Path = typer.Option(Path("benchmark.toml"), "-c", "--config", exists=True),
    probe: bool = typer.Option(False, "--probe", help="Test calculator environments without evaluating structures."),
    prepare_only: bool = typer.Option(False, "--prepare-only", help="Print and save the exact dataset without starting calculators."),
    require_energy_metric: list[str] = typer.Option([], "--require-energy-metric", help="Refuse to run if this selected metric is missing."),
    atomization: bool = typer.Option(False, "--atomization", help="Explicitly enable automatic isolated-atom benchmarking regardless of saved GUI selection."),
) -> None:
    """Compare MLIP accuracy and speed using isolated calculator environments."""
    from dopingflow.mlip_benchmark import run_benchmark, load_config
    import json
    snapshot = None
    if atomization:
        snapshot = load_config(config)
        energy = snapshot.setdefault("energy_metrics", {})
        energy["enabled"] = list(dict.fromkeys([*energy.get("enabled", []), "atomization"]))
        energy["atomic_reference_mode"] = "automatic"
        energy.setdefault("atomic_box_A", 20.0)
        require_energy_metric = list(dict.fromkeys([*require_energy_metric, "atomization"]))
    if prepare_only:
        from dopingflow.mlip_benchmark import prepare_benchmark
        _, _, _, _, plan = prepare_benchmark(config, config_snapshot=snapshot, required_metrics=require_energy_metric)
        typer.echo(json.dumps(plan, indent=2))
        return
    output = run_benchmark(config, probe=probe, config_snapshot=snapshot, required_metrics=require_energy_metric)
    status = json.loads((output / ("probe_status.json" if probe else "status.json")).read_text())
    typer.echo(f"Benchmark output: {output}")
    for row in status:
        typer.echo(f"{row['name']} / {row['device']}: exit={row['returncode']}  {row.get('error', '')}  {row['log']}")
    if any(row["returncode"] != 0 or row.get("incomplete", False) for row in status):
        raise typer.Exit(1)
    if not probe:
        rows = json.loads((output / "summary.json").read_text())
        if any(not row["complete"] for row in rows):
            typer.echo("Incomplete DFT or ML coverage; review summary and worker logs.", err=True)
            raise typer.Exit(1)
