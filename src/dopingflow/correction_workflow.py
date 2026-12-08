"""Public correction-fit entry point with compatibility checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

# Import for side effects before the calibration expansion module is used:
# - recognize safe Kingsbury crystal-system abbreviations;
# - preserve phase structures across backend changes while invalidating stale
#   backend-specific energies and hulls;
# - keep unconverged relaxations out of ranking/filter/formation paths.
from dopingflow import phase_alias_extensions as _phase_alias_extensions  # noqa: F401
from dopingflow import calibration_backend_invalidation as _calibration_backend_invalidation  # noqa: F401
from dopingflow import workflow_convergence_guards as _workflow_convergence_guards  # noqa: F401
from dopingflow.correction_calibration_extensions import (
    run_corrections_fit as _run_corrections_fit,
)
from dopingflow.oxygen_thermodynamics import parse_oxygen_thermodynamics_config

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


def run_corrections_fit(
    raw_cfg: Mapping[str, Any],
    root: Path,
    *,
    config_path: Path | None = None,
) -> Path | None:
    # This rejects a non-zero empirical O-reference correction when the fitted
    # correction model is enabled, while still allowing a physical delta_mu_O.
    parse_oxygen_thermodynamics_config(raw_cfg)
    output = _run_corrections_fit(
        raw_cfg,
        root,
        config_path=config_path,
    )
    if output is not None:
        from dopingflow.correction_batch import archive_fitted_models

        archive_fitted_models(root, output)
    return output


def run_corrections_fit_from_toml(config_path: Path) -> Path | None:
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return run_corrections_fit(
        raw,
        config_path.resolve().parent,
        config_path=config_path,
    )
