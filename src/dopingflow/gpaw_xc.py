"""Shared GPAW XC names, aliases and UI, without importing GPAW at discovery time.

Actual Libxc, PAW setup and mode compatibility are checked by GPAW at runtime.
"""
from collections.abc import Mapping

XC_CHOICES = {
    "PBE": "PBE (GGA)",
    "LDA": "LDA",
    "PBEsol": "PBEsol (GGA)",
    "RPBE": "RPBE (GGA)",
    "revPBE": "revPBE (GGA)",
    "PW91": "PW91 (GGA)",
    "BLYP": "BLYP (GGA)",
    "MGGA_X_SCAN+MGGA_C_SCAN": "SCAN (meta-GGA)",
    "MGGA_X_R2SCAN+MGGA_C_R2SCAN": "r²SCAN (meta-GGA)",
    "TPSS": "TPSS (meta-GGA)",
    "M06-L": "M06-L (meta-GGA)",
    "HSE06": "HSE06 (hybrid)",
    "PBE0": "PBE0 (hybrid)",
    "B3LYP": "B3LYP (hybrid)",
    "vdW-DF": "vdW-DF (nonlocal)",
    "vdW-DF2": "vdW-DF2 (nonlocal)",
    "BEEF-vdW": "BEEF-vdW",
}
_ALIASES = {name.casefold(): name for name in XC_CHOICES}
_ALIASES.update({"r2scan": "MGGA_X_R2SCAN+MGGA_C_R2SCAN",
                 "r²scan": "MGGA_X_R2SCAN+MGGA_C_R2SCAN",
                 "r^2scan": "MGGA_X_R2SCAN+MGGA_C_R2SCAN",
                 "scan": "MGGA_X_SCAN+MGGA_C_SCAN",
                 "pbesol": "PBEsol", "gga_x_pbe_sol+gga_c_pbe_sol": "PBEsol"})
CUSTOM = "(Custom GPAW / Libxc functional)"


def normalize_xc(value="PBE"):
    """Canonicalize familiar aliases; preserve custom GPAW/Libxc names and maps."""
    if isinstance(value, Mapping):
        result = dict(value)
        if not isinstance(result.get("name"), str) or not result["name"].strip():
            raise ValueError("GPAW XC dictionary must contain a nonempty name.")
        result["name"] = normalize_xc(result["name"])
        return result
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Choose a nonempty GPAW XC functional.")
    name = value.strip()
    return _ALIASES.get(name.casefold(), name)


def gpaw_xc_argument(value="PBE"):
    """PW hybrid functionals needing explicit backend use GPAW's dict API."""
    xc = normalize_xc(value)
    if isinstance(xc, dict):
        if xc["name"] in ("PBE0", "B3LYP", "EXX"):
            xc.setdefault("backend", "pw")
        return xc
    if xc in ("PBE0", "B3LYP", "EXX"):
        return {"name": xc, "backend": "pw"}
    return xc


def xc_input(column, value="PBE", *, key, label="XC functional"):
    """Render a shared selector, preserving custom strings and advanced maps."""
    current = normalize_xc(value)
    options = list(XC_CHOICES) + [CUSTOM]
    selected = current if isinstance(current, str) and current in XC_CHOICES else CUSTOM
    choice = column.selectbox(label, options, index=options.index(selected),
                              format_func=lambda name: XC_CHOICES.get(name, name),
                              key=key+":choice",
                              help="Select the exchange-correlation functional for GPAW. Availability depends on the DFT environment, Libxc, PAW datasets and mode.")
    if choice == CUSTOM:
        # Keep advanced existing dict options rather than silently dropping them.
        import json
        initial = json.dumps(current) if isinstance(current, dict) else (current if selected == CUSTOM else "")
        raw = column.text_input("Custom XC name or JSON dictionary", value=initial,
                                key=key+":custom",
                                help="Use a GPAW name or Libxc exchange+correlation identifier; advanced users can supply a JSON XC dictionary.")
        if not raw.strip():
            column.warning("Enter a custom XC functional before saving or running.")
            import streamlit as st
            st.stop()
        if raw.lstrip().startswith("{"):
            try:
                return normalize_xc(json.loads(raw))
            except (ValueError, TypeError) as exc:
                column.error(str(exc))
                import streamlit as st
                st.stop()
        return normalize_xc(raw)
    if choice.startswith("MGGA_") or choice in ("TPSS", "M06-L"):
        column.caption("Requires compatible Libxc; verify meta-GGA convergence in the DFT environment.")
    elif choice in ("HSE06", "PBE0", "B3LYP"):
        column.caption("Hybrid: requires suitable PAW setups; more expensive. Verify requested properties are implemented.")
    return choice
