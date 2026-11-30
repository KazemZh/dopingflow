"""Coordination-corrected enthalpy features for ordered, ordinary oxides."""

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.core import Composition, Element, Structure

METHOD = "friedrich_cce_backend_calibrated"
SHELL_WIDTH = 0.5  # Angstrom, Friedrich et al., Eq. 8
FEATURE_SIGNATURE = {"cce_shell_width_A": SHELL_WIDTH, "cce_feature_version": 1}


def bond_term(state: str) -> str:
    """Convert a nominal cation state such as Sn4+ to its model term."""
    match = re.fullmatch(r"([A-Z][a-z]?)([1-9][0-9]*)\+", str(state).strip())
    if not match or not Element.is_valid_symbol(match[1]) or match[1] == "O":
        raise ValueError(f"Invalid CCE cation state {state!r}; use e.g. Sn4+")
    return f"bond:{match[0]}"


def _site_states(structure: Structure, terms: Sequence[str]) -> list[float]:
    decorated = [getattr(site.specie, "oxi_state", None) for site in structure]
    if all(state is not None for state in decorated):
        return decorated
    if any(state is not None for state in decorated):
        raise ValueError("CCE requires oxidation states on all sites or none")
    amounts = structure.composition.get_el_amt_dict()
    if len(amounts) == 2:
        cation = next(el for el in amounts if el != "O")
        nominal = 2 * amounts["O"] / amounts[cation]
        # An integer mean can conceal charge disproportionation, e.g. Sb(III,V).
        possible = [int(term[5 + len(cation):-1]) for term in terms
                    if re.fullmatch(rf"bond:{cation}[0-9]+\+", term)]
        mixed_possible = possible and min(possible) < nominal < max(possible)
        if nominal.is_integer() and not mixed_possible:
            return [-2 if site.specie.symbol == "O" else nominal for site in structure]
    try:
        return BVAnalyzer().get_valences(structure)
    except ValueError as exc:
        raise ValueError("CCE could not assign site oxidation states by bond valence. "
                         "Check the structure and its formal site valences.") from exc


def bond_features(
    structure: Structure | None, composition: Composition, terms: Sequence[str]
) -> tuple[tuple[float, ...], tuple[str, ...], str]:
    """Count periodic oxygen images once from each cation, scaled to composition."""
    if structure is None or not structure.is_ordered:
        raise ValueError("CCE requires a relaxed, ordered oxide structure")
    symbols = np.array([site.specie.symbol for site in structure])
    states = _site_states(structure, terms)
    # Use a shared periodic neighbor list. Expand only for unusually long bonds.
    radius = 4.0
    centers = np.flatnonzero(symbols != "O")
    while True:
        origin, target, _, distance = structure.get_neighbor_list(radius)
        oxygen = symbols[target] == "O"
        origin, distance = origin[oxygen], distance[oxygen]
        nearest = np.full(len(structure), np.inf)
        np.minimum.at(nearest, origin, distance)
        if np.all(nearest[centers] + SHELL_WIDTH < radius):
            break
        radius *= 2
    selected = distance <= nearest[origin] + SHELL_WIDTH + 1e-8
    coordination = np.bincount(origin[selected], minlength=len(structure))
    counts = Counter()
    for index, (symbol, state) in enumerate(zip(symbols, states, strict=True)):
        if symbol == "O":
            if state != -2:
                raise ValueError("CCE calibration requires ordinary oxide O(2-)")
            continue
        if state <= 0 or not float(state).is_integer():
            raise ValueError(f"Unsupported CCE oxidation state at site {index}: {state}")
        term = bond_term(f"{symbol}{int(state)}+")
        if term not in terms:
            raise ValueError(f"Missing CCE calibration for {term} at site {index}")
        counts[term] += int(coordination[index])
    scale = composition.num_atoms / len(structure)
    return tuple(counts[t] * scale for t in terms), tuple(t for t in terms if counts[t]), "oxide"
