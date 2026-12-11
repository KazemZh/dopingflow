"""Independent-site thermodynamic approximations for oxide isotherms.

No experimental pressure fitting. Energies are total energies for a fixed
cation inventory. The end-member model assumes a single common lattice and
linear enthalpy; its intermediate compositions are not calculated structures.
"""
from __future__ import annotations

import math

ENTROPY_MODELS = ("none", "oxygen", "oxygen_cation")
ENTROPY_REFERENCES = ("absolute_ideal", "end_member_normalized")


def redox_capacity(cations, entropy, redox_cation="", charge_change=1):
    """Return redox-site count and electrons accepted per site."""
    if entropy not in ENTROPY_MODELS:
        raise ValueError("Unknown configurational entropy model")
    if entropy != "oxygen_cation":
        return 0, 1
    n = dict(cations).get(redox_cation, 0)
    z = float(charge_change)
    if n <= 0 or not math.isfinite(z) or z <= 0 or not z.is_integer():
        raise ValueError("Select an existing redox cation and positive integer valence change")
    return n, int(z)


def _mix(y):
    if not 0 <= y <= 1:
        raise ValueError("Site fraction outside [0,1]")
    return 0.0 if y in (0,1) else -y*math.log(y)-(1-y)*math.log1p(-y)


def entropy_over_kb(v, n_sites, entropy, n_redox=0, z=1):
    """Extensive ideal mixing entropy divided by k_B."""
    if not 0 <= v <= n_sites or n_sites <= 0:
        raise ValueError("Vacancy count outside oxygen-site capacity")
    if entropy == "none":
        return 0.
    value = n_sites * _mix(v/n_sites)
    if entropy == "oxygen_cation":
        if n_redox <= 0 or z <= 0:
            raise ValueError("Missing redox capacity")
        value += n_redox * _mix(2*v/(z*n_redox))
    return value


def reference_entropy_slope(n_parent, n_min, entropy, n_redox=0, z=1,
                            entropy_reference="absolute_ideal"):
    """Linear endpoint entropy baseline, k_B per removed O (Eq. 23, L0=L1=0)."""
    if entropy_reference not in ENTROPY_REFERENCES:
        raise ValueError("Unknown entropy reference convention")
    if entropy_reference == "absolute_ideal":
        return 0.
    validate_capacity(n_parent,n_min,entropy,n_redox,z)
    vmax=n_parent-n_min
    return entropy_over_kb(vmax,n_parent,entropy,n_redox,z)/vmax


def end_member_entropy_over_kb(v,n_parent,n_min,entropy,n_redox=0,z=1,
                               entropy_reference="absolute_ideal"):
    return (entropy_over_kb(v,n_parent,entropy,n_redox,z)
            - v*reference_entropy_slope(n_parent,n_min,entropy,n_redox,z,entropy_reference))


def validate_capacity(n_parent, n_min, entropy, n_redox, z):
    if n_parent <= 0 or not 0 <= n_min < n_parent:
        raise ValueError("Require two oxygen contents within one occupied-site lattice")
    if entropy == "oxygen_cation" and (n_redox <= 0 or z <= 0 or 2*(n_parent-n_min) > n_redox*z):
        raise ValueError("Vacancy range exceeds the chosen cation-valence redox capacity")


def _log_odds(y):
    if y <= 0:
        return -math.inf
    if y >= 1:
        return math.inf
    return math.log(y)-math.log1p(-y)


def end_member_derivative(v, n_parent, enthalpy_slope, kbt, entropy, n_redox=0, z=1,
                          *, n_min=None, entropy_reference="absolute_ideal"):
    """dG_solid/dN_v; kbt in eV, slope in eV per removed oxygen."""
    if entropy_reference != "absolute_ideal" and n_min is None:
        raise ValueError("Endpoint-normalized entropy requires the reduced oxygen count")
    d = enthalpy_slope + kbt*reference_entropy_slope(n_parent,n_min,entropy,n_redox,z,entropy_reference)
    if entropy != "none":
        d += kbt * _log_odds(v/n_parent)
        if entropy == "oxygen_cation":
            d += kbt*(2/z)*_log_odds(2*v/(z*n_redox))
    return d


def end_member_vacancies(mu, n_parent, n_min, enthalpy_slope, kbt, entropy, n_redox=0, z=1,
                         entropy_reference="absolute_ideal"):
    """Minimize the convex ideal free energy on the sampled composition interval.

    G(v)-G(0) = v*slope - kBT*S(v)/kB; Omega = G(v)+v*mu.
    At a linear zero-entropy tie, report the midpoint as a coexistence convention.
    """
    validate_capacity(n_parent,n_min,entropy,n_redox,z)
    vmax = n_parent-n_min
    # Absorb the linear reference derivative once for bisection.
    enthalpy_slope += kbt*reference_entropy_slope(n_parent,n_min,entropy,n_redox,z,entropy_reference)
    if entropy == "none":
        d = enthalpy_slope+mu
        return 0. if d > 1e-12 else float(vmax) if d < -1e-12 else vmax/2
    if end_member_derivative(vmax,n_parent,enthalpy_slope,kbt,entropy,n_redox,z)+mu <= 0:
        return float(vmax)
    lo, hi = 0., float(vmax)
    for _ in range(75):
        v = (lo+hi)/2
        if end_member_derivative(v,n_parent,enthalpy_slope,kbt,entropy,n_redox,z)+mu > 0:
            hi = v
        else:
            lo = v
    return (lo+hi)/2


def sampled_log_multiplicity(v, n_parent, entropy, n_redox=0, z=1):
    """Approximate each sampled minimum by independent-site combinatorial weights.

    This is not exact enumeration; all arrangements are assigned the sampled
    minimum energy. Use log-gamma to avoid overflowing large binomial counts.
    """
    def logcomb(n,k):
        if not 0 <= k <= n:
            raise ValueError("Invalid site population")
        return math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    if entropy == "none":
        return 0.
    value = logcomb(n_parent,v)
    if entropy == "oxygen_cation":
        if (2*v) % z:
            raise ValueError("Sampled cation populations are not integers for this valence change")
        value += logcomb(n_redox,2*v//z)
    return value


def hull_diagnostics(minima,n_parent,n_cations,kbt,entropy,n_redox=0,z=1,continuous=False,
                     entropy_reference="absolute_ideal"):
    """Static and finite-T free energies relative to endpoint tie lines, eV/cation."""
    ordered = sorted(minima)
    baseline = minima[n_parent][0]
    def f(n):
        v = n_parent-n
        e = minima[n][0]-baseline
        s = (end_member_entropy_over_kb(v,n_parent,ordered[0],entropy,n_redox,z,entropy_reference) if continuous else
             sampled_log_multiplicity(v,n_parent,entropy,n_redox,z))
        return e, e-kbt*s
    vals = [(n,*f(n)) for n in ordered]
    n0,e0,g0=vals[0]
    n1,e1,g1=vals[-1]
    result=[]
    hull=[]
    for n,e,g in vals:
        while len(hull)>=2:
            a,b=hull[-2],hull[-1]
            if (b[2]-a[2])*(n-b[0]) < (g-b[2])*(b[0]-a[0])-1e-10:
                break
            hull.pop()
        hull.append((n,e,g))
    vertices={h[0] for h in hull}
    for n,e,g in vals:
        w=(n-n0)/(n1-n0)
        result.append(dict(n_oxygen=n,x=n/n_cations,structure_id=minima[n][1],
            relative_enthalpy_eV_per_cation=e/n_cations,
            relative_free_energy_eV_per_cation=g/n_cations,
            enthalpy_above_endpoint_line_eV_per_cation=(e-(e0+w*(e1-e0)))/n_cations,
            free_energy_above_endpoint_line_eV_per_cation=(g-(g0+w*(g1-g0)))/n_cations,
            sampled_free_energy_hull_vertex=n in vertices))
    return result
