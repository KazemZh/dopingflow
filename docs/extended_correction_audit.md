# Joint oxide-correction transfer audit (research only)

This additive module does not write or activate a DopingFlow correction model,
change M0/M1/CCE, touch the GUI or recalculate relaxed energies. It is an
exploratory test for the audited SnO2 dataset, not a production correction option.
Run it from the existing calibration refit project in the same environment
used to generate the audited energies:

```bash
python -m dopingflow.extended_correction_audit \
    --config input_M1_curated_v2.toml \
    --calibration M1_Sb_In_batch_audit \
    --cerates Ce_Sb_transfer_audit_v3 \
    --out M2_M3_calibration_audit
```

The output directory must not exist. The cerate cache and all prior CSVs, model
reports, configuration, reference energies and checkpoint are required; no
Materials Project credential or MACE relaxation is used. It checks all four
archived M0/M1 selections and RMSEs, the config/reference/checkpoint hashes, the
current relaxation signature, the v3 input hashes and the two cerate cache
source and relaxed hashes/phase identities/sample-hull thresholds. Archived
energy provenance is inherited from the preceding batch audits; the module
checks and hashes the actual relaxed structures but does not independently
reproduce every energy or reverify every historical cache. The original
primary rows are kept separate from the conditional expanded set (including
BaCeO3 and SrCeO3). Missing or changed required inputs fail closed.

## Model definitions

The target is (experimental 298 K formation enthalpy minus archived calculated
formation energy), divided by the reduced-formula atom count. For each fold:
fit an unweighted per-atom least-squares oxygen baseline on the training rows
only (M0). For M1/M2/M3, freeze that training-only coefficient and fit the
remaining residual jointly over all target and auxiliary cations:

* M1: cation counts per atom.
* M2: formal oxidation-state-resolved cation counts per atom.
* M3: formal oxidation-state-resolved cation–oxygen bond counts per atom,
  calculated by DopingFlow's existing CCE nearest-shell rule (minimum
  oxygen distance + 0.5 Angstrom). M3 is **CCE-inspired**, not the original
  published CCE parameterization or the production CCE model.

These are deliberately labeled diagnostic models. Unlike the official
uncertainty-weighted selector, the test uses unweighted per-atom loss, avoiding
treating differently defined experimental bounds as comparable independent
one-sigma errors. All three residual models use the same fixed ridge penalty
0.01 on training RMS-scaled features; this controls collinearity and makes the
state/oxygen gauge explicit, but the result is regularization-dependent.
A term must appear in at least two training formulas. An unsupported test
feature gets zero residual contribution (M0 fallback for that term) and is
flagged. Do not interpret that zero as a calibrated correction. This is not a
replacement for the official three-ratio coverage or one-SE selection gates.

Site valences are nominal stoichiometric hypotheses: known phase-specific
alpha-Sb2O4 uses the previously verified 4-/6-coordinate Sb(III/V) rule;
uniquely charge-balanced nominal states use explicit plausible states, and
ambiguous compositions require pymatgen bond-valence assignment. All sites
must have integral allowed states with total charge zero and O(II-). The
nominal assignments are not measured oxidation states, especially for doped
or oxygen-deficient SnO2. Disordered, nonordinary-oxide or ambiguous features
are withheld from the identical four-model comparison. The archived full-row
M0/M1 results remain available. No unsupported states may be used for a
production model without a further applicability/transferability check.

## Results and limitations

- `SUMMARY.json`: reproduction results, included rows, exclusions, provenance.
- `input_inventory.csv`: exact relaxed paths, hashes, source, assignment and features.
- `feature_exclusions.csv`: explicit reasons for common-domain exclusions.
- `heldout_predictions.csv` / `folds.csv`: matched formula leave-one-out and
  source-block heldouts, including excluded groups/anchors and missing terms.
- `rmse_meV_atom.csv`: RMSE, MAE, signed bias, and support counts overall and
  for Ce, In, Mn, Nb, Ru, Sb, Sn, Ta, Ti. Report both the all-row fallback
  comparison and the intersection where all models have supported terms.
- `source_group_rmse.csv` / `paired_source_comparison.csv`: source-block
  results, equal-block RMSE and descriptive paired loss differences vs M0.
  Block standard error is descriptive only, not a significance claim.
- `reaction_validation.csv`: balanced derived oxide-formation reactions;
  all solid participants and known shared source blocks are withheld from
  fitting. Oxygen is balanced by elemental O2 (zero formation enthalpy).
  Values are per reduced product formula; errors per product atom. These are
  **not** independent experimental reaction heats.
- `diagnostic_parameters.json`: full-data coefficients/support counts only;
  not a valid correction_parameters.json and never loaded by production code.

Known source-block relationships are explicit in the module; unknown shared
thermochemical covariance remains a limitation. Ordinary formula LOO is
optimistic with correlated literature rows. Check both source-block scores
and support; no threshold is relaxed and no winner is automatically selected.
A candidate with lower overall RMSE but worse Sb/In transfer or missing
relevant oxidation states is not thereby scientifically validated. Any model
chosen for the actual study must additionally be tested on held-out reaction
energies and representative doped/defective SnO2, with site assignments and
uncertainties verified. No thermodynamic figure should use these diagnostic
coefficients until that decision is made.

Unit tests:
```bash
python -m unittest discover -s tests -p test_extended_correction_audit.py -v
```
