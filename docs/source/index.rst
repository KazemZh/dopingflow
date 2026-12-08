.. image:: _static/logo.png
   :align: center
   :width: 600px


dopingflow
==========


ML-Driven High-Throughput Doping Workflow for Oxide Materials
--------------------------------------------------------------

The workflow integrates:

- Structure generation and symmetry-aware enumeration
- ML-based screening and relaxation using configurable backends (M3GNet, UMA, MACE, GRACE, DPA4, DPA4C)
- Sequential gradual doping with stepwise relaxation and energy recomputation
- Formation energy calculations using configurable thermodynamic reference schemes
- Optional backend-specific formation-energy corrections fitted to experimental data
- Restricted one-dimensional alloy convex hulls and full multicomponent phase diagrams
- Oxygen-vacancy screening, thermodynamics, optional fitted vacancy-energy corrections, vacancy-resolved closed-system energy-above-hull analysis, and staged GRACE-to-MACE Monte Carlo search/finalization
- Configurable oxidation-state analysis using structural, ML, DFT, and combined strategies on matched vacancy-free and oxygen-vacancy structures
- Natural surface screening/refinement and finite-temperature MLFF surface-segregation Monte Carlo
- Electrochemical surface-state screening and CHE surface Pourbaix diagrams before dopant leaching
- Bandgap prediction using ALIGNN
- Automated database collection
- Fully reproducible, stage-isolated execution

All stages are controlled through a single ``input.toml`` file.

The workflow is modular: each stage can be executed independently or combined
into a full pipeline using the ``run-all`` command. Large Monte Carlo vacancy
studies may instead use the dedicated staged search/finalize commands so the
search and final calculators can live in separate environments.


User Guide
==========

.. toctree::
   :maxdepth: 2

   workflow_overview
   installation_and_usage
   dpa_backends
   gpaw_functionals
   required_inputs
   input_file
   input_file_phase_diagram
   input_file_vacancy_correction
   input_file_vacancy_mc


Workflow Stages
===============

The workflow is organized into modular stages.
Each stage can be executed independently and uses its own configuration block.

.. toctree::
   :maxdepth: 1

   methods/references
   methods/oxygen_thermodynamics
   methods/oxygen_calibration
   methods/generation
   methods/sequential
   methods/scanning
   methods/relaxation
   methods/filtering
   methods/bandgap
   methods/energy_corrections
   methods/standalone_energy_corrections
   methods/formation_energy
   methods/database
   methods/alloy_hull
   methods/phase_diagram
   methods/vacancy_energy_above_hull
   methods/vacancy_energy_correction
   methods/vacancies
   methods/oxidation_states
   methods/conductivity
   methods/surfaces
   methods/surface_segregation
   methods/surface_pourbaix
   methods/leaching


Examples
========

.. toctree::
   :maxdepth: 1

   examples/explicit_single
   examples/explicit_single_oxides
   examples/multi_reference_oxide
   examples/explicit_batch
   examples/enumerate_screening
   examples/smoke_test
   examples/sequential_workflow
   examples/vacancies


API Reference
=============

.. toctree::
   :maxdepth: 1

   api/modules

===== END =====