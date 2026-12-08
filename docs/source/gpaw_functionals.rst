GPAW exchange-correlation functionals
=====================================

All native GPAW calculation stages use the shared XC selector: MLIP
Benchmarking, Oxidation States (DFT automatic and electronic), Electronic
Conductivity, and Surface Pourbaix optional DFT refinement. PBE remains the
default. Select a named functional in the GUI or set ``xc`` in TOML. The
selector has common LDA, GGA, meta-GGA, hybrid and nonlocal functional names,
plus a custom GPAW/Libxc entry. The available implementation depends on the
actual GPAW, Libxc, PAW setups and calculation mode in the mapped environment.

.. list-table::
   :header-rows: 1

   * - Functional
     - TOML xc value
   * - PBE
     - ``"PBE"``
   * - LDA
     - ``"LDA"``
   * - PBEsol, RPBE, revPBE, PW91, BLYP
     - Corresponding GPAW name
   * - SCAN
     - ``"MGGA_X_SCAN+MGGA_C_SCAN"``
   * - r²SCAN
     - ``"MGGA_X_R2SCAN+MGGA_C_R2SCAN"``
   * - TPSS, M06-L
     - Corresponding GPAW name
   * - HSE06, PBE0, B3LYP
     - Corresponding GPAW name (PW backend set explicitly for PBE0/B3LYP)
   * - vdW-DF, vdW-DF2, BEEF-vdW
     - Corresponding GPAW name

Short aliases ``"SCAN"``, ``"r2SCAN"`` and ``"r²SCAN"`` resolve to
the explicit Libxc identifiers. A custom functional can be a string or an
advanced XC dictionary with a ``name`` field. The GUI accepts a JSON
dictionary under Custom. For example, ``xc = {name = "PBE", stencil = 2}``.
The selector is not a guarantee of runtime compatibility.

MLIP benchmarking
-----------------

.. code-block:: toml

   [mlip_benchmark.dft]
   mode = "run"
   backend = "gpaw"
   environment = "dft"
   xc = "r2SCAN"
   cutoff = 600
   kpts = [4, 4, 4]
   smearing = 0.05

These numerical values are illustrative; converge the reference calculation.
Use the mapped GPAW environment and Test environments before production.
The current benchmark uses one DFT reference functional per run. In
``import`` mode, the choice does not modify existing DFT labels.
In ``hybrid`` mode, missing labels are calculated with the selected XC;
the user must ensure all imported labels have matching settings. The code
cannot infer or convert imported functionals. ``run`` ignores imported
labels and calculates all references with the selected functional.

Changing the effective XC separates DFT cache keys; previous calculations
with the same geometry, electronic settings and valid cache can be reused.
PBE remains backward compatible with existing PBE cache identities. Use
different output directories to retain separate complete reports for PBE and
r²SCAN (including summary and plots); this also separates worker caches.

Other DFT stages
----------------

Use the same ``xc`` setting in ``[oxidation.dft_auto]``,
``[oxidation.dft_electronic]``, ``[conductivity.dft]`` or
``[surface_pourbaix.dft]``. Oxidation, transport and surface refinement
reuse only compatible verified GPAW single points, including the XC setting.
Surface-state energies and gas references must use the same DFT functional.
For reference calibration and transport, use consistent settings.

Scientific and runtime limitations
----------------------------------

Match the MLIP training reference method, including PAW datasets, Hubbard U
and dispersion choices, rather than assuming matching XC names alone reproduce
training energies. Selecting PBE does not automatically add Hubbard U.
Meta-GGA calculations require suitable Libxc support: for older Libxc
versions Fermi-hole curvature must be disabled at build time; GPAW describes
this requirement in its documentation. Hybrid calculations can be much more
expensive, require appropriate PAW setup data, and not every functional/mode
combination supports forces, stress, DOS or transport properties. Selecting
a functional does not add unsupported GPAW capabilities. Test a representative
structure and required properties in the actual environment; failures remain
visible rather than falling back to PBE.

Upstream references:
`GPAW basic settings <https://gpaw.readthedocs.io/documentation/basic.html>`_,
`Libxc and meta-GGA requirements <https://gpaw.readthedocs.io/documentation/xc/functionals.html>`_,
`plane-wave hybrids <https://gpaw.readthedocs.io/documentation/xc/exx.html>`_.
