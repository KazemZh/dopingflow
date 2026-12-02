DPA4 and DPA4C backends
=======================

DPA4 and DPA4C use the DeePMD-kit ASE calculator for energy, forces and stress. DPA4 is accuracy-oriented; DPA4C is throughput-oriented. Install either extra in a dedicated environment::

   conda create -n dopingflow-dpa python=3.11 pip -y
   conda activate dopingflow-dpa
   python -m pip install -U pip
   python -m pip install -e ".[dpa4,gui]"

The ``dpa4c`` extra installs the same dependencies (DeePMD-kit 3.2+ and PyTorch). Follow the upstream hardware-specific installation instructions.

Checkpoint and head selection
-----------------------------

Download a trained energy model from `DPA4-OMat24 <https://huggingface.co/deepmodelingcommunity/DPA4-OMat24>`_ or `DPA4C-OMat <https://huggingface.co/deepmodelingcommunity/DPA4C-OMat>`_, or use a custom energy checkpoint. Architecture presets are not weights.

.. code-block:: toml

   [scan]
   backend = "dpa4"
   model = "/absolute/path/to/DPA4-materials.pt"
   task = ""
   device = "cpu"
   gpu_id = 0

Use ``backend = "dpa4c"`` with a matching DPA4C checkpoint. The checkpoint defines the architecture. Both accept local .pt checkpoints or compatible .pt2 exports. For multi-task checkpoints set ``task`` to the exact DeePMD head; otherwise leave it empty. There is no automatic checkpoint download, compression, export or default model. Export .pt2 for the intended CPU or CUDA device; consult the upstream `DPA4 guide <https://docs.deepmodeling.org/projects/deepmd/en/latest/model/dpa4.html>`_ and `DPA4C guide <https://docs.deepmodeling.org/projects/deepmd/en/latest/model/dpa4c.html>`_.

Workflow sections
-----------------

Apply the same backend/model/task/device settings in the existing sections:

* references, scan, relax (including sequential doping);
* vacancies, with mc_backend/mc_model/mc_task/mc_device for independent MC;
* site_preference.pair_scan and site_preference.ordering_mc;
* surface.screen and surface.refine (legacy surface_backend/model/task also work);
* surface_segregation, surface_pourbaix.screen, and leaching.

References and CCE/composition calibration must use the same energy convention, checkpoint and head as the energies being corrected. Recompute references, correction fits and affected outputs when switching checkpoint. Do not mix absolute energies from different checkpoints. Independent staged search and finalization can use different models because their energies are stored separately. For CPU/CUDA changes use separate processes.

All shared MLFF selectors in the GUI accept the new choices. Restart Streamlit after updating. Bandgap, oxidation-state and conductivity methods are separate electronic/property methods; DPA does not replace them. Validate training-domain and element coverage, particularly for isolated gas molecules and adsorbates when using a materials-only model. See the repository examples in ``examples/dpa_backends``.
