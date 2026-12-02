DPA4 and DPA4C backends
=======================

DPA4 and DPA4C use the DeePMD-kit ASE calculator for energy, forces and stress. DPA4 is accuracy-oriented; DPA4C is throughput-oriented. Install either extra in a dedicated environment::

   conda create -n dopingflow-dpa python=3.11 pip -y
   conda activate dopingflow-dpa
   python -m pip install -U pip
   pip install -e ".[dpa4,gui]"
   python -m dopingflow.dpa_models --all

The pip command installs the shared runtime and GUI. The second command prefetches both official materials checkpoint catalogs. Omit ``gui`` for headless HPC, or skip the prefetch step for automatic first-use downloads. The GUI DPA Model Manager page can inspect the cache and prefetch either or both families. The convenience script ``python install_dpa.py`` is also available as an alternative. The ``dpa4c`` extra installs the same dependencies (DeePMD-kit 3.2+ and PyTorch). Follow the upstream hardware-specific installation instructions.

Checkpoint and head selection
-----------------------------

Choose a published, versioned materials checkpoint from `DPA4-OMat24 <https://huggingface.co/deepmodelingcommunity/DPA4-OMat24>`_ or `DPA4C-OMat <https://huggingface.co/deepmodelingcommunity/DPA4C-OMat>`_ using the GUI dropdown or TOML. The catalog discovers actual .pt files (including subdirectories and nonstandard filenames); if unavailable it uses the previously cached catalog or verified known releases. For unusual filenames the GUI/TOML uses a qualified alias such as ``hf:dpa4c/release/model.pt`` (illustrative, not a published checkpoint). If no DPA4C weights are published, use a custom local checkpoint. A successfully queried documentation-only DPA4C repository is skipped with an informational message rather than an error. Genuine catalog or download failures still return a nonzero exit status after processing other available families. Weights download on first use and are reused through the Hugging Face cache. DeePMD resolves model paths internally, so DopingFlow prepares a suffix-preserving hardlink or atomic cached copy in ``$XDG_CACHE_HOME/dopingflow/inference_checkpoints`` (default ``~/.cache/dopingflow/inference_checkpoints``) when needed. This is automatic and does not change or redownload the original checkpoint. Set ``HF_HOME`` before downloading if shared HPC storage is desired. Use ``python -m dopingflow.dpa_models --list`` to list choices or ``--backend dpa4c`` to prefetch one family. Bulk prefetch requires access to the live catalog. Architecture presets are not weights; the separate OMol molecular releases are not in this materials catalog. Check the upstream model license before use.

.. code-block:: toml

   [scan]
   backend = "dpa4"
   model = "DPA4-Neo-OMat24-v20260805"
   task = ""
   device = "cpu"
   gpu_id = 0

Use ``backend = "dpa4c"`` with a matching DPA4C checkpoint. The checkpoint defines the architecture. Both accept local .pt checkpoints or compatible .pt2 exports. For multi-task checkpoints set ``task`` to the exact DeePMD head; otherwise leave it empty. Official single-task weights have an automatic head (empty ``task``). Custom models retain manual head input. Named weights download automatically; compression and export are not automatic. Export .pt2 for the intended CPU or CUDA device; consult the upstream `DPA4 guide <https://docs.deepmodeling.org/projects/deepmd/en/latest/model/dpa4.html>`_ and `DPA4C guide <https://docs.deepmodeling.org/projects/deepmd/en/latest/model/dpa4c.html>`_.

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
