DPA4 and DPA4C backends
=======================

DPA4 and DPA4C use the DeePMD-kit ASE calculator for energy, forces and stress.
DPA4 is accuracy-oriented; DPA4C is throughput-oriented.

Install a compatible runtime
----------------------------

DPA4 alone can use the stable runtime::

   pip install -e ".[dpa4,gui]"

The DPA4C paper presets and CPU compression require a newer runtime.
Use a dedicated Python 3.11 environment::

   conda create -n dopingflow-dpa-dev python=3.11 pip -y
   conda activate dopingflow-dpa-dev
   python -m pip install -e ".[dpa4c,gui]" --pre --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple
   dp --version
   dp --pt-expt freeze --help

The CPU export of all 40 archives succeeded with DeePMD-kit
``3.2.1.dev92+ge5a334047``. Stable 3.2.0 does not support the fixed Gaussian
basis of the paper models or CPU compression. Newer builds may work; check
for ``--compress`` and test one checkpoint. Omit the GUI extra for headless
jobs. Follow the upstream hardware-specific installation guidance.

Download and storage
--------------------

::

   python -m dopingflow.dpa_models --backend dpa4
   python -m dopingflow.dpa_models --backend dpa4c
   # Or both
   python -m dopingflow.dpa_models --all

DPA4 uses the published `DPA4-OMat24 <https://huggingface.co/deepmodelingcommunity/DPA4-OMat24>`_
catalog and Hugging Face cache (``HF_HOME``). DPA4C has 40 exact catalogued originals:
35 from `DPA4C-Paper <https://huggingface.co/OutisLi/DPA4C-Paper>`_
(OMat24, MatPES, NLH-OMat24, NLH-SiC, OMol25, Les-OMol25, Sog-OMol25)
and five versioned OMol25-100M checkpoints from
`DPA4C-OMol <https://huggingface.co/deepmodelingcommunity/DPA4C-OMol>`_.
Each group has Nano, Mini, Neo, Air and Plus. The paper and official molecular
releases remain distinct. Bulk download includes their JSON files, not
training datasets. First-use downloads of original weights are supported.

The default DPA4C model root is ``~/ML_models/DPA4C``, with originals in
``Paper/`` and ``OMol25/``, and exports in ``Frozen/CPU/``,
``Frozen/GPU/``, ``Compressed/CPU/``, and ``Compressed/GPU/``.
Existing nonempty files with the expected names are detected and reused.
Override the root with ``DOPINGFLOW_DPA4C_HOME`` before starting CLI or GUI.
For manual downloads::

   hf download OutisLi/DPA4C-Paper --include "*.pt" --include "*.json" --local-dir ~/ML_models/DPA4C/Paper
   hf download deepmodelingcommunity/DPA4C-OMol --include "*.pt" --include "*.json" --local-dir ~/ML_models/DPA4C/OMol25

DPA4 discovery uses the live catalog or cached/known choices when unavailable.
Legacy qualified aliases such as ``hf:dpa4c/release/model.pt`` retain their
old repository mapping. DopingFlow makes suffix-preserving hardlinks or atomic
copies when DeePMD would otherwise resolve a Hugging Face snapshot symlink
to an extensionless blob. Check upstream licenses before using weights.

Prepare inference archives
--------------------------

Freezing compiles the model for deployment; compression additionally tabulates
radial functions. Neither retrains the model. Compressed archives are typically
larger on disk than the original weights. Start with one model::

   python -m dopingflow.dpa_models --prepare cpu --model DPA4C-Neo-OMat24
   python -m dopingflow.dpa_models --prepare cpu --threads 4
   python -m dopingflow.dpa_models --prepare cpu --format frozen
   # Run on a compatible CUDA host for GPU archives
   python -m dopingflow.dpa_models --prepare cuda --gpu-id 0

Each export runs in a separate subprocess of the current Python environment.
CPU and CUDA exports are distinct. Existing nonempty archives are skipped
unless ``--force`` is specified; failed exports do not replace existing files.
The logs live under ``Logs/CPU`` or ``Logs/GPU``. Compression uses
``dp --pt-expt freeze --compress`` with default compression settings; plain
freeze produces an uncompressed .pt2. TF32 and AMP are disabled for the export.
Allow sufficient disk space (about 4.4 GiB for the initial 40 CPU-compressed
archives) and temporary compiler space. GPU compatibility and speed need
target-host validation. See upstream
`freeze <https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/freeze.html>`_,
`compression <https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/compress.html>`_
and `DPA4C <https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4c.html>`_.

Checkpoint and head selection
-----------------------------

The DPA Model Manager GUI shows original, frozen and compressed availability
for both target devices; download or prepare selected originals there. All
MLFF settings use a shared dropdown that shows the catalog originals and
existing device-qualified exports. Choose the matching runtime device.
For example:

.. code-block:: toml

   [scan]
   backend = "dpa4c"
   model = "dpa4c:compressed:cpu:DPA4C-Neo-OMat24"
   task = ""
   device = "cpu"
   gpu_id = 0

Original: ``DPA4C-Neo-OMat24``. Frozen:
``dpa4c:frozen:cpu:DPA4C-Neo-OMat24``. For a GPU archive replace
``cpu`` with ``cuda`` and set device accordingly.
For DPA4 select ``backend = "dpa4"`` and
``model = "DPA4-Neo-OMat24-v20260805"``. Custom .pt or device-compatible
.pt2 paths still work. Leave task empty for catalogued single-task models;
for custom multi-task checkpoints enter the exact task/head. A missing
prepared archive fails explicitly rather than silently using an original.

Workflow sections
-----------------

Apply the same settings to:

* references, scan, relax (including sequential doping);
* vacancies, with mc_backend/mc_model/mc_task/mc_device for independent MC;
* site_preference.pair_scan and site_preference.ordering_mc;
* surface.screen and surface.refine (legacy surface_backend/model/task also work);
* surface_segregation, surface_pourbaix.screen, and leaching.

References and CCE/composition calibration must use the same checkpoint,
head, deployment and energy convention as the energies being corrected.
Recompute references, correction fits and affected outputs when switching.
Independent staged search and finalization can use different models because
their energies are stored separately. Use separate processes for CPU/CUDA
changes. Phase diagrams and vacancy corrections consume energies; electronic
structure methods are independent.

OMat24 and MatPES are materials starting points. NLH-SiC is specialized;
molecular models are not universal solid-state potentials. Molecular models
may require charge and spin information, which DopingFlow does not determine
automatically. Validate element coverage, training domain, energy, forces,
stress and relative vacancy energies; benchmark warmed-up inference against
the original model before production. An archive's existence alone does not
prove compatibility or accuracy. See ``examples/dpa_backends``.
