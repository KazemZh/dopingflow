# DPA4 / DPA4C calculator examples

From the repository root, install the runtime and download both official materials checkpoint catalogs:

```bash
pip install -e ".[dpa4]"
python -m dopingflow.dpa_models --all
```

Use `pip install -e ".[dpa4,gui]"` if the GUI is needed. The `dpa4c` extra installs the same DeePMD-kit/PyTorch runtime. The download step can be skipped for automatic first-use downloads. If the DPA4C repository contains documentation only, the command skips that family without failing; compatible custom checkpoints remain supported.

- [dpa4.toml](dpa4.toml): DPA4 calculator settings.
- [dpa4c.toml](dpa4c.toml): DPA4C calculator settings.

These are **configuration overlays**, not standalone runnable projects. Start from the existing [smoke test](../smoke_test) or another complete workflow input and merge the desired keys into the existing tables (do not duplicate TOML table headers). The DPA4 overlay uses a published materials model name, downloaded automatically on first use. In the DPA4C overlay replace the placeholder with a model from `python -m dopingflow.dpa_models --list --backend dpa4c` or a compatible local checkpoint; the availability of official DPA4C materials weights depends on the upstream repository. Run `python -m dopingflow.dpa_models --list` to see published choices and `python -m dopingflow.dpa_models --all` to prefetch the weights. Alternatively supply a local custom checkpoint path. Use the same model/head for references, relaxations and correction calibration. For a first CPU run, change references, scan and relax in the smoke test and run the usual commands from that example. Recompute affected outputs before comparing with other model families. For independent staged vacancy search, set mc_backend, mc_model, mc_task and mc_device; final settings remain backend/model/task/device. Surface screen/refine can also select independent calculators. Validate training domain and species coverage, especially for gas molecules and adsorbates. For more details see the [main README](../../README.md).

## Optional checkpoint smoke test

From the repository root with the DPA and dev extras installed, set `DOPINGFLOW_DPA4_TEST_MODEL` and/or `DOPINGFLOW_DPA4C_TEST_MODEL` to real Si-containing local energy checkpoints. For multi-head checkpoints, optionally set `DOPINGFLOW_DPA4_TEST_HEAD` or `DOPINGFLOW_DPA4C_TEST_HEAD`. Run:

```bash
python -m pip install -e ".[dpa4,dev]"
python -m pytest -q tests/test_dpa_backends.py tests/test_mace_backend.py
```

For a downloaded official model, the optional test environment variable can also be set to its local Hugging Face snapshot .pt path; DopingFlow handles suffix-preserving cache preparation automatically. The real-checkpoint tests check finite energy, forces, stress and two optimizer steps on a small Si cell; they skip if no checkpoint is supplied. Run separate CPU and CUDA application-level smoke calculations before large production jobs. Use a checkpoint-compatible DeePMD release as specified by its model card.
