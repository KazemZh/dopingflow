# DPA4 / DPA4C calculator examples

Install `pip install -e ".[dpa4]"` or `pip install -e ".[dpa4c]"`. Both extras install the same DeePMD-kit/PyTorch runtime. Add `gui` if needed.

- [dpa4.toml](dpa4.toml): DPA4 calculator settings.
- [dpa4c.toml](dpa4c.toml): DPA4C calculator settings.

These are **configuration overlays**, not standalone runnable projects. Start from the existing [smoke test](../smoke_test) or another complete workflow input and merge the desired keys into the existing tables (do not duplicate TOML table headers). Replace all placeholder paths with matching downloaded or custom energy checkpoints. Use the same model/head for references, relaxations and correction calibration. For a first CPU run, change references, scan and relax in the smoke test and run the usual commands from that example. Recompute affected outputs before comparing with other model families. For independent staged vacancy search, set mc_backend, mc_model, mc_task and mc_device; final settings remain backend/model/task/device. Surface screen/refine can also select independent calculators. Validate training domain and species coverage, especially for gas molecules and adsorbates. For more details see the [main README](../../README.md).
