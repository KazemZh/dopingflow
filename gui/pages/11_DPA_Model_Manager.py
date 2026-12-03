"""Download DPA weights and explicitly prepare local device-specific DPA4C archives."""
import importlib.util
import os
from importlib.metadata import version, PackageNotFoundError

import streamlit as st

st.set_page_config(page_title="DPA model manager", layout="wide")
st.title("DPA4 / DPA4C model manager")
st.caption("Shared model choices for all MLFF workflow stages. Original checkpoints are kept unchanged.")

if importlib.util.find_spec("huggingface_hub") is None or importlib.util.find_spec("deepmd") is None:
    st.warning("Install a compatible DPA runtime first.")
    st.code('pip install -e ".[dpa4,gui]"\npython -m pip install -U --pre "deepmd-kit[torch]" --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple', language="bash")
    st.stop()

from dopingflow.dpa_models import (
    REPOS, PrefetchError, DPA4C_SOURCES, cached_dpa_checkpoint, dpa4c_home,
    get_dpa_model_choices, prefetch_dpa_models, prepare_dpa4c_models,
    deployment_alias,
)

try:
    st.caption(f"Active DeePMD-kit: {version('deepmd-kit')}")
except PackageNotFoundError:
    pass
st.info("The 35 paper models and five OMol25-100M originals require a compatible runtime; the paper preset and CPU compression were exported with DeePMD-kit 3.2.1.dev92+ge5a334047. Export success does not establish inference accuracy. Check model licenses and training domains.")
root = st.text_input("DPA4C model directory", value=str(dpa4c_home()),
                     help="Default ~/ML_models/DPA4C; contains Paper, OMol25, Frozen and Compressed. Set DOPINGFLOW_DPA4C_HOME before starting GUI or CLI for persistent/shared HPC use.")
if root.strip():
    os.environ["DOPINGFLOW_DPA4C_HOME"] = root.strip()
st.caption("Directory changes apply to this GUI process. Set the same environment variable for separate CLI/HPC jobs.")
if st.button("Refresh catalog"):
    get_dpa_model_choices.cache_clear()

selection = st.selectbox("Model family to download", ["Both (DPA4 and DPA4C)", "dpa4", "dpa4c"])
families = tuple(REPOS) if selection.startswith("Both") else (selection,)
if st.button("Download all checkpoints in selected families", type="primary"):
    bar = st.progress(0, text="Reading model catalogs…")
    def report(model, completed, total):
        bar.progress(completed / max(1, total), text=f"{completed}/{total}: {model}")
    try:
        downloaded = prefetch_dpa_models(families, progress=report)
        st.success(f"{len(downloaded)} original checkpoints available.")
    except PrefetchError as exc:
        st.error(f"Download incomplete: {exc}. {len(exc.downloaded)} available; files retained.")
    except Exception as exc:
        st.error(str(exc))

st.subheader("Prepare DPA4C for inference")
st.caption("Explicit preparation runs in subprocesses using the active Python environment. Existing exports are reused unless regeneration is selected. CPU and CUDA exports are distinct.")
selected = st.multiselect("Original models to prepare", sorted(DPA4C_SOURCES),
                          default=["DPA4C-Neo-OMat24"])
all_models = st.checkbox("Prepare all 40 DPA4C models")
c1, c2, c3 = st.columns(3)
device = c1.selectbox("Export device", ["cpu", "cuda"])
kind = c2.selectbox("Deployment format", ["compressed", "frozen"])
threads = c3.number_input("CPU threads", min_value=1, value=4)
gpu_id = st.number_input("CUDA GPU ID", min_value=0, value=0, disabled=device == "cpu")
force = st.checkbox("Regenerate existing exports")
if st.button("Prepare selected checkpoints", disabled=not (selected or all_models)):
    bar = st.progress(0, text="Preparing checkpoints…")
    try:
        result = prepare_dpa4c_models(device=device, kind=kind, models=None if all_models else selected,
                                     gpu_id=int(gpu_id), threads=int(threads), force=force,
                                     progress=lambda m, n, t: bar.progress(n / max(1, t), text=f"{n}/{t}: {m}"))
        st.success(f"{len(result)} archives available. Validate inference before production.")
    except PrefetchError as exc:
        st.error(f"Preparation incomplete: {exc}. {len(exc.downloaded)} archives available.")
    except Exception as exc:
        st.error(str(exc))

rows = []
for backend in REPOS:
    for model in get_dpa_model_choices(backend):
        path = cached_dpa_checkpoint(model)
        row = {"Backend": backend, "Checkpoint": model, "Original": str(path) if path else "Not downloaded"}
        if model in DPA4C_SOURCES:
            for d in ("cpu", "cuda"):
                for k in ("frozen", "compressed"):
                    p = cached_dpa_checkpoint(deployment_alias(model, k, d))
                    row[f"{d.upper()} {k}"] = "Available" if p else "Not prepared"
        rows.append(row)
st.dataframe(rows, use_container_width=True, hide_index=True)
st.caption("DPA4 uses the Hugging Face cache (HF_HOME). DPA4C uses the local model directory above. Export logs are under Logs/CPU or Logs/GPU. Choose the appropriate deployment alias in any workflow section.")
