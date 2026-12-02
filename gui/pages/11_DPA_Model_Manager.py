"""Inspect and prefetch the official DPA materials-model catalog."""
import importlib.util
import streamlit as st

st.set_page_config(page_title="DPA model manager", layout="wide")
st.title("DPA4 / DPA4C model manager")
st.caption("Download checkpoints once, then select them in any MLFF workflow stage.")

if importlib.util.find_spec("huggingface_hub") is None or importlib.util.find_spec("deepmd") is None:
    st.warning('Install the DPA runtime first. From the repository root in your active environment run:')
    st.code('pip install -e ".[dpa4,gui]"\npython -m dopingflow.dpa_models --all', language="bash")
    st.stop()

from dopingflow.dpa_models import (
    REPOS, PrefetchError, cached_dpa_checkpoint, get_dpa_model_choices, prefetch_dpa_models,
)

st.info("After installing the DPA runtime, prefetch both official materials catalogs using the button below or the download command. Selected weights also download automatically on first use. Check model licenses and available disk space before downloading all weights.")
if st.button("Refresh catalog"):
    get_dpa_model_choices.cache_clear()

selection = st.selectbox("Model family to download", ["Both (DPA4 and DPA4C)", "dpa4", "dpa4c"])
families = tuple(REPOS) if selection.startswith("Both") else (selection,)
if st.button("Download all checkpoints in selected families", type="primary"):
    bar = st.progress(0, text="Reading official model catalogs…")
    def report(model, completed, total):
        bar.progress(completed / total, text=f"{completed}/{total}: {model}")
    def report_skip(backend):
        st.info(f"{backend.upper()}: automatic checkpoints not yet available from the configured repository. Custom local checkpoints remain supported.")
    try:
        downloaded = prefetch_dpa_models(families, progress=report, on_skip=report_skip)
    except PrefetchError as exc:
        st.error(f"Download incomplete: {exc}. {len(exc.downloaded)} checkpoints available; cached files are retained.")
    except Exception as exc:
        st.error(f"Download incomplete: {exc}. Cached files are retained; retry to resume.")
    else:
        if downloaded:
            st.success(f"{len(downloaded)} checkpoints available in the shared cache.")
        else:
            st.info("No automatic checkpoints available for the selected family.")

rows = []
for backend in REPOS:
    choices = get_dpa_model_choices(backend)
    if not choices:
        st.info(f"{backend.upper()}: no automatic checkpoints currently listed. Custom local checkpoints remain supported.")
    for model in choices:
        path = cached_dpa_checkpoint(model)
        rows.append({"Backend": backend, "Checkpoint": model,
                     "Cached": "Yes" if path else "No", "Head": "Single task (automatic)"})
st.dataframe(rows, use_container_width=True, hide_index=True)
st.caption("Weights are stored in the Hugging Face cache. Set HF_HOME before starting the installer or GUI to use a shared HPC location.")
