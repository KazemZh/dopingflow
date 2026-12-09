"""Interactive Plotly figures, shared by CLI report and Streamlit."""
from pathlib import Path


def grouped_figures(plots, *, show_raw=False):
    """Display every available plot once, with accuracy before performance."""
    from dopingflow.benchmark_energies import ENERGY_METRICS
    energy_keys = []
    for metric in ENERGY_METRICS:
        kind = metric.removesuffix("_energy_mae")
        if kind == "raw" and not show_raw:
            continue
        energy_keys.extend((metric, "energy_parity" if kind == "relative" else kind+"_energy_parity"))
    energy_keys.append("energy_heatmap")
    groups = [
        ("Energy accuracy", energy_keys),
        ("Force accuracy", ["force_rmse", "force_parity", "force_distribution", "category_heatmap"]),
        ("Stress accuracy", ["stress_rmse"]),
        ("Computational performance", ["median_seconds", "median_dft_speedup", "dft_timing",
                                       "pareto_relative_energy_mae", "pareto_force_rmse", "scaling"]),
        ("Memory consumption", ["peak_ram_mib", "peak_gpu_mib", "peak_torch_reserved_mib",
                                "scaling_peak_ram_mib", "scaling_peak_gpu_mib"]),
        ("Calculation coverage", ["coverage"]),
    ]
    used = {"raw_energy_mae", "raw_energy_parity"} if not show_raw else set()
    for title, keys in groups:
        items = [(k, plots[k]) for k in keys if k in plots and k not in used]
        used.update(k for k, _ in items)
        if items:
            yield title, items
    remaining = [(k, v) for k, v in plots.items() if k not in used]
    if remaining:
        yield "Other results", remaining


def figures(output):
    import pandas as pd
    import plotly.express as px
    output = Path(output)
    s = pd.read_csv(output / "summary.csv")
    d = pd.read_csv(output / "structures.csv")
    f = pd.read_csv(output / "force_parity.csv")
    scale = pd.read_csv(output / "scaling.csv")
    result = {}
    if s.empty:
        return result
    if "ml_success_count" in s:
        coverage = s.melt(id_vars=["name","device"], value_vars=["dataset_count","ml_success_count","matched"],
                          var_name="coverage_type", value_name="structures")
        coverage["coverage_type"] = coverage["coverage_type"].map({
            "dataset_count":"Requested", "ml_success_count":"ML succeeded", "matched":"Matched DFT"})
        result["coverage"] = px.bar(coverage, x="name", y="structures", color="coverage_type",
                                    facet_col="device", barmode="group", title="Benchmark calculation coverage")
    for metric, title in (("relative_energy_mae", "Relative energy MAE (meV/atom)"),
                          ("raw_energy_mae", "Raw energy MAE (meV/atom)"),
                          ("force_rmse", "Force RMSE (eV/Å)"),
                          ("stress_rmse", "Stress RMSE (GPa)"),
                          ("median_seconds", "Median ML evaluation time (s; successful structures)"),
                          ("median_dft_speedup", "Median speedup vs CPU DFT cold SCF"),
                          ("peak_ram_mib", "Peak worker RAM (MiB; lifetime RSS)"),
                          ("peak_gpu_mib", "Peak sampled process VRAM (MiB)"),
                          ("peak_torch_reserved_mib", "Peak PyTorch reserved VRAM (MiB)")):
        if metric not in s:
            continue
        data = s.dropna(subset=[metric])
        if not data.empty:
            result[metric] = px.bar(data, x="name", y=metric, color="device",
                                    barmode="group", title=title, hover_data=["matched", "reference_count", "complete"])
    from dopingflow.benchmark_energies import ENERGY_METRICS
    for metric, (label, unit) in ENERGY_METRICS.items():
        if metric in result or metric not in s:
            continue
        data = s.dropna(subset=[metric])
        if not data.empty:
            kind = metric.replace("_energy_mae", "")
            hover = [c for c in (kind+"_count", kind+"_expected") if c in data]
            data = data.copy()
            if len(hover) == 2:
                data["metric_coverage"] = data[hover[0]].astype(int).astype(str) + "/" + data[hover[1]].astype(int).astype(str)
            result[metric] = px.bar(data, x="name", y=metric, color="device", barmode="group",
                                    title=f"{label} MAE ({unit})", hover_data=hover,
                                    text="metric_coverage" if "metric_coverage" in data else None)
    def parity(data, x, y, title):
        data = data.dropna(subset=[x, y])
        if data.empty:
            return
        fig = px.scatter(data, x=x, y=y, color="name", symbol="device",
                         hover_data=["structure"], title=title)
        low, high = min(data[x].min(), data[y].min()), max(data[x].max(), data[y].max())
        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                      line=dict(color="gray", dash="dash"))
        return fig
    for data, x, y, title, key in [(d,"dft_relative","ml_relative","Relative energy parity (meV/atom)","energy_parity"),
                                    (d,"dft_energy","ml_energy","Raw energy parity (eV/atom)","raw_energy_parity"),
                                    (f,"dft","ml","Force component parity (eV/Å)","force_parity")]:
        if x not in data or y not in data:
            continue
        fig = parity(data, x, y, title)
        if fig is not None:
            result[key] = fig
    energy_file = output / "energy_details.csv"
    if energy_file.is_file():
        energy = pd.read_csv(energy_file)
        for kind, group in energy.groupby("metric"):
            fig = parity(group, "dft", "ml", f"{kind.capitalize()} energy parity ({group.units.iloc[0]})")
            if fig is not None:
                result[kind+"_energy_parity"] = fig
    for metric, unit in (("relative_energy_mae","meV/atom"), ("force_rmse","eV/Å")):
        from dopingflow.mlip_benchmark import pareto
        data = s.dropna(subset=[metric, "median_seconds"]).copy()
        if not data.empty:
            optimal = {(r["name"], r["device"]) for r in pareto(data.to_dict("records"), metric)}
            data["Pareto"] = ["optimal" if (n, dev) in optimal else "other" for n, dev in zip(data.name, data.device)]
            result["pareto_"+metric] = px.scatter(data, x="median_seconds", y=metric, color="name",
                symbol="Pareto", facet_col="device", log_x=True, hover_data=["complete","matched"],
                title=f"Speed–accuracy trade-off ({unit}; complete coverage required for Pareto)")
    if not scale.empty:
        result["scaling"] = px.line(scale.sort_values("atoms"), x="atoms", y="seconds", color="name",
                                     facet_col="device", markers=True, log_x=True, log_y=True,
                                     title="Supercell scaling (seconds)")
    if not scale.empty:
        for metric, title in (("peak_ram_mib", "RAM high-water mark through each scaling evaluation (MiB)"),
                              ("peak_gpu_mib", "Sampled VRAM high-water mark through each scaling evaluation (MiB)")):
            if metric in scale and scale[metric].notna().any():
                result["scaling_" + metric] = px.line(scale.dropna(subset=[metric]).sort_values("atoms"),
                    x="atoms", y=metric, color="name", facet_col="device", markers=True, log_x=True, title=title)
    if "dft_seconds" in d:
        baseline = d.dropna(subset=["dft_seconds"]).drop_duplicates("structure")
        if not baseline.empty:
            result["dft_timing"] = px.scatter(baseline, x="atoms", y="dft_seconds", hover_data=["structure"],
                log_y=True, title="CPU DFT cold SCF times (s; imported references have no timing)")
    data = d.dropna(subset=["force_rmse"]).copy()
    if not data.empty:
        data["model_device"] = data.name + " / " + data.device
        heat = data.pivot_table(index="model_device", columns="category", values="force_rmse", aggfunc="mean")
        result["category_heatmap"] = px.imshow(heat, aspect="auto", color_continuous_scale="Viridis",
                                               title="Mean per-structure force RMSE (eV/Å)")
        result["force_distribution"] = px.box(data, x="name", y="force_rmse", color="device",
                                             title="Per-structure force RMSE (eV/Å)")
    if "relative_error" in d:
        data = d.dropna(subset=["relative_error"]).copy()
        if not data.empty:
            data["model_device"] = data.name + " / " + data.device
            data["abs_relative_error"] = data.relative_error.abs()
            heat = data.pivot_table(index="model_device", columns="category", values="abs_relative_error", aggfunc="mean")
            result["energy_heatmap"] = px.imshow(heat, aspect="auto", color_continuous_scale="Viridis",
                                                  title="Mean absolute relative energy error (meV/atom; includes anchors)")
    return result


def export_plots(output):
    output = Path(output)
    folder = output / "plots"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.html"):
        old.unlink()
    for name, fig in figures(output).items():
        fig.write_html(folder / (name + ".html"), include_plotlyjs=True)
