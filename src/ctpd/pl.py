"""Replot saved results without training, inference or statistical recomputation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import fftconvolve

from ._io import new_directory, write_json
from ._r import run_r


def ridge(cell_times, output_dir, *, stage_order=None, reference_lines=None,
          n_bins=2048, bandwidth=None, width_mm=95, height_mm=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    frame = pd.read_csv(cell_times) if isinstance(cell_times, (str, Path)) else cell_times.copy()
    if int(n_bins) != n_bins or n_bins < 2 or width_mm <= 0:
        raise ValueError("Invalid density grid or figure width")
    if frame.empty or not np.isfinite(frame.time).all() or ((frame.time < 0) | (frame.time > 1)).any():
        raise ValueError("Ridge requires finite, unmodified [0,1] cell times")
    stages = sorted(frame.stage.unique())
    labels = list(stage_order) if stage_order is not None else [str(s) for s in stages]
    if len(labels) != len(stages):
        raise ValueError("Provide one label per observed stage")
    reference_lines = [] if reference_lines is None else list(reference_lines)
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in reference_lines):
        raise ValueError("Reference lines must lie within [0,1]")
    n_bins = int(n_bins)
    times = frame.time.to_numpy(dtype=float)
    if bandwidth is None:
        if len(times) < 2:
            raise ValueError("Automatic bandwidth requires at least two cell times")
        # R stats::bw.nrd0 uses the pooled sample SD and interquartile range.
        sd = times.std(ddof=1)
        q1, q3 = np.quantile(times, [.25, .75])
        scale = min(sd, (q3 - q1) / 1.34) or sd or abs(times[0]) or 1
        bandwidth = .9 * scale * len(times) ** -.2
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Bandwidth must be finite and positive")
    bandwidth = float(bandwidth)
    lower, upper = times.min() - 4 * bandwidth, times.max() + 4 * bandwidth

    def density(values, bins):
        # Match stats::density's extended FFT grid and linear binning.
        n = max(512, 1 << (bins - 1).bit_length())
        grid, step = np.linspace(lower - 4 * bandwidth, upper + 4 * bandwidth, n, retstep=True)
        positions = (values - grid[0]) / step
        left = positions.astype(int)
        fraction = positions - left
        mass = np.bincount(left, weights=1 - fraction, minlength=n)
        mass += np.bincount(left + 1, weights=fraction, minlength=n)
        z = np.arange(1 - n, n) * step / bandwidth
        kernel = np.exp(-.5 * z**2) / (bandwidth * np.sqrt(2 * np.pi))
        pdf = fftconvolve(mass / len(values), kernel, mode="same")
        x = np.linspace(lower, upper, bins)
        return x, np.interp(x, grid, np.maximum(pdf, 0))

    curves, statistics, convergence = [], [], []
    for stage, label in zip(stages, labels):
        values = frame.loc[frame.stage == stage, "time"].to_numpy(dtype=float)
        x, y = density(values, n_bins)
        fine_x, fine_y = density(values, n_bins * 2)
        if abs(trapezoid(y, x) - 1) >= 1e-3:
            raise ValueError("Density integral differs from one")
        convergence.append(dict(stage=int(stage), l1=float(trapezoid(abs(np.interp(fine_x, x, y) - fine_y), fine_x))))
        curves.extend(dict(stage=stage, label=label, time=t, density=d) for t, d in zip(x, y))
        statistics.append(dict(stage=stage, label=label, n_cells=len(values), mean=float(values.mean()),
                               median=float(np.median(values)), peak=float(y.max())))
    height_mm = height_mm if height_mm is not None else max(50, 25 * len(stages))
    figure = Figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(len(stages), 1, sharex=True, sharey=True))
    figure.subplots_adjust(left=.17, right=.96, bottom=max(.16, 10 / height_mm),
                           top=min(.94, 1 - 4 / height_mm), hspace=.55)
    source = pd.DataFrame(curves)
    ymax = max(s["peak"] for s in statistics) * 1.08
    for ax, stage, label in zip(axes, stages, labels):
        points = source[source.stage == stage]
        ax.fill_between(points.time, points.density, color="#91B4C5", linewidth=0)
        ax.plot(points.time, points.density, color="#5A91BF", linewidth=.8)
        ax.set_title(label, fontsize=7, fontweight="bold", pad=2)
        ax.set_ylim(0, ymax)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#5A91BF")
        ax.tick_params(labelsize=6, bottom=ax is axes[-1])
        for value in reference_lines:
            ax.axvline(value, color="#61AFF0", linestyle="--", linewidth=.55)
    axes[-1].locator_params(axis="y", nbins=7, steps=[1, 2, 5, 10])
    ticks = axes[-1].get_yticks()
    axes[-1].set_yticks(ticks[(ticks >= 0) & (ticks <= ymax)])
    axes[-1].set_xlim(lower, upper)
    axes[-1].locator_params(axis="x", nbins=5, steps=[1, 2, 2.5, 5, 10])
    ticks = axes[-1].get_xticks()
    axes[-1].set_xticks(ticks[(ticks >= lower) & (ticks <= upper)])
    axes[-1].set_xlabel("Predicted cell time", fontsize=7)
    figure.text(.025, .54, "Density", rotation=90, fontsize=7, va="center")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for ax in axes:
        for label in [ax.title, ax.xaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            if label.get_visible() and label.get_text():
                box = label.get_window_extent(renderer)
                if box.x0 < 0 or box.y0 < 0 or box.x1 > figure.bbox.width or box.y1 > figure.bbox.height:
                    raise ValueError("Figure text exceeds the canvas; increase figure dimensions")
    output = new_directory(output_dir)
    source.to_csv(output / "ridge_density.csv", index=False)
    pd.DataFrame(statistics).to_csv(output / "stage_summary.csv", index=False)
    from matplotlib import rc_context
    with rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for extension in ["pdf", "svg", "png"]:
            figure.savefig(output / f"ridge.{extension}", dpi=600, facecolor="white")
    write_json(output / "figure.json", dict(complete=True, weighting="pooled cells within stage",
               coordinate="original aggregated CTPD time", bandwidth=bandwidth, n_bins=n_bins,
               boundary="unbounded Gaussian KDE", limits=[lower, upper],
               convergence=convergence, text_bounds="passed", size_mm=[width_mm, height_mm]))
    return figure


def gene_program_candidates(analysis, output_dir=None, *, rscript="Rscript"):
    analysis = Path(analysis).resolve()
    status = json.loads((analysis / "analysis.json").read_text())
    config = json.loads((analysis / "config.json").read_text())
    if not status["complete"] or status["kind"] != "gene_programs" or config.get("method") == "time_center":
        raise ValueError("Require complete clustered GeneProgram results")
    output = new_directory(output_dir if output_dir is not None else analysis / "label_candidates")
    write_json(output / "plot_config.json", dict(state=str(analysis / "state.rds"), n_go_terms=3))
    run_r("plot.R", "gene_program_candidates", output, rscript)
    return {"genes": pd.read_csv(output / "gene_candidates.tsv", sep="\t", keep_default_na=False),
            "go": pd.read_csv(output / "GO_candidates.tsv", sep="\t", keep_default_na=False)}


def gene_programs(analysis, output_dir=None, *, width_mm=300, height_mm=260,
                  mark_genes=None, n_go_terms=3, stage_colors=None, program_order=None,
                  celltype_colors=None, add_gene_numbers=None, add_go_numbers=None, show=True,
                  rscript="Rscript"):
    if isinstance(n_go_terms, bool) or int(n_go_terms) != n_go_terms or n_go_terms < 1:
        raise ValueError("n_go_terms must be a positive integer")
    analysis = Path(analysis).resolve()
    status = json.loads((analysis / "analysis.json").read_text())
    if not status["complete"] or status["kind"] != "gene_programs":
        raise ValueError("Require a complete GeneProgram analysis")
    additions = {}
    for name, selection in [("add_gene_numbers", add_gene_numbers), ("add_go_numbers", add_go_numbers)]:
        additions[name] = None
        if selection is None:
            continue
        config = json.loads((analysis / "config.json").read_text())
        if config.get("method") == "time_center":
            raise ValueError(f"{name} requires clustered gene programs")
        if not isinstance(selection, dict):
            raise ValueError(f"{name} must map program IDs to lists of candidate numbers")
        additions[name] = {}
        for program, numbers in selection.items():
            if str(program) not in {str(p) for p in range(1, config["n_programs"] + 1)}:
                raise ValueError(f"{name} contains an unknown program ID: {program}")
            if not isinstance(numbers, (list, tuple)) or any(
                    isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1
                    for n in numbers):
                raise ValueError(f"{name} values must be lists of positive integer candidate numbers")
            additions[name][str(program)] = list(dict.fromkeys(map(int, numbers)))
    if program_order is not None:
        config = json.loads((analysis / "config.json").read_text())
        if config.get("method") == "time_center":
            raise ValueError("program_order requires clustered gene programs")
        program_order = list(program_order)
        if (any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer))
                for p in program_order) or
                sorted(program_order) != list(range(1, config["n_programs"] + 1))):
            raise ValueError("program_order must contain every program ID exactly once")
        program_order = list(map(int, program_order))
    if stage_colors is not None:
        stages = json.loads((analysis / "config.json").read_text())["stage_order"]
        if not isinstance(stage_colors, dict) or set(stage_colors) != set(stages):
            raise ValueError("stage_colors must map every saved stage name to a color, with no extra names")
        if any(not isinstance(color, str) or not color for color in stage_colors.values()):
            raise ValueError("stage_colors values must be color strings, such as '#569ABE'")
        stage_colors = {stage: stage_colors[stage] for stage in stages}
    if celltype_colors is not None:
        config = json.loads((analysis / "config.json").read_text())
        if not config["has_celltypes"]:
            raise ValueError("celltype_colors requires saved cell-type annotations")
        celltypes = pd.read_csv(analysis / "cells.tsv", sep="\t", usecols=["celltype"],
                                dtype=str, keep_default_na=False)["celltype"].unique()
        if not isinstance(celltype_colors, dict) or set(celltype_colors) != set(celltypes):
            raise ValueError("celltype_colors must map every saved cell type to a color, with no extra names")
        if any(not isinstance(color, str) or not color for color in celltype_colors.values()):
            raise ValueError("celltype_colors values must be color strings, such as '#569ABE'")
    output = new_directory(output_dir if output_dir is not None else analysis / "figures")
    write_json(output / "plot_config.json", dict(state=str(analysis / "state.rds"), width_mm=width_mm,
               height_mm=height_mm, mark_genes=list(mark_genes or []), n_go_terms=n_go_terms,
               stage_colors=stage_colors, program_order=program_order, celltype_colors=celltype_colors,
               **additions))
    run_r("plot.R", "gene_programs", output, rscript)
    ipython = sys.modules.get("IPython")
    if show and ipython is not None and getattr(ipython.get_ipython(), "kernel", None) is not None:
        from IPython.display import Image, display
        display(Image(filename=str(output / "figure.png")))
    return output


def modules(analysis, output_dir=None, *, width_mm=220, height_mm=None,
            stage_colors=None, show=True, rscript="Rscript"):
    analysis = Path(analysis).resolve()
    status = json.loads((analysis / "analysis.json").read_text())
    if not status["complete"] or status["kind"] != "modules":
        raise ValueError("Require a complete Module analysis")
    if stage_colors is not None:
        stages = json.loads((analysis / "config.json").read_text())["stage_order"]
        if not isinstance(stage_colors, dict) or set(stage_colors) != set(stages):
            raise ValueError("stage_colors must map every saved stage name to a color, with no extra names")
        if any(not isinstance(color, str) or not color for color in stage_colors.values()):
            raise ValueError("stage_colors values must be color strings, such as '#569ABE'")
        stage_colors = {stage: stage_colors[stage] for stage in stages}
    output = new_directory(output_dir if output_dir is not None else analysis / "figures")
    write_json(output / "plot_config.json", dict(state=str(analysis / "state.rds"), width_mm=width_mm,
               height_mm=height_mm, stage_colors=stage_colors))
    run_r("plot.R", "modules", output, rscript)
    ipython = sys.modules.get("IPython")
    if show and ipython is not None and getattr(ipython.get_ipython(), "kernel", None) is not None:
        from IPython.display import Image, display
        display(Image(filename=str(output / "figure.png")))
    return output
