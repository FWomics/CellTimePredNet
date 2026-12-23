"""Source-backed GeneProgram and cell-type Module analysis."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .data import _adata
from .binning import gene_program_bins, module_bins
from ._io import new_directory, write_json
from ._r import run_r


def markers(data, output_dir, *, groupby, layer, min_pct=0.1,
            logfc_threshold=0.25, return_thresh=0.1, pct1_threshold=0.25,
            padj_threshold=0.05, rscript="Rscript"):
    """Seurat positive markers using log2(mean(D) + 1), without exponentiation.

    Explicitly use layer=None for X, or a layer name for already log-normalized D.
    Return markers, filtered markers, and unique gene IDs for gene_programs.
    """
    adata = _adata(data)
    if not adata.n_vars or not adata.var_names.is_unique or not adata.obs_names.is_unique:
        raise ValueError("Provide nonempty unique feature IDs and unique cell IDs")
    if groupby not in adata.obs or adata.obs[groupby].isna().any():
        raise ValueError("Every cell needs a groupby annotation")
    groups = adata.obs[groupby].astype(str)
    sizes = groups.value_counts()
    if len(sizes) < 2 or sizes.min() < 3:
        raise ValueError("Provide at least two observed groups, each with at least three cells")
    if not 0 <= min_pct <= 1 or not 0 <= pct1_threshold <= 1:
        raise ValueError("min_pct and pct1_threshold must be within [0, 1]")
    if not 0 < return_thresh <= 1 or not 0 < padj_threshold <= 1:
        raise ValueError("return_thresh and padj_threshold must be within (0, 1]")
    if not np.isfinite(logfc_threshold) or logfc_threshold < 0:
        raise ValueError("logfc_threshold must be finite and nonnegative")
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"Missing expression layer: {layer}")
    matrix = adata.X if layer is None else adata.layers[layer]
    if matrix is None:
        raise ValueError("The selected expression matrix is missing")
    expression = sparse.csc_matrix(matrix.T, dtype=np.float64)
    expression.sum_duplicates()
    expression.sort_indices()
    if not np.isfinite(expression.data).all() or (expression.data < 0).any():
        raise ValueError("Provide finite nonnegative log-normalized expression")
    output = new_directory(output_dir)
    pd.DataFrame(dict(barcode=adata.obs_names.astype(str), group=groups.to_numpy())).to_csv(
        output / "cells.tsv", sep="\t", index=False)
    pd.DataFrame(dict(gene_id=adata.var_names.astype(str))).to_csv(
        output / "features.tsv", sep="\t", index=False)
    with h5py.File(output / "expression.h5", "x") as handle:
        for name, values in dict(data=expression.data, indices=expression.indices,
                                 indptr=expression.indptr, shape=np.asarray(expression.shape)).items():
            handle.create_dataset(name, data=values)
    write_json(output / "config.json", dict(kind="markers", groupby=groupby, layer=layer,
               min_pct=min_pct, logfc_threshold=logfc_threshold, return_thresh=return_thresh,
               pct1_threshold=pct1_threshold, padj_threshold=padj_threshold,
               test_use="wilcox", only_pos=True,
               logfc_formula="log2(mean(D_in) + 1) - log2(mean(D_out) + 1)"))
    run_r("markers.R", "markers", output, rscript)
    table = pd.read_csv(output / "markers.tsv", sep="\t", dtype={"gene": str, "cluster": str},
                        keep_default_na=False)
    filtered = table.loc[(table["pct.1"] > pct1_threshold) &
                         (table["p_val_adj"] < padj_threshold)].copy()
    genes = filtered["gene"].drop_duplicates().tolist()
    filtered.to_csv(output / "markers_filtered.tsv", sep="\t", index=False)
    pd.DataFrame(dict(gene_id=genes)).to_csv(output / "genes.tsv", sep="\t", index=False)
    write_json(output / "status.json", dict(complete=True, kind="markers",
               marker_rows=len(table), filtered_rows=len(filtered), unique_genes=len(genes)))
    return dict(markers=table, filtered=filtered, genes=genes)


def gene_programs(data, output_dir, *, genes, time_key, stage_key, stage_order,
                  counts_layer="counts", n_bins_per_stage=None, method="kmeans", n_programs=5,
                  random_state=44, n_init=50,
                  n_fit_points=100, n_display_bins=400, celltype_key=None,
                  gene_symbol_key=None, orgdb=None, gene_id_type="ENSEMBL", rscript="Rscript"):
    """Test time association (Monocle qval < 0.001), then cluster or sort fitted Z-scores.

    method: "kmeans" (default), "ward" (Euclidean Ward.D2), or "time_center".
    time_center only orders genes; n_programs is ignored and no grouped GO is run.
    random_state and n_init control the R k-means starts (100 iterations per start).
    """
    adata = _adata(data)
    if counts_layer not in adata.layers or not adata.var_names.is_unique:
        raise ValueError("Provide raw counts and unique feature IDs; latent is not gene expression")
    genes = list(map(str, genes))
    if len(set(genes)) != len(genes) or not set(genes).issubset(adata.var_names):
        raise ValueError("Requested genes must be distinct IDs present in var_names")
    if method not in {"kmeans", "ward", "time_center"}:
        raise ValueError("method must be 'kmeans', 'ward', or 'time_center'")
    sizes = [n_fit_points, n_display_bins]
    if method != "time_center":
        sizes.append(n_programs)
    if method == "kmeans":
        sizes.extend([random_state, n_init])
    if any(x is None or isinstance(x, bool) or not np.isfinite(x) or int(x) != x for x in sizes):
        raise ValueError("Clustering parameters and grid sizes must be finite integers")
    if not genes or n_fit_points < 4 or n_display_bins < 2:
        raise ValueError("Require candidate genes, n_fit_points >= 4 and n_display_bins >= 2")
    if method != "time_center" and not 2 <= n_programs <= len(genes):
        raise ValueError("Require 2 <= n_programs <= number of candidate genes")
    if method == "kmeans" and (n_programs >= len(genes) or n_init < 1 or not 0 <= random_state <= 2147483647):
        raise ValueError("kmeans requires n_programs < number of genes, n_init >= 1 and a valid nonnegative R seed")
    n_programs = None if method == "time_center" else int(n_programs)
    bins = gene_program_bins(adata.obs, time_key=time_key, stage_key=stage_key,
                             stage_order=stage_order, n_bins_per_stage=n_bins_per_stage)
    if celltype_key is not None:
        if celltype_key not in adata.obs or adata.obs[celltype_key].isna().any():
            raise ValueError("The requested cell-type annotation must cover all selected cells")
        bins["celltype"] = adata.obs[celltype_key].astype(str).to_numpy()
    counts = sparse.csc_matrix(adata.layers[counts_layer].T, dtype=np.float64)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or (counts.data != np.rint(counts.data)).any():
        raise ValueError("GeneProgram fitting requires finite nonnegative integer counts")
    if (np.asarray(counts.sum(axis=0)).ravel() <= 0).any():
        raise ValueError("Every selected cell must have a positive full-RNA library size")
    if gene_symbol_key is not None and (gene_symbol_key not in adata.var or adata.var[gene_symbol_key].isna().any()):
        raise ValueError("Missing gene symbol annotation")
    output = new_directory(output_dir)
    bins.to_csv(output / "cells.tsv", sep="\t", index=False)
    features = pd.DataFrame(dict(gene_id=adata.var_names.astype(str),
                     symbol=adata.var[gene_symbol_key].astype(str).to_numpy() if gene_symbol_key else adata.var_names.astype(str)))
    features.to_csv(output / "features.tsv", sep="\t", index=False)
    pd.DataFrame(dict(gene_id=genes)).to_csv(output / "genes.tsv", sep="\t", index=False)
    with h5py.File(output / "counts.h5", "x") as handle:
        for name, values in dict(data=counts.data, indices=counts.indices, indptr=counts.indptr,
                                 shape=np.asarray(counts.shape)).items():
            handle.create_dataset(name, data=values)
    write_json(output / "config.json", dict(kind="gene_programs", stage_order=list(map(str, stage_order)),
               n_bins_per_stage=int(bins.bin_within_stage.max()), method=method, n_programs=n_programs,
               random_state=int(random_state) if method == "kmeans" else None,
               n_init=int(n_init) if method == "kmeans" else None,
               n_fit_points=n_fit_points, n_display_bins=n_display_bins, orgdb=orgdb,
               gene_id_type=gene_id_type, has_celltypes=celltype_key is not None,
               coordinate="within_stage_ntile_then_equal_width_stage_concatenation"))
    run_r("analysis.R", "gene_programs", output, rscript)
    return output.resolve()


def modules(data, output_dir, *, time_key, stage_key, stage_order, celltype_key,
            n_bins=1000, stage_threshold=0.05, window_bins=11, z_threshold=0.5,
            minimum_local_fraction=7/11, max_gap=5, minimum_width=30,
            minimum_region_fraction=0.6, rscript="Rscript"):
    """Whole-cohort ntile bins, local enriched regions and stage-event Module windows."""
    adata = _adata(data)
    order = list(map(str, stage_order))
    for key in [stage_key, celltype_key]:
        if key not in adata.obs or adata.obs[key].isna().any():
            raise ValueError(f"All selected cells need annotation: {key}")
    if len(order) < 2 or len(set(order)) != len(order) or set(adata.obs[stage_key].astype(str)) != set(order):
        raise ValueError("stage_order must exactly cover the observed stages")
    if not 0 < stage_threshold < 1 or not 0 <= minimum_local_fraction <= 1 or not 0 <= minimum_region_fraction <= 1:
        raise ValueError("Invalid stage/density threshold")
    if not np.isfinite(z_threshold):
        raise ValueError("z_threshold must be finite")
    if any(isinstance(v, bool) or int(v) != v for v in [window_bins, max_gap, minimum_width]):
        raise ValueError("Window, gap and width must be integers")
    if window_bins < 1 or window_bins % 2 != 1 or max_gap < 0 or minimum_width < 1:
        raise ValueError("Window must be positive and odd; gap nonnegative and width positive")
    bins = module_bins(adata.obs, time_key=time_key, n_bins=n_bins)
    if n_bins < window_bins:
        raise ValueError("n_bins must be at least window_bins")
    bins["stage"] = adata.obs[stage_key].astype(str).to_numpy()
    bins["celltype"] = adata.obs[celltype_key].astype(str).to_numpy()
    output = new_directory(output_dir)
    bins.to_csv(output / "cells.tsv", sep="\t", index=False)
    write_json(output / "config.json", dict(kind="modules", coordinate="whole_cohort_ntile",
               n_bins=int(n_bins), stage_order=order, stage_threshold=stage_threshold,
               window_bins=window_bins, z_threshold=z_threshold, minimum_local_fraction=minimum_local_fraction,
               max_gap=max_gap, minimum_width=minimum_width, minimum_region_fraction=minimum_region_fraction))
    run_r("analysis.R", "modules", output, rscript)
    return output.resolve()
