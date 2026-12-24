# Tutorial for CellTimePredNet (CTPD)

## Overview

<p align="center">
  <img src="./figures/CTPD_framework.png" width="95%" alt="CellTimePredNet framework">
</p>

## 1. Installation

Use the Python environment associated with your notebook. Run this command from the repository root directory, where the wheel is in `dist`. Adjust the path if you downloaded it elsewhere.

```bash
git clone https://github.com/FWomics/CellTimePredNet.git
cd CellTimePredNet

python -m pip install "./dist/celltimeprednet-0.1.6-py3-none-any.whl[scvi]"
```

GeneProgram, Module, and marker analysis also require R, with `Rscript` on PATH. Run once in R:

```r
install.packages(
  c("BiocManager", "Matrix", "jsonlite", "hdf5r", "circlize", "ragg", "svglite", "Seurat"),
  repos = "https://cloud.r-project.org"
)
BiocManager::install(
  c("monocle", "ComplexHeatmap", "clusterProfiler", "AnnotationDbi", "org.Hs.eg.db"),
  ask = FALSE, update = FALSE
)
```

## 2. Load data

```python
import anndata as ad
import ctpd

adata = ad.read_h5ad("cohort.h5ad")
order = ["early", "middle", "late"]
device = "cuda:0"
stage_colors = {"early": "#569ABE", "middle": "#E6C75A", "late": "#F47E68"}
```


## 3. Optional: generate scVI latent representations

Skip this step if `adata.obsm["X_scvi"]` already exists. Its dimensions must be cells by latent dimensions.

```python
adata = ctpd.fit_scvi(
    adata, "run/scvi",
    counts_layer="counts", batch_key="sample",
    n_latent=64, n_genes=3000, seed=42,
    max_epochs=200, batch_size=1024, device=device,
)
```

## 4. Split data and train

```python
members = ctpd.split(
    adata, sample_key="sample", stage_key="stage", stage_order=order,
)
members.to_csv("split.csv", index=False)

dataset = ctpd.prepare(
    adata, "run/dataset",
    sample_key="sample", stage_key="stage", stage_order=order,
    latent_key="X_scvi", manifest="split.csv",
)

checkpoint = ctpd.train(dataset, "run/training", epochs=120, device=device)
```

Splitting is by real sample, with at least two independent samples per stage. If a patient contributes multiple samples, provide `patient_key` to both `split` and `prepare`. Patients spanning stages require an explicit patient-disjoint split manifest. Default stage targets are `1/K, ..., 1`.


```text
Epoch 001/120 | loss=0.056069 | duration=00:01:03
```

`loss` is the mean optimization-step MSE for that epoch. TensorBoard records only step and epoch training loss. Run `infer`, `aggregate`, and `evaluate` once after training. Model, sampling and optimization are unchanged. 

## 5. Infer all cells, aggregate, and evaluate

```python
raw = ctpd.infer(dataset, checkpoint, "run/inference", targets="all", device=device)
times = ctpd.aggregate(raw, "run/aggregation")
metrics = ctpd.evaluate(times, "run/evaluation")
ctpd.attach_times(adata, times, "run/all_cells_with_time.h5ad")

adata = ad.read_h5ad("run/all_cells_with_time.h5ad")
```

`infer` saves context predictions. `aggregate` averages within context strata, then across legal slots and lengths, returning the `cell_times.csv` path. `evaluate` computes test metrics. `attach_times` writes a new h5ad with `obs["ctpd_time"]`.

## 6. Time distribution plot

```python
ctpd.pl.ridge(times, "run/ridge", stage_order=order)
```

## 7. GeneProgram

Select cells and candidate genes first. This example uses all cells; assign your desired subset to `selected` for a specific lineage.

```python
selected = adata.copy()

marker_result = ctpd.tl.markers(
    selected, "run/markers",
    groupby="minor_celltype", layer=None,
    min_pct=0.1, logfc_threshold=0.25, return_thresh=0.1,
    pct1_threshold=0.25, padj_threshold=0.05,
)
my_gene_ids = marker_result["genes"]
```

```python
programs = ctpd.tl.gene_programs(
    selected, "run/gene_programs", genes=my_gene_ids,
    time_key="ctpd_time", stage_key="stage", stage_order=order,
    counts_layer="counts", celltype_key="minor_celltype",
    gene_symbol_key="symbol",
    method="kmeans", n_programs=5, random_state=44, n_init=50,
    n_bins_per_stage=None, n_fit_points=100,
    n_display_bins=100 * len(order),
    orgdb="org.Hs.eg.db", gene_id_type="ENSEMBL",
)
```

Genes passing the time-association test at `qval < 0.001` are processed using untruncated fitted Z-scores. Choose `method="kmeans"`, `"ward"`, or ordering-only `"time_center"`. 


### Plot, colors, and order

```python
ctpd.pl.gene_programs(
    programs, "run/gene_programs/figures",
    stage_colors=stage_colors,
    program_order=[1, 4, 2, 3, 5],
    show=True,
)
```

### Add gene labels and GO terms by number

```python
candidates = ctpd.pl.gene_program_candidates(programs, "run/gene_programs/candidates")
print(candidates["genes"].query("program == 1").to_string(index=False))
print(candidates["go"].query("program == 1").to_string(index=False))
```

Check that the requested numbers exist, then pass them directly to the plotting function. For example:

```python
ctpd.pl.gene_programs(
    programs, "run/gene_programs/figures_added",
    stage_colors=stage_colors,
    program_order=[1, 4, 2, 3, 5],
    add_gene_numbers={1: [6, 9]},
    add_go_numbers={1: [4, 6]},
)
```

Defaults label up to five genes per program with the highest correlation to its mean curve, and the first three significant GO terms ranked by BH-adjusted P < 0.05. Additions preserve these defaults; loading `plot_config.json` is unnecessary. Numbers refer to the original programs in this analysis, regardless of display order. Explicit `mark_genes` replaces the default gene labels.

## 8. Modules

```python
modules = ctpd.tl.modules(
    adata, "run/modules",
    time_key="ctpd_time", stage_key="stage", stage_order=order,
    celltype_key="minor_celltype", n_bins=1000,
)

ctpd.pl.modules(
    modules, "run/modules/figures",
    stage_colors=stage_colors,
    show=True,
)
```


