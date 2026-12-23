"""AnnData input, real-sample manifests and optional transductive scVI."""
import json
import random
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from ._io import new_directory, write_json


def _adata(data):
    return anndata.read_h5ad(data) if isinstance(data, (str, Path)) else data


def _samples(adata, sample_key, stage_key, stage_order, patient_key=None):
    keys = [sample_key, stage_key] + ([patient_key] if patient_key else [])
    if not 2 <= len(stage_order) <= 255 or len(set(stage_order)) != len(stage_order):
        raise ValueError("Provide 2 to 255 distinct ordered stage labels")
    if any(k not in adata.obs for k in keys) or adata.obs[keys].isna().any().any():
        raise ValueError("Required sample/stage/patient annotations are missing")
    if not adata.obs_names.is_unique or not adata.n_obs:
        raise ValueError("Cell identities must be unique and nonempty")
    stages = adata.obs[stage_key].astype(str)
    if set(stages) != set(stage_order):
        raise ValueError("stage_order must exactly match the observed stages")
    table = pd.DataFrame({"sample": adata.obs[sample_key].astype(str), "stage_label": stages})
    if patient_key:
        table["patient"] = adata.obs[patient_key].astype(str)
    if table.groupby("sample").stage_label.nunique().max() != 1:
        raise ValueError("A sample must have exactly one stage")
    if patient_key and table.groupby("sample").patient.nunique().max() != 1:
        raise ValueError("A sample must have exactly one patient")
    table = table.drop_duplicates().sort_values("sample", kind="stable").reset_index(drop=True)
    table["stage"] = table.stage_label.map({v: i + 1 for i, v in enumerate(stage_order)})
    return table


def split(data, *, sample_key, stage_key, stage_order, test_ratio=0.2, seed=42,
          patient_key=None, manifest=None):
    """Return a frozen sample manifest; cells from a real sample never cross splits."""
    adata = _adata(data)
    stage_order = list(map(str, stage_order))
    table = _samples(adata, sample_key, stage_key, stage_order, patient_key)
    if manifest is not None:
        supplied = pd.read_csv(manifest, dtype=str) if isinstance(manifest, (str, Path)) else manifest.copy()
        if not {"sample", "split"}.issubset(supplied) or supplied["sample"].duplicated().any():
            raise ValueError("Manifest requires unique sample and split columns")
        if set(supplied["sample"].astype(str)) != set(table["sample"]):
            raise ValueError("Manifest must cover exactly the supplied real samples")
        table["split"] = table["sample"].map(supplied.assign(sample=supplied["sample"].astype(str)).set_index("sample")["split"])
    else:
        if not 0 < test_ratio < 1:
            raise ValueError("test_ratio must be between zero and one")
        table["split"] = "train"
        rng = random.Random(seed)
        if patient_key and table.groupby("patient").stage.nunique().max() != 1:
            raise ValueError("Patients spanning stages require an explicit patient-disjoint manifest")
        for stage in range(1, len(stage_order) + 1):
            rows = table[table.stage == stage]
            group_key = "patient" if patient_key else "sample"
            groups = sorted(rows[group_key].unique())
            count = max(1, int(len(groups) * test_ratio))
            if count >= len(groups):
                raise ValueError(f"Stage {stage} needs at least two independent sample/patient groups")
            selected = rng.sample(groups, count)
            table.loc[(table.stage == stage) & table[group_key].isin(selected), "split"] = "test"
    if not table["split"].isin(["train", "test"]).all():
        raise ValueError("split must be train or test")
    if patient_key and table.groupby("patient")["split"].nunique().max() != 1:
        raise ValueError("The same patient appears in train and test")
    if any(set(g["split"]) != {"train", "test"} for _, g in table.groupby("stage")):
        raise ValueError("Every stage must have training and test samples")
    return table.sort_values(["stage", "sample"], kind="stable").reset_index(drop=True)


def prepare(data, output_dir, *, sample_key, stage_key, stage_order,
            latent_key="X_scvi", stage_targets=None, manifest=None, test_ratio=0.2,
            split_seed=42, patient_key=None):
    """Write portable latent × cell mmaps, observations and a checked dataset manifest."""
    adata = _adata(data)
    stage_order = list(map(str, stage_order))
    members = split(adata, sample_key=sample_key, stage_key=stage_key, stage_order=stage_order,
                    manifest=manifest, test_ratio=test_ratio, seed=split_seed, patient_key=patient_key)
    k = len(stage_order)
    targets = np.asarray(stage_targets if stage_targets is not None else np.arange(1, k + 1) / k, dtype=float)
    if targets.shape != (k,) or not np.isfinite(targets).all() or (np.diff(targets) <= 0).any() or targets.min() < 0 or targets.max() > 1:
        raise ValueError("Provide one strictly increasing finite [0,1] target per stage")
    if latent_key not in adata.obsm:
        raise ValueError(f"Missing obsm[{latent_key!r}]; supply latent or call ctpd.fit_scvi first")
    latent = np.asarray(adata.obsm[latent_key], dtype=np.float32)
    if latent.ndim != 2 or latent.shape[0] != adata.n_obs or latent.shape[1] < 1 or not np.isfinite(latent).all():
        raise ValueError("Latent must be a finite cell × latent matrix aligned to obs")
    output = new_directory(output_dir)
    (output / "matrices").mkdir()
    samples, cells = [], []
    obs_samples = adata.obs[sample_key].astype(str).to_numpy()
    codes = adata.obs_names.astype(str).to_numpy()
    for i, row in members.iterrows():
        positions = np.flatnonzero(obs_samples == row["sample"])
        sid = f"stage{row.stage}_{i:05d}"
        filename = f"matrices/{sid}.mmap"
        matrix = np.ascontiguousarray(latent[positions].T)
        matrix.tofile(output / filename)
        samples.append(dict(id=sid, sample=row["sample"], stage=int(row.stage), split=row["split"],
                            n_cells=len(positions), matrix=filename, target=float(targets[row.stage - 1])))
        cells.extend(dict(sample_id=sid, sample=row["sample"], barcode=str(codes[p]),
                          input_position=int(p), cell_position=j) for j, p in enumerate(positions))
    pd.DataFrame(samples).to_csv(output / "sample_manifest.csv", index=False)
    pd.DataFrame(cells).to_csv(output / "cells.csv", index=False)
    observations = adata.obs.copy()
    observations.index.name = "barcode"
    observations.to_csv(output / "observations.csv")
    widths = [s["n_cells"] for s in samples]
    policy = dict(bypass_pool=min(widths) < 64 and max(widths) <= 128,
                  target_width=max(widths) if min(widths) < 64 and max(widths) <= 128 else 64)
    metadata = dict(schema="ctpd_dataset_v1", complete=True, stage_order=stage_order,
                    stage_targets=targets.tolist(), latent_key=latent_key, latent_dim=latent.shape[1],
                    sample_key=sample_key, stage_key=stage_key, patient_key=patient_key,
                    split_seed=split_seed, n_cells=adata.n_obs, cell_axis_policy=policy,
                    files=["sample_manifest.csv", "cells.csv", "observations.csv"] + [s["matrix"] for s in samples])
    write_json(output / "dataset.json", metadata)
    return output.resolve()


def fit_scvi(data, output_dir, *, counts_layer="counts", batch_key=None, n_latent=64,
             n_genes=3000, seed=42, max_epochs=200, batch_size=1024, device="cpu"):
    """Fit full-cohort scVI without stage labels; return a new full-expression AnnData."""
    try:
        import scanpy as sc
        import scvi
    except ImportError as exc:
        raise ImportError("Install celltimeprednet[scvi] to generate latent representations") from exc
    adata = _adata(data).copy()
    if counts_layer not in adata.layers or not adata.var_names.is_unique:
        raise ValueError("Supply an explicit raw counts layer and unique feature IDs")
    counts = adata.layers[counts_layer]
    values = counts.data if sparse.issparse(counts) else np.asarray(counts).ravel()
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.rint(values)).any():
        raise ValueError("scVI requires finite nonnegative integer counts")
    if batch_key is not None and (batch_key not in adata.obs or adata.obs[batch_key].isna().any()):
        raise ValueError("Missing batch annotation")
    output = new_directory(output_dir)
    work = anndata.AnnData(X=counts.copy(), obs=adata.obs.copy(), var=adata.var.copy())
    if n_genes is not None:
        if n_genes < 1 or n_genes > work.n_vars:
            raise ValueError("n_genes must be within the input feature count, or None for all genes")
        sc.pp.highly_variable_genes(work, n_top_genes=n_genes, flavor="seurat_v3", subset=True)
    work.layers["counts"] = work.X.copy()
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(work, layer="counts", batch_key=batch_key)
    model = scvi.model.SCVI(work, n_latent=n_latent, n_hidden=256, n_layers=2,
                          dropout_rate=0.1, gene_likelihood="nb", dispersion="gene", latent_distribution="normal")
    model.train(max_epochs=max_epochs, accelerator="gpu" if device.startswith("cuda") else "cpu",
                devices=[int(device.split(":")[1])] if ":" in device else 1,
                batch_size=batch_size, early_stopping=True, enable_progress_bar=False, logger=True,
                default_root_dir=str(output / "training_logs"))
    latent = np.asarray(model.get_latent_representation(), dtype=np.float32)
    if latent.shape != (adata.n_obs, n_latent) or not np.isfinite(latent).all():
        raise ValueError("scVI returned invalid latent representations")
    model.save(str(output / "scvi_model"), overwrite=False)
    adata.obsm["X_scvi"] = latent
    adata.uns["ctpd_scvi"] = dict(protocol="transductive_full_cohort", seed=seed,
                                  batch_key=batch_key or "", features=list(map(str, work.var_names)))
    adata.write_h5ad(output / "representation.h5ad")
    write_json(output / "scvi.json", dict(complete=True, protocol="transductive_full_cohort",
               seed=seed, batch_key=batch_key, n_latent=n_latent, max_epochs=max_epochs,
               batch_size=batch_size, features=list(map(str, work.var_names)), scvi_version=scvi.__version__))
    return adata


def attach_times(data, cell_times, output_h5ad):
    """Write a new full-expression h5ad after exact full-cohort barcode alignment."""
    output_h5ad = Path(output_h5ad)
    if output_h5ad.exists():
        raise FileExistsError(output_h5ad)
    adata = _adata(data).copy()
    times = pd.read_csv(cell_times, dtype={"barcode": str})
    if times.barcode.duplicated().any() or set(times.barcode) != set(adata.obs_names.astype(str)):
        raise ValueError("Attach requires exactly one time for every input cell")
    aligned = times.set_index("barcode").loc[adata.obs_names.astype(str)]
    if not np.isfinite(aligned.time).all():
        raise ValueError("Aggregated times must be finite")
    adata.obs["ctpd_time"] = aligned.time.to_numpy()
    adata.obs["ctpd_split"] = aligned["split"].to_numpy()
    adata.uns["ctpd_aggregation"] = "complete_train_reference_a; length_equal; legal_slot_equal"
    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad)
    reread = anndata.read_h5ad(output_h5ad, backed="r")
    try:
        if list(reread.obs_names.astype(str)) != list(adata.obs_names.astype(str)):
            raise ValueError("Written AnnData cell order changed")
        np.testing.assert_array_equal(reread.obs["ctpd_time"].to_numpy(), adata.obs["ctpd_time"].to_numpy())
    finally:
        reread.file.close()
    return output_h5ad
