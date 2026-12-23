"""The two user-specified ntile coordinates; ties follow input cell order."""
import numpy as np
import pandas as pd

from ._io import finite_vector


def ntile(values, n_bins):
    values = finite_vector(values, "time")
    if isinstance(n_bins, bool) or int(n_bins) != n_bins or not 1 <= n_bins <= len(values):
        raise ValueError("n_bins must be an integer between 1 and the cell count")
    n_bins = int(n_bins)
    quotient, remainder = divmod(len(values), n_bins)
    sizes = quotient + (np.arange(n_bins) < remainder)
    result = np.empty(len(values), dtype=np.int64)
    result[np.argsort(values, kind="stable")] = np.repeat(np.arange(1, n_bins + 1), sizes)
    return result


def gene_program_bins(obs, *, time_key, stage_key, stage_order, n_bins_per_stage=None):
    order = list(map(str, stage_order))
    if len(order) < 2 or len(set(order)) != len(order) or set(obs[stage_key].dropna().astype(str)) != set(order):
        raise ValueError("stage_order must exactly cover at least two observed stages")
    if obs[stage_key].isna().any() or not obs.index.is_unique:
        raise ValueError("Missing stage or duplicate cell identity")
    times = finite_vector(obs[time_key], time_key)
    stages = obs[stage_key].astype(str).to_numpy()
    minimum = min(np.sum(stages == stage) for stage in order)
    count = minimum if n_bins_per_stage is None else n_bins_per_stage
    if int(count) != count or count < 1 or count > minimum:
        raise ValueError("n_bins_per_stage must not exceed the smallest selected stage")
    if count * len(order) < 2:
        raise ValueError("The program coordinate must contain at least two bins")
    local, global_bin = np.zeros(len(obs), dtype=int), np.zeros(len(obs), dtype=int)
    for index, stage in enumerate(order):
        use = stages == stage
        local[use] = ntile(times[use], int(count))
        global_bin[use] = local[use] + index * int(count)
    return pd.DataFrame(dict(barcode=obs.index.astype(str), stage=stages,
                        original_time=times, bin_within_stage=local, bin_global=global_bin,
                        program_time=(global_bin - 1) / (len(order) * int(count) - 1)), index=obs.index)


def module_bins(obs, *, time_key, n_bins=1000):
    if not obs.index.is_unique:
        raise ValueError("Cell identities must be unique")
    times = finite_vector(obs[time_key], time_key)
    return pd.DataFrame(dict(barcode=obs.index.astype(str), original_time=times,
                             bin=ntile(times, n_bins)), index=obs.index)
